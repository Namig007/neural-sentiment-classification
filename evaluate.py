"""Evaluate one checkpoint on validation data or the official IMDb test set."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from torch import nn
from torch.utils.data import DataLoader

from data import (
    IMDB_DATASET_REVISION,
    SentimentCollator,
    load_imdb_splits,
    load_imdb_test,
    load_tokenizer,
)
from models import MODEL_NAMES, build_checkpoint_model, count_trainable_parameters
from reporting import (
    check_comparison_settings,
    plot_confusion_matrix,
    write_model_comparison,
)
from training import (
    evaluate_epoch,
    experiment_environment,
    get_device,
    load_checkpoint,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--validation-samples", type=int, default=None)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--error-examples", type=int, default=20)
    return parser.parse_args()


def validate_test_checkpoint(metadata: dict[str, object]) -> None:
    if metadata.get("run_type") != "full_training":
        raise ValueError("The official test set requires a full-training checkpoint.")
    split_sizes = metadata.get("train_examples"), metadata.get("validation_examples")
    if split_sizes != (20_000, 5_000):
        raise ValueError("Final testing requires 20,000 training and 5,000 validation reviews.")
    if metadata.get("dataset_revision") != IMDB_DATASET_REVISION:
        raise ValueError("Final testing requires a checkpoint with the pinned IMDb dataset revision.")
    best_epoch = metadata.get("best_epoch")
    epochs_completed = metadata.get("epochs_completed")
    best_loss = metadata.get("best_validation_loss")
    if (
        not isinstance(best_epoch, int)
        or not isinstance(epochs_completed, int)
        or not 1 <= best_epoch <= epochs_completed
        or not isinstance(best_loss, (int, float))
        or not math.isfinite(best_loss)
    ):
        raise ValueError("Final testing requires a completed run with a finite validation loss.")


def tokenize_evaluation_split(raw_reviews, tokenizer, max_length: int):
    def tokenize_batch(examples):
        return tokenizer(
            examples["text"], truncation=True, max_length=max_length
        )

    return raw_reviews.map(
        tokenize_batch,
        batched=True,
        remove_columns=["text"],
        desc=f"Tokenizing reviews to at most {max_length} tokens",
    )


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.error_examples < 0:
        raise ValueError("Batch size must be positive and error examples cannot be negative.")
    final_test = args.split == "test"
    if final_test and args.validation_samples is not None:
        raise ValueError("--validation-samples is only available for validation.")
    if args.validation_samples is not None and args.validation_samples < 2:
        raise ValueError("--validation-samples must be at least 2.")

    payload = load_checkpoint(args.checkpoint, map_location="cpu")
    metadata = payload["metadata"]
    if final_test:
        validate_test_checkpoint(metadata)
    required = {"model_name", "model_kwargs", "tokenizer_name", "max_length", "seed"}
    missing = required.difference(metadata)
    if missing:
        raise ValueError(f"Checkpoint metadata is missing: {sorted(missing)}")

    model_name = metadata["model_name"]
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown checkpoint model: {model_name}")
    seed = int(metadata["seed"])
    max_length = int(metadata["max_length"])
    revision = metadata.get("dataset_revision", IMDB_DATASET_REVISION)
    set_seed(seed)
    device = get_device()
    validation_limit = args.validation_samples
    if not final_test and validation_limit is None and metadata.get("run_type") != "full_training":
        validation_limit = 128
    evaluation_type = "full_test" if final_test else (
        "smoke_validation" if validation_limit is not None else "validation"
    )
    settings = {
        "model_name": model_name,
        "evaluation_type": evaluation_type,
        "evaluation_split": args.split,
        "batch_size": args.batch_size,
        "max_length": max_length,
        "seed": seed,
        "tokenizer_name": metadata["tokenizer_name"],
        "dataset_revision": revision,
        "training_hardware": metadata.get("hardware"),
        "training_software": metadata.get("software"),
        "timing_method": (
            "Batched evaluation includes data loading, device transfers, model forward passes, "
            "and loss computation. Tokenization and metric aggregation are excluded. "
            "CUDA is synchronized before and after timing."
        ),
        **experiment_environment(device),
    }

    comparison_records = []
    if final_test:
        settings["test_examples"] = 25_000
        for other_model in MODEL_NAMES:
            path = args.results_dir / f"{other_model}_full_test.json"
            if other_model != model_name and path.exists():
                record = json.loads(path.read_text(encoding="utf-8"))
                if record.get("model_name") != other_model:
                    raise ValueError(f"Comparison record has the wrong model name in {path}.")
                comparison_records.append(record)
        check_comparison_settings([*comparison_records, settings])

    tokenizer = load_tokenizer(metadata["tokenizer_name"])
    if final_test:
        raw_reviews = load_imdb_test(revision=revision)
        if len(raw_reviews) != settings["test_examples"]:
            raise ValueError("Expected 25,000 reviews in the official IMDb test set.")
    else:
        raw_reviews = load_imdb_splits(
            seed=seed, validation_limit=validation_limit, revision=revision
        )["validation"]
    tokenized_reviews = tokenize_evaluation_split(raw_reviews, tokenizer, max_length)
    dataloader = DataLoader(
        tokenized_reviews,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=SentimentCollator(tokenizer.pad_token_id),
    )

    model = build_checkpoint_model(metadata, len(tokenizer), tokenizer.pad_token_id)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)

    collect_errors = not final_test and args.error_examples > 0
    metrics = evaluate_epoch(
        model,
        dataloader,
        nn.BCEWithLogitsLoss(),
        device,
        collect_predictions=collect_errors,
    )

    errors = []
    if collect_errors:
        predictions = metrics.pop("predictions")
        labels = metrics.pop("labels")
        probabilities = metrics.pop("probabilities")
        for index, (prediction, label, probability) in enumerate(
            zip(predictions, labels, probabilities)
        ):
            if prediction == label:
                continue
            token_count = len(tokenized_reviews[index]["input_ids"])
            errors.append(
                {
                    "validation_index": index,
                    "text": raw_reviews[index]["text"],
                    "true_label": "positive" if label == 1 else "negative",
                    "predicted_label": "positive" if prediction == 1 else "negative",
                    "positive_probability": probability,
                    # A review may naturally tokenize to exactly max_length.
                    "reached_max_length": token_count == max_length,
                }
            )
            if len(errors) >= args.error_examples:
                break

    result = {
        **settings,
        "checkpoint_run_type": metadata.get("run_type"),
        "checkpoint": str(args.checkpoint),
        "checkpoint_size_bytes": args.checkpoint.stat().st_size,
        "trainable_parameters": count_trainable_parameters(model),
        "training_seconds": metadata.get("training_seconds"),
        "inference_seconds": metrics["elapsed_seconds"],
        **metrics,
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{model_name}_{evaluation_type}"
    result_path = args.results_dir / f"{stem}.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not final_test:
        errors_path = args.results_dir / f"{stem}_errors.json"
        errors_path.write_text(json.dumps(errors, indent=2), encoding="utf-8")
    plot_confusion_matrix(
        metrics["confusion_matrix"], args.results_dir / f"{stem}_confusion.png"
    )

    if final_test:
        write_model_comparison([*comparison_records, result], args.results_dir)

    print(
        f"{metadata['model_name']} | accuracy {metrics['accuracy']:.4f} | "
        f"precision {metrics['precision']:.4f} | recall {metrics['recall']:.4f} | "
        f"F1 {metrics['f1']:.4f}"
    )
    print(f"Saved {evaluation_type} results to {result_path}")


if __name__ == "__main__":
    main()
