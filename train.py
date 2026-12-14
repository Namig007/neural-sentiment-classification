"""Train one sentiment model using the training and validation splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data import (
    IMDB_DATASET_REVISION,
    TOKENIZER_NAME,
    create_dataloaders,
    load_imdb_splits,
    load_tokenizer,
    tokenize_splits,
)
from models import MODEL_NAMES, build_model, count_trainable_parameters
from reporting import plot_training_history
from training import experiment_environment, fit_model, get_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--filters", type=int, default=100)
    parser.add_argument("--kernel-sizes", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--train-samples", type=int, default=None)
    parser.add_argument("--validation-samples", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    return parser.parse_args()


def model_kwargs_from_args(args: argparse.Namespace) -> dict[str, object]:
    if args.model == "mean":
        return {"embedding_dim": args.embedding_dim}
    if args.model == "cnn":
        return {
            "embedding_dim": args.embedding_dim,
            "kernel_sizes": args.kernel_sizes,
            "filters": args.filters,
            "dropout": args.dropout,
        }
    if args.model == "bilstm":
        return {
            "embedding_dim": args.embedding_dim,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
        }
    return {"model_name": TOKENIZER_NAME}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    epochs = (
        args.epochs
        if args.epochs is not None
        else (3 if args.model == "distilbert" else 10)
    )
    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else (16 if args.model == "distilbert" else 64)
    )
    learning_rate = (
        args.learning_rate
        if args.learning_rate is not None
        else (2e-5 if args.model == "distilbert" else 1e-3)
    )
    run_type = (
        "smoke"
        if args.train_samples is not None or args.validation_samples is not None
        else "full_training"
    )
    checkpoint_path = args.checkpoint or (
        Path("checkpoints") / f"{args.model}_{run_type}.pt"
    )

    if epochs <= 0:
        raise ValueError("--epochs must be positive")
    if batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if learning_rate <= 0:
        raise ValueError("--learning-rate must be positive")
    if args.patience <= 0:
        raise ValueError("--patience must be positive")
    if args.max_length <= 0:
        raise ValueError("--max-length must be positive")

    print(f"Using {device} for a {run_type} run of the {args.model} model.")
    tokenizer = load_tokenizer(TOKENIZER_NAME)
    if args.model == "distilbert" and args.max_length > tokenizer.model_max_length:
        raise ValueError(
            f"DistilBERT supports at most {tokenizer.model_max_length} tokens."
        )
    raw_splits = load_imdb_splits(
        seed=args.seed,
        train_limit=args.train_samples,
        validation_limit=args.validation_samples,
    )
    tokenized_splits = tokenize_splits(
        raw_splits,
        tokenizer,
        args.max_length,
        split_names=("train", "validation"),
    )
    dataloaders = create_dataloaders(
        tokenized_splits,
        pad_token_id=tokenizer.pad_token_id,
        train_batch_size=batch_size,
        seed=args.seed,
    )

    model_kwargs = model_kwargs_from_args(args)
    model = build_model(
        args.model,
        vocab_size=len(tokenizer),
        pad_token_id=tokenizer.pad_token_id,
        **model_kwargs,
    ).to(device)

    if args.model == "distilbert":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=0.01
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    metadata = {
        "model_name": args.model,
        "model_kwargs": model_kwargs,
        "tokenizer_name": TOKENIZER_NAME,
        "dataset_revision": IMDB_DATASET_REVISION,
        "max_length": args.max_length,
        "seed": args.seed,
        "run_type": run_type,
        "train_examples": len(raw_splits["train"]),
        "validation_examples": len(raw_splits["validation"]),
        "trainable_parameters": count_trainable_parameters(model),
        "epochs_requested": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "patience": args.patience,
        **experiment_environment(device),
    }
    training_result = fit_model(
        model=model,
        train_dataloader=dataloaders["train"],
        validation_dataloader=dataloaders["validation"],
        optimizer=optimizer,
        device=device,
        epochs=epochs,
        patience=args.patience,
        checkpoint_path=checkpoint_path,
        checkpoint_metadata=metadata,
    )

    result = {
        **metadata,
        "checkpoint": str(checkpoint_path),
        **training_result,
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.results_dir / f"{args.model}_{run_type}_training.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    plot_training_history(
        training_result["history"],
        args.results_dir / f"{args.model}_{run_type}_curves.png",
    )

    print(f"Best validation epoch: {training_result['best_epoch']}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Training record: {result_path}")
    print("Use evaluate.py for validation. Add --split test only for final evaluation.")


if __name__ == "__main__":
    main()
