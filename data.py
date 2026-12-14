"""Dataset loading, tokenization, and batching for IMDb sentiment models."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader


TOKENIZER_NAME = "distilbert-base-uncased"
IMDB_DATASET_NAME = "stanfordnlp/imdb"
IMDB_DATASET_REVISION = "e6281661ce1c48d982bc483cf8a173c1bbeb5d31"
DEFAULT_SEED = 42


def split_train_validation(
    training_dataset: Any,
    seed: int = DEFAULT_SEED,
    validation_size: int = 5_000,
) -> Any:
    """Make a reproducible stratified split of the official training data."""
    return training_dataset.train_test_split(
        test_size=validation_size,
        seed=seed,
        stratify_by_column="label",
    )


def _stratified_sample(dataset: Any, limit: int | None, seed: int) -> Any:
    """Return a deterministic, label-balanced subset for a smoke run."""
    if limit is None or limit >= len(dataset):
        return dataset
    if limit < 2:
        raise ValueError("A stratified sample must contain at least two examples.")

    return dataset.train_test_split(
        train_size=limit,
        seed=seed,
        stratify_by_column="label",
    )["train"]


def load_imdb_splits(
    seed: int = DEFAULT_SEED,
    train_limit: int | None = None,
    validation_limit: int | None = None,
    revision: str = IMDB_DATASET_REVISION,
) -> Any:
    """Split only the official training file into 20k training and 5k validation."""
    from datasets import DatasetDict

    official_train = _load_imdb_file("train", revision)
    train_and_validation = split_train_validation(official_train, seed=seed)

    return DatasetDict(
        {
            "train": _stratified_sample(train_and_validation["train"], train_limit, seed),
            "validation": _stratified_sample(
                train_and_validation["test"], validation_limit, seed + 1
            ),
        }
    )


def _load_imdb_file(split: str, revision: str) -> Any:
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    # Resolve one Parquet file at the exact revision, including when cached offline.
    parquet_file = hf_hub_download(
        repo_id=IMDB_DATASET_NAME,
        repo_type="dataset",
        filename=f"plain_text/{split}-00000-of-00001.parquet",
        revision=revision,
    )
    return load_dataset("parquet", data_files={split: parquet_file}, split=split)


def load_imdb_test(revision: str = IMDB_DATASET_REVISION) -> Any:
    """Load the entire official test split for final evaluation."""
    return _load_imdb_file("test", revision)


def load_tokenizer(model_name: str = TOKENIZER_NAME) -> Any:
    """Load the tokenizer shared by all four architectures."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def tokenize_splits(
    raw_splits: Any,
    tokenizer: Any,
    max_length: int = 256,
    split_names: tuple[str, ...] | None = None,
) -> Any:
    """Tokenize every split without modifying the raw review datasets."""
    if max_length <= 0:
        raise ValueError("max_length must be positive.")

    def tokenize_batch(examples: dict[str, list[Any]]) -> dict[str, Any]:
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length,
        )

    selected_splits = raw_splits
    if split_names is not None:
        from datasets import DatasetDict

        selected_splits = DatasetDict(
            {name: raw_splits[name] for name in split_names}
        )

    # Hugging Face datasets are immutable: map returns new datasets, while
    # raw_splits still contains review text for later error analysis.
    return selected_splits.map(
        tokenize_batch,
        batched=True,
        remove_columns=["text"],
        desc=f"Tokenizing reviews to at most {max_length} tokens",
    )


class SentimentCollator:
    """Dynamically right-pad a batch and create PyTorch tensors."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if not examples:
            raise ValueError("Cannot collate an empty batch.")

        max_length = max(len(example["input_ids"]) for example in examples)
        batch_size = len(examples)
        input_ids = torch.full(
            (batch_size, max_length),
            self.pad_token_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros((batch_size, max_length), dtype=torch.long)
        labels = torch.empty(batch_size, dtype=torch.float32)

        for row, example in enumerate(examples):
            ids = torch.as_tensor(example["input_ids"], dtype=torch.long)
            length = ids.numel()
            input_ids[row, :length] = ids

            mask = example.get("attention_mask", [1] * length)
            mask_tensor = torch.as_tensor(mask, dtype=torch.long)
            if mask_tensor.numel() != length:
                raise ValueError("attention_mask and input_ids must have equal lengths.")
            attention_mask[row, :length] = mask_tensor

            label = example.get("label", example.get("labels"))
            if label is None:
                raise KeyError("Each example must contain 'label' or 'labels'.")
            labels[row] = float(label)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def create_dataloaders(
    tokenized_splits: Any,
    pad_token_id: int,
    train_batch_size: int = 64,
    evaluation_batch_size: int | None = None,
    seed: int = DEFAULT_SEED,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    """Create reproducible train, validation, and test DataLoaders."""
    if train_batch_size <= 0:
        raise ValueError("train_batch_size must be positive.")
    if evaluation_batch_size is None:
        evaluation_batch_size = train_batch_size
    if evaluation_batch_size <= 0:
        raise ValueError("evaluation_batch_size must be positive.")

    collator = SentimentCollator(pad_token_id)
    generator = torch.Generator().manual_seed(seed)

    dataloaders = {
        "train": DataLoader(
            tokenized_splits["train"],
            batch_size=train_batch_size,
            shuffle=True,
            collate_fn=collator,
            generator=generator,
            num_workers=num_workers,
        ),
    }
    if "validation" in tokenized_splits:
        dataloaders["validation"] = DataLoader(
            tokenized_splits["validation"],
            batch_size=evaluation_batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=num_workers,
        )
    if "test" in tokenized_splits:
        dataloaders["test"] = DataLoader(
            tokenized_splits["test"],
            batch_size=evaluation_batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=num_workers,
        )
    return dataloaders
