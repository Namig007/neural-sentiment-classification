"""Simple plots and comparison tables for measured experiment results."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_training_history(history: list[dict[str, Any]], output_path: str | Path) -> None:
    """Plot train/validation loss and accuracy from an actual training run."""
    if not history:
        return

    plt = _pyplot()
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, [row["train"]["loss"] for row in history], label="train")
    axes[0].plot(
        epochs,
        [row["validation"]["loss"] for row in history],
        label="validation",
    )
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="BCE loss")
    axes[0].legend()

    axes[1].plot(
        epochs, [row["train"]["accuracy"] for row in history], label="train"
    )
    axes[1].plot(
        epochs,
        [row["validation"]["accuracy"] for row in history],
        label="validation",
    )
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    axes[1].legend()

    figure.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def plot_confusion_matrix(matrix: list[list[int]], output_path: str | Path) -> None:
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(4.5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], labels=["negative", "positive"])
    axis.set_yticks([0, 1], labels=["negative", "positive"])
    axis.set(xlabel="Predicted label", ylabel="True label", title="Confusion matrix")

    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row][column]), ha="center", va="center")

    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def check_comparison_settings(records: list[dict[str, Any]]) -> None:
    """Reject full-test records collected under different conditions."""
    fields = (
        "dataset_revision", "seed", "max_length", "batch_size", "tokenizer_name",
        "hardware", "software", "training_hardware", "training_software", "timing_method",
    )
    if not records:
        return
    reference = records[0]
    for record in records:
        name = record["model_name"]
        if record.get("evaluation_type") != "full_test" or record.get("test_examples") != 25_000:
            raise ValueError(f"{name} must have results from the complete official test set.")
        for field in fields:
            if record.get(field) is None:
                raise ValueError(f"{name} is missing {field} in its comparison record.")
            if record[field] != reference[field]:
                raise ValueError(
                    f"Cannot compare {name} with {reference['model_name']}: {field} differs. "
                    "Use matching settings or a separate --results-dir."
                )


def write_model_comparison(
    records: list[dict[str, Any]], results_dir: str | Path
) -> None:
    """Write plots and a CSV using measured full-test records only."""
    if not records:
        return
    check_comparison_settings(records)

    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    fields = [
        "model_name",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "training_seconds",
        "inference_seconds",
        "examples_per_second",
        "trainable_parameters",
        "checkpoint_size_bytes",
    ]
    with (results_path / "model_comparison.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field, "") for field in fields})

    plt = _pyplot()
    names = [record["model_name"] for record in records]
    positions = list(range(len(names)))

    figure, axis = plt.subplots(figsize=(8, 4))
    width = 0.35
    axis.bar(
        [position - width / 2 for position in positions],
        [record["accuracy"] for record in records],
        width,
        label="accuracy",
    )
    axis.bar(
        [position + width / 2 for position in positions],
        [record["f1"] for record in records],
        width,
        label="F1",
    )
    axis.set_xticks(positions, names)
    axis.set(title="Full IMDb test results", ylabel="Score", ylim=(0, 1))
    axis.legend()
    figure.tight_layout()
    figure.savefig(results_path / "model_scores.png", dpi=150)
    plt.close(figure)

    timing_records = [row for row in records if row.get("training_seconds") is not None]
    if timing_records:
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.bar(
            [row["model_name"] for row in timing_records],
            [row["training_seconds"] for row in timing_records],
        )
        axis.set(title="Training time", ylabel="Seconds")
        figure.tight_layout()
        figure.savefig(results_path / "training_time.png", dpi=150)
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4))
    axis.bar(names, [record["examples_per_second"] for record in records])
    axis.set(title="Test inference throughput", ylabel="Reviews per second")
    figure.tight_layout()
    figure.savefig(results_path / "inference_throughput.png", dpi=150)
    plt.close(figure)
