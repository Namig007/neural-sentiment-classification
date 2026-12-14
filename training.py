"""Small, shared training utilities for the four sentiment models."""

from __future__ import annotations

import math
import platform
import random
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch
from torch import nn

from models import DistilBERTClassifier


def set_seed(seed: int = 42) -> None:
    """Seed the random number generators used by this project."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def experiment_environment(device: torch.device) -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.split(":", 1)[0].strip() == "model name":
                cpu = line.split(":", 1)[1].strip()
                break

    hardware = {"device": str(device), "cpu": cpu, "cpu_threads": torch.get_num_threads()}
    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(device)
        hardware.update(gpu=gpu.name, gpu_memory_bytes=gpu.total_memory)

    software = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
    }
    for package in (
        "transformers", "datasets", "huggingface-hub", "tokenizers",
        "numpy", "pyarrow", "pandas", "matplotlib", "pytest",
    ):
        try:
            software[package] = version(package)
        except PackageNotFoundError:
            software[package] = None
    return {"hardware": hardware, "software": software}


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def binary_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, Any]:
    """Calculate sample-level metrics from scalar binary logits."""
    predictions = logits >= 0
    targets = labels.to(dtype=torch.bool)

    true_positive = int((predictions & targets).sum().item())
    true_negative = int((~predictions & ~targets).sum().item())
    false_positive = int((predictions & ~targets).sum().item())
    false_negative = int((~predictions & targets).sum().item())
    total = targets.numel()

    accuracy = (true_positive + true_negative) / total if total else 0.0
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = true_positive / precision_denominator if precision_denominator else 0.0
    recall = true_positive / recall_denominator if recall_denominator else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": [
            [true_negative, false_positive],
            [false_negative, true_positive],
        ],
    }


def _run_epoch(
    model: nn.Module,
    dataloader: Any,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    collect_predictions: bool = False,
) -> dict[str, Any]:
    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    total_examples = 0
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    _synchronize(device)
    start_time = time.perf_counter()

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device, dtype=torch.float32)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).reshape(-1)
            loss = criterion(logits, labels)

            if is_training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size
        all_logits.append(logits.detach().cpu())
        all_labels.append(labels.detach().cpu())

    _synchronize(device)
    elapsed_seconds = time.perf_counter() - start_time

    if total_examples == 0:
        raise ValueError("The dataloader did not contain any examples.")

    logits_cpu = torch.cat(all_logits)
    labels_cpu = torch.cat(all_labels)
    result = binary_metrics(logits_cpu, labels_cpu)
    result.update(
        {
            "loss": total_loss / total_examples,
            "num_examples": total_examples,
            "elapsed_seconds": elapsed_seconds,
            "examples_per_second": total_examples / elapsed_seconds,
        }
    )

    if collect_predictions:
        probabilities = torch.sigmoid(logits_cpu)
        result["probabilities"] = probabilities.tolist()
        result["predictions"] = (probabilities >= 0.5).to(torch.int64).tolist()
        result["labels"] = labels_cpu.to(torch.int64).tolist()

    return result


def train_epoch(
    model: nn.Module,
    dataloader: Any,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    return _run_epoch(model, dataloader, criterion, device, optimizer=optimizer)


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    dataloader: Any,
    criterion: nn.Module,
    device: torch.device,
    collect_predictions: bool = False,
) -> dict[str, Any]:
    return _run_epoch(
        model,
        dataloader,
        criterion,
        device,
        collect_predictions=collect_predictions,
    )


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    metadata: dict[str, Any] | None = None,
) -> int:
    """Save model weights and the information needed to rebuild the model."""
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_metadata = dict(metadata or {})
    if isinstance(model, DistilBERTClassifier):
        checkpoint_metadata["model_config"] = model.transformer.config.to_dict()
    payload = {
        "model_state_dict": model.state_dict(),
        "metadata": checkpoint_metadata,
    }
    torch.save(payload, checkpoint_path)
    return checkpoint_path.stat().st_size


def load_checkpoint(
    path: str | Path,
    model: nn.Module | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if model is not None:
        model.load_state_dict(payload["model_state_dict"])
    return payload


def fit_model(
    model: nn.Module,
    train_dataloader: Any,
    validation_dataloader: Any,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    patience: int,
    checkpoint_path: str | Path,
    checkpoint_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Train with early stopping and keep the lowest-validation-loss weights."""
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if patience <= 0:
        raise ValueError("patience must be positive")

    criterion = nn.BCEWithLogitsLoss()
    history: list[dict[str, Any]] = []
    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    _synchronize(device)
    training_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_result = train_epoch(
            model, train_dataloader, optimizer, criterion, device
        )
        validation_result = evaluate_epoch(
            model, validation_dataloader, criterion, device
        )
        validation_loss = validation_result["loss"]
        if not math.isfinite(validation_loss):
            raise RuntimeError(
                f"Non-finite validation loss at epoch {epoch}: {validation_loss}"
            )

        epoch_result = {
            "epoch": epoch,
            "train": train_result,
            "validation": validation_result,
        }
        history.append(epoch_result)

        print(
            f"Epoch {epoch:02d} | "
            f"train loss {train_result['loss']:.4f}, "
            f"accuracy {train_result['accuracy']:.4f} | "
            f"validation loss {validation_result['loss']:.4f}, "
            f"accuracy {validation_result['accuracy']:.4f}"
        )

        if validation_loss < best_validation_loss:
            metadata = {
                **checkpoint_metadata,
                "best_epoch": epoch,
                "best_validation_loss": validation_loss,
            }
            save_checkpoint(checkpoint_path, model, metadata)
            best_epoch = epoch
            best_validation_loss = validation_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    _synchronize(device)
    training_seconds = time.perf_counter() - training_start
    if best_epoch == 0:
        raise RuntimeError("The current run did not save a valid checkpoint.")
    best_checkpoint = load_checkpoint(checkpoint_path, model=model)
    completed_metadata = {
        **best_checkpoint["metadata"],
        "training_seconds": training_seconds,
        "epochs_completed": len(history),
    }
    checkpoint_size_bytes = save_checkpoint(
        checkpoint_path, model, completed_metadata
    )

    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "epochs_completed": len(history),
        "stopped_early": len(history) < epochs,
        "training_seconds": training_seconds,
        "checkpoint_size_bytes": checkpoint_size_bytes,
    }
