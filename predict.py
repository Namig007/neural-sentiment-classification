"""Predict sentiment for one review using a saved checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data import load_tokenizer
from models import build_checkpoint_model
from training import get_device, load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    review = args.text if args.text is not None else input("Movie review: ").strip()
    if not review:
        raise ValueError("The review cannot be empty.")

    device = get_device()
    payload = load_checkpoint(args.checkpoint, map_location="cpu")
    metadata = payload["metadata"]
    tokenizer = load_tokenizer(metadata["tokenizer_name"])
    model = build_checkpoint_model(metadata, len(tokenizer), tokenizer.pad_token_id)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device).eval()

    encoded = tokenizer(
        review,
        truncation=True,
        max_length=int(metadata["max_length"]),
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    with torch.no_grad():
        logit = model(input_ids=input_ids, attention_mask=attention_mask)[0]
        positive_probability = torch.sigmoid(logit).item()

    label = "positive" if positive_probability >= 0.5 else "negative"
    print(f"Prediction: {label}")
    print(f"Positive probability: {positive_probability:.4f}")
    print(f"Negative probability: {1.0 - positive_probability:.4f}")
    if metadata.get("run_type") != "full_training":
        print("Warning: this checkpoint came from a limited smoke-training run.")


if __name__ == "__main__":
    main()
