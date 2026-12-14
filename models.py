"""Neural network models for binary IMDb sentiment classification."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence


MODEL_NAMES = ("mean", "cnn", "bilstm", "distilbert")


class MeanPoolingClassifier(nn.Module):
    """Average valid token embeddings and classify the resulting vector."""

    def __init__(self, vocab_size: int, embedding_dim: int, pad_token_id: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=pad_token_id
        )
        self.classifier = nn.Linear(embedding_dim, 1)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        embeddings = self.embedding(input_ids)
        mask = attention_mask.unsqueeze(-1).to(embeddings.dtype)

        embedding_sum = (embeddings * mask).sum(dim=1)
        valid_token_count = mask.sum(dim=1).clamp_min(1.0)
        pooled = embedding_sum / valid_token_count

        return self.classifier(pooled).squeeze(-1)


class CNNClassifier(nn.Module):
    """Multi-kernel 1-D CNN with mask-aware global max pooling."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        pad_token_id: int,
        kernel_sizes: Sequence[int] = (3, 4, 5),
        filters: int = 100,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if not kernel_sizes or any(size <= 0 for size in kernel_sizes):
            raise ValueError("kernel_sizes must contain positive integers")

        self.pad_token_id = pad_token_id
        self.kernel_sizes = tuple(kernel_sizes)
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=pad_token_id
        )
        self.embedding_dropout = nn.Dropout(dropout)
        self.convolutions = nn.ModuleList(
            [nn.Conv1d(embedding_dim, filters, size) for size in self.kernel_sizes]
        )
        self.output_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(filters * len(self.kernel_sizes), 1)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        # A batch can be shorter than the largest kernel during small smoke tests.
        missing_positions = max(self.kernel_sizes) - input_ids.size(1)
        if missing_positions > 0:
            input_ids = F.pad(
                input_ids, (0, missing_positions), value=self.pad_token_id
            )
            attention_mask = F.pad(attention_mask, (0, missing_positions), value=0)

        embeddings = self.embedding_dropout(self.embedding(input_ids))
        embeddings = embeddings.transpose(1, 2)

        pooled_outputs = []
        for kernel_size, convolution in zip(self.kernel_sizes, self.convolutions):
            features = F.relu(convolution(embeddings))

            # Only windows made entirely of real tokens may enter max pooling.
            valid_windows = attention_mask.unfold(1, kernel_size, 1).bool().all(-1)
            features = features.masked_fill(
                ~valid_windows.unsqueeze(1), torch.finfo(features.dtype).min
            )
            pooled = features.max(dim=2).values

            # Very short reviews may have no valid window for a large kernel.
            has_valid_window = valid_windows.any(dim=1, keepdim=True)
            pooled = torch.where(has_valid_window, pooled, torch.zeros_like(pooled))
            pooled_outputs.append(pooled)

        combined = torch.cat(pooled_outputs, dim=1)
        return self.classifier(self.output_dropout(combined)).squeeze(-1)


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM for contiguous tokens followed by right padding."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        pad_token_id: int,
        num_layers: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=pad_token_id
        )
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, 1)
        self.num_layers = num_layers

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        lengths = attention_mask.sum(dim=1).to(torch.long)
        if torch.any(lengths == 0):
            raise ValueError("Every sequence must contain at least one valid token")

        embeddings = self.embedding(input_ids)
        packed = pack_padded_sequence(
            embeddings,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = self.lstm(packed)

        hidden = hidden.view(self.num_layers, 2, input_ids.size(0), -1)
        final_forward = hidden[-1, 0]
        final_backward = hidden[-1, 1]
        final_state = torch.cat((final_forward, final_backward), dim=1)

        return self.classifier(self.dropout(final_state)).squeeze(-1)


class DistilBERTClassifier(nn.Module):
    """Thin binary-classification wrapper around pretrained DistilBERT."""

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        transformer: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if transformer is None:
            from transformers import AutoModelForSequenceClassification

            transformer = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=1
            )
        self.transformer = transformer

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        output = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        logits = output.logits
        if logits.ndim != 2 or logits.size(1) != 1:
            raise ValueError("The DistilBERT classifier must have one output logit")
        return logits[:, 0]


def build_model(
    name: str,
    vocab_size: int,
    pad_token_id: int,
    **kwargs: object,
) -> nn.Module:
    """Build one of the four classifiers from a short model name."""
    if name == "mean":
        return MeanPoolingClassifier(
            vocab_size=vocab_size,
            embedding_dim=int(kwargs.pop("embedding_dim", 128)),
            pad_token_id=pad_token_id,
            **kwargs,
        )
    if name == "cnn":
        return CNNClassifier(
            vocab_size=vocab_size,
            embedding_dim=int(kwargs.pop("embedding_dim", 128)),
            pad_token_id=pad_token_id,
            **kwargs,
        )
    if name == "bilstm":
        return BiLSTMClassifier(
            vocab_size=vocab_size,
            embedding_dim=int(kwargs.pop("embedding_dim", 128)),
            hidden_dim=int(kwargs.pop("hidden_dim", 128)),
            pad_token_id=pad_token_id,
            **kwargs,
        )
    if name == "distilbert":
        return DistilBERTClassifier(**kwargs)

    valid_names = ", ".join(MODEL_NAMES)
    raise ValueError(f"Unknown model '{name}'. Choose one of: {valid_names}")


def build_checkpoint_model(
    metadata: dict[str, Any], vocab_size: int, pad_token_id: int
) -> nn.Module:
    """Rebuild the architecture before loading checkpoint weights."""
    model_name = metadata["model_name"]
    model_kwargs = dict(metadata["model_kwargs"])

    if model_name == "distilbert":
        from transformers import (
            AutoConfig,
            AutoModelForSequenceClassification,
            DistilBertConfig,
        )

        if "model_config" in metadata:
            config = DistilBertConfig.from_dict(metadata["model_config"])
        else:
            # Older checkpoints saved only the name of the pretrained model.
            pretrained_name = model_kwargs.get("model_name") or metadata["tokenizer_name"]
            config = AutoConfig.from_pretrained(pretrained_name, num_labels=1)
        model_kwargs["transformer"] = AutoModelForSequenceClassification.from_config(
            config
        )

    return build_model(model_name, vocab_size, pad_token_id, **model_kwargs)


def count_trainable_parameters(model: nn.Module) -> int:
    """Return the number of parameters updated during training."""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
