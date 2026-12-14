"""Focused correctness tests that run without downloading IMDb or model weights."""

import json
import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

import evaluate
import training
from data import (
    IMDB_DATASET_NAME,
    IMDB_DATASET_REVISION,
    SentimentCollator,
    load_imdb_splits,
    tokenize_splits,
)
from models import (
    BiLSTMClassifier,
    CNNClassifier,
    DistilBERTClassifier,
    MeanPoolingClassifier,
    build_checkpoint_model,
)
from reporting import check_comparison_settings, write_model_comparison
from training import evaluate_epoch, load_checkpoint, save_checkpoint, train_epoch


PAD_ID = 0
VOCAB_SIZE = 40


def test_training_split_is_stratified_and_never_opens_test_file(monkeypatch):
    datasets = pytest.importorskip("datasets")
    hub = pytest.importorskip("huggingface_hub")
    features = datasets.Features(
        {
            "text": datasets.Value("string"),
            "label": datasets.ClassLabel(names=["negative", "positive"]),
        }
    )
    official_train = datasets.Dataset.from_dict(
        {
            "text": [f"train-{index}" for index in range(25_000)],
            "label": [index % 2 for index in range(25_000)],
        },
        features=features,
    )

    def download_training_file(*, repo_id, repo_type, filename, revision):
        assert repo_id == IMDB_DATASET_NAME
        assert repo_type == "dataset"
        assert revision == IMDB_DATASET_REVISION
        assert filename == "plain_text/train-00000-of-00001.parquet"
        return "train.parquet"

    def read_training_file(builder, *, data_files, split):
        assert builder == "parquet"
        assert split == "train"
        assert data_files == {"train": "train.parquet"}
        return official_train

    monkeypatch.setattr(hub, "hf_hub_download", download_training_file)
    monkeypatch.setattr(datasets, "load_dataset", read_training_file)
    split = load_imdb_splits()

    train_texts = set(split["train"]["text"])
    validation_texts = set(split["validation"]["text"])
    assert set(split) == {"train", "validation"}
    assert len(split["train"]) == 20_000
    assert len(split["validation"]) == 5_000
    assert split["train"]["label"].count(1) == 10_000
    assert split["validation"]["label"].count(1) == 2_500
    assert train_texts.isdisjoint(validation_texts)
    assert train_texts | validation_texts == set(official_train["text"])


def test_tokenization_truncates_without_removing_raw_text():
    datasets = pytest.importorskip("datasets")
    raw = datasets.DatasetDict(
        {
            "train": datasets.Dataset.from_dict(
                {"text": ["one two three four"], "label": [1]}
            )
        }
    )

    class FakeTokenizer:
        def __call__(self, texts, truncation, max_length):
            assert truncation is True
            input_ids = [[101] + list(range(10, 10 + len(text.split()))) for text in texts]
            input_ids = [ids[:max_length] for ids in input_ids]
            return {
                "input_ids": input_ids,
                "attention_mask": [[1] * len(ids) for ids in input_ids],
            }

    tokenized = tokenize_splits(raw, FakeTokenizer(), max_length=3)

    assert raw["train"][0]["text"] == "one two three four"
    assert "text" not in tokenized["train"].column_names
    assert tokenized["train"][0]["input_ids"] == [101, 10, 11]


def test_collator_dynamically_pads_ids_and_masks():
    collator = SentimentCollator(pad_token_id=PAD_ID)
    batch = collator(
        [
            {"input_ids": [4, 5, 6], "attention_mask": [1, 1, 1], "label": 1},
            {"input_ids": [7], "attention_mask": [1], "label": 0},
        ]
    )

    assert batch["input_ids"].tolist() == [[4, 5, 6], [7, 0, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"].tolist() == [1, 0]


@torch.no_grad()
def test_mean_pooling_ignores_right_padding_and_keeps_batch_dimension():
    torch.manual_seed(1)
    model = MeanPoolingClassifier(
        vocab_size=VOCAB_SIZE, embedding_dim=8, pad_token_id=PAD_ID
    ).eval()

    short_ids = torch.tensor([[2, 3, 4]])
    short_mask = torch.tensor([[1, 1, 1]])
    padded_ids = torch.tensor([[2, 3, 4, 0, 0]])
    padded_mask = torch.tensor([[1, 1, 1, 0, 0]])

    short_logits = model(short_ids, short_mask)
    padded_logits = model(padded_ids, padded_mask)

    assert short_logits.shape == (1,)
    torch.testing.assert_close(short_logits, padded_logits)


@torch.no_grad()
def test_cnn_ignores_padding_even_when_sequence_is_shorter_than_a_kernel():
    model = CNNClassifier(
        vocab_size=VOCAB_SIZE,
        embedding_dim=1,
        filters=1,
        kernel_sizes=(2, 5),
        pad_token_id=PAD_ID,
        dropout=0.0,
    ).eval()

    # A size-two window ending in padding scores 2; valid windows score 1.
    # The size-five filter scores 3 everywhere but has no valid window.
    model.embedding.weight.fill_(1)
    model.embedding.weight[PAD_ID].zero_()
    model.convolutions[0].weight.copy_(torch.tensor([[[0.0, -1.0]]]))
    model.convolutions[0].bias.fill_(2)
    model.convolutions[1].weight.zero_()
    model.convolutions[1].bias.fill_(3)
    model.classifier.weight.fill_(1)
    model.classifier.bias.zero_()

    short_ids = torch.tensor([[8, 9, 10]])
    short_mask = torch.tensor([[1, 1, 1]])
    padded_ids = torch.tensor([[8, 9, 10, 0, 0, 0, 0]])
    padded_mask = torch.tensor([[1, 1, 1, 0, 0, 0, 0]])

    short_logits = model(short_ids, short_mask)
    padded_logits = model(padded_ids, padded_mask)

    torch.testing.assert_close(short_logits, torch.tensor([1.0]))
    torch.testing.assert_close(short_logits, padded_logits)


@torch.no_grad()
def test_bilstm_mixed_length_batch_matches_individual_unpadded_sequences():
    torch.manual_seed(3)
    model = BiLSTMClassifier(
        vocab_size=VOCAB_SIZE,
        embedding_dim=8,
        hidden_dim=6,
        pad_token_id=PAD_ID,
        dropout=0.0,
    ).eval()

    ids = torch.tensor([[11, 12, 0, 0], [13, 14, 15, 16], [17, 0, 0, 0]])
    mask = ids.ne(PAD_ID)
    batch_logits = model(ids, mask)

    assert batch_logits.shape == (3,)
    for index, length in enumerate(mask.sum(dim=1).tolist()):
        unpadded_ids = ids[index : index + 1, :length]
        unpadded_mask = mask[index : index + 1, :length]
        individual_logits = model(unpadded_ids, unpadded_mask)
        torch.testing.assert_close(batch_logits[index : index + 1], individual_logits)


@torch.no_grad()
def test_distilbert_checkpoint_restores_single_logits_and_binary_loss(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    config = transformers.DistilBertConfig(
        vocab_size=VOCAB_SIZE,
        max_position_embeddings=32,
        n_layers=1,
        n_heads=2,
        dim=16,
        hidden_dim=32,
        dropout=0.0,
        attention_dropout=0.0,
        seq_classif_dropout=0.0,
        num_labels=1,
    )
    tiny_transformer = transformers.DistilBertForSequenceClassification(config)
    model = DistilBERTClassifier(transformer=tiny_transformer).eval()

    batch = SentimentCollator(PAD_ID)(
        [{"input_ids": [1, 4, 5, 2], "label": 0}, {"input_ids": [1, 6, 2], "label": 1}]
    )
    logits = model(batch["input_ids"], batch["attention_mask"])
    assert logits.shape == (2,)

    path = tmp_path / "distilbert.pt"
    save_checkpoint(path, model, {"model_name": "distilbert", "model_kwargs": {}})
    checkpoint = load_checkpoint(path)
    assert checkpoint["metadata"]["model_config"]["dim"] == config.dim

    def unexpected_download(*args, **kwargs):
        pytest.fail("The saved configuration should be sufficient for restoration")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", unexpected_download)
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification, "from_pretrained", unexpected_download
    )
    restored = build_checkpoint_model(checkpoint["metadata"], VOCAB_SIZE, PAD_ID).eval()
    restored.load_state_dict(checkpoint["model_state_dict"])
    torch.testing.assert_close(restored(batch["input_ids"], batch["attention_mask"]), logits)
    metrics = evaluate_epoch(restored, [batch], nn.BCEWithLogitsLoss(), torch.device("cpu"))
    assert metrics["loss"] == pytest.approx(
        nn.functional.binary_cross_entropy_with_logits(logits, batch["labels"]).item()
    )


class LookupModel(nn.Module):
    """Return fixed logits so metric totals can be checked exactly."""

    def __init__(self):
        super().__init__()
        self.register_buffer("logits", torch.tensor([0.0, 2.0, -2.0, 2.0]))

    def forward(self, input_ids, attention_mask):
        del attention_mask
        return self.logits[input_ids[:, 0]]


def test_evaluation_metrics_are_weighted_by_samples_not_batches():
    examples = [
        {"input_ids": [1], "attention_mask": [1], "labels": 1},
        {"input_ids": [2], "attention_mask": [1], "labels": 0},
        {"input_ids": [3], "attention_mask": [1], "labels": 0},
    ]
    dataloader = DataLoader(
        examples,
        batch_size=2,
        shuffle=False,
        collate_fn=SentimentCollator(pad_token_id=PAD_ID),
    )
    criterion = nn.BCEWithLogitsLoss()

    metrics = evaluate_epoch(
        LookupModel(), dataloader, criterion, device=torch.device("cpu")
    )

    expected_losses = nn.functional.binary_cross_entropy_with_logits(
        torch.tensor([2.0, -2.0, 2.0]),
        torch.tensor([1.0, 0.0, 0.0]),
        reduction="none",
    )
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["loss"] == pytest.approx(expected_losses.mean().item())
    assert metrics["num_examples"] == 3


def test_checkpoint_round_trip_restores_parameters(tmp_path: Path):
    model_kwargs = {
        "vocab_size": VOCAB_SIZE,
        "embedding_dim": 8,
        "pad_token_id": PAD_ID,
    }
    model = MeanPoolingClassifier(**model_kwargs)
    original_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    checkpoint_path = tmp_path / "mean.pt"

    save_checkpoint(
        checkpoint_path,
        model,
        metadata={
            "model_name": "mean",
            "model_kwargs": model_kwargs,
            "epoch": 2,
            "validation_loss": 0.5,
        },
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(10.0)

    checkpoint = load_checkpoint(
        checkpoint_path, model=model, map_location=torch.device("cpu")
    )

    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original_state[name])
    assert checkpoint["metadata"]["model_name"] == "mean"
    assert checkpoint["metadata"]["epoch"] == 2


@pytest.mark.parametrize("validation_loss", [float("nan"), float("inf")])
def test_fit_rejects_non_finite_loss_without_restoring_stale_checkpoint(
    tmp_path, monkeypatch, validation_loss
):
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    path = tmp_path / "stale.pt"
    save_checkpoint(path, model, {"previous_run": True})
    monkeypatch.setattr(training, "train_epoch", lambda *_: {"loss": 0.5, "accuracy": 0.5})
    monkeypatch.setattr(
        training, "evaluate_epoch", lambda *_: {"loss": validation_loss, "accuracy": 0.5}
    )

    def unexpected_restore(*args, **kwargs):
        pytest.fail("A failed run must not load a previous checkpoint")

    monkeypatch.setattr(training, "load_checkpoint", unexpected_restore)
    with pytest.raises(RuntimeError, match="Non-finite validation loss at epoch"):
        training.fit_model(model, [], [], optimizer, torch.device("cpu"), 1, 1, path, {})


def test_fit_restores_best_weights_from_current_run(tmp_path, monkeypatch):
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    losses = iter((0.3, 0.6))
    weights = iter((1.0, 2.0))

    def train_epoch_with_known_weights(*args):
        with torch.no_grad():
            model.weight.fill_(next(weights))
        return {"loss": 0.5, "accuracy": 0.5}

    monkeypatch.setattr(training, "train_epoch", train_epoch_with_known_weights)
    monkeypatch.setattr(
        training, "evaluate_epoch", lambda *_: {"loss": next(losses), "accuracy": 0.5}
    )
    path = tmp_path / "best.pt"
    result = training.fit_model(model, [], [], optimizer, torch.device("cpu"), 2, 1, path, {})

    assert result["best_epoch"] == 1
    torch.testing.assert_close(model.weight, torch.tensor([[1.0]]))
    assert load_checkpoint(path)["metadata"]["best_epoch"] == 1


@pytest.mark.parametrize("split", [None, "test"])
def test_evaluate_keeps_smoke_checkpoint_off_official_test(tmp_path, monkeypatch, split):
    datasets = pytest.importorskip("datasets")
    path = tmp_path / "mean_smoke.pt"
    model = MeanPoolingClassifier(VOCAB_SIZE, embedding_dim=8, pad_token_id=PAD_ID)
    save_checkpoint(
        path,
        model,
        {
            "model_name": "mean",
            "model_kwargs": {"embedding_dim": 8},
            "tokenizer_name": "local-tokenizer",
            "max_length": 8,
            "seed": 42,
            "run_type": "smoke",
        },
    )
    args = ["evaluate.py", "--checkpoint", str(path), "--results-dir", str(tmp_path)]

    def unexpected_test_load(*args, **kwargs):
        pytest.fail("A smoke checkpoint must never reach the official test loader")

    monkeypatch.setattr(evaluate, "load_imdb_test", unexpected_test_load)
    if split == "test":
        monkeypatch.setattr(sys, "argv", args + ["--split", "test"])
        monkeypatch.setattr(evaluate, "load_tokenizer", unexpected_test_load)
        with pytest.raises(ValueError, match="full"):
            evaluate.main()
        return

    class FakeTokenizer:
        pad_token_id = PAD_ID

        def __len__(self):
            return VOCAB_SIZE

        def __call__(self, texts, **kwargs):
            return {"input_ids": [[1, 2] for _ in texts]}

    def validation_splits(*, seed, validation_limit, revision):
        assert seed == 42
        assert validation_limit == 128
        validation = datasets.Dataset.from_dict({"text": ["a", "b"], "label": [0, 1]})
        return datasets.DatasetDict({"validation": validation})

    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(evaluate, "load_imdb_splits", validation_splits)
    monkeypatch.setattr(evaluate, "load_tokenizer", lambda _: FakeTokenizer())
    monkeypatch.setattr(evaluate, "plot_confusion_matrix", lambda *_: None)
    evaluate.main()

    record_path = next(path for path in tmp_path.glob("*.json") if "_errors" not in path.stem)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["num_examples"] == 2
    assert "test" not in record["evaluation_type"]
    assert not (tmp_path / "model_comparison.csv").exists()


def test_comparison_rejects_a_different_evaluation_batch_size(tmp_path):
    record = {
        "model_name": "mean",
        "evaluation_type": "full_test",
        "test_examples": 25_000,
        "dataset_revision": "a-revision",
        "seed": 42,
        "max_length": 256,
        "batch_size": 16,
        "tokenizer_name": "a-tokenizer",
        "hardware": {"device": "cpu"},
        "software": {"torch": "a-version"},
        "training_hardware": {"device": "cpu"},
        "training_software": {"torch": "a-version"},
        "timing_method": "an-evaluation-method",
    }
    check_comparison_settings([record, dict(record, model_name="cnn")])
    with pytest.raises(ValueError, match="batch_size"):
        write_model_comparison(
            [record, dict(record, model_name="cnn", batch_size=32)], tmp_path
        )
    assert not (tmp_path / "model_comparison.csv").exists()


def test_tiny_synthetic_training_reduces_loss():
    torch.manual_seed(4)
    examples = [
        {"input_ids": [1, 1], "attention_mask": [1, 1], "labels": 1},
        {"input_ids": [2, 2], "attention_mask": [1, 1], "labels": 0},
    ] * 4
    dataloader = DataLoader(
        examples,
        batch_size=4,
        shuffle=False,
        collate_fn=SentimentCollator(pad_token_id=PAD_ID),
    )
    model = MeanPoolingClassifier(
        vocab_size=VOCAB_SIZE, embedding_dim=6, pad_token_id=PAD_ID
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    criterion = nn.BCEWithLogitsLoss()

    losses = []
    for _ in range(12):
        metrics = train_epoch(
            model,
            dataloader,
            optimizer,
            criterion,
            device=torch.device("cpu"),
        )
        losses.append(metrics["loss"])

    assert losses[-1] < losses[0]
    assert metrics["accuracy"] >= 0.75
