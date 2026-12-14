# Neural Network Sentiment Classification

A small comparative study of four neural-network architectures for IMDb sentiment classification using PyTorch and Hugging Face. The project extends an NPFL124 university exercise while keeping the implementation readable enough to explain line by line in an undergraduate technical interview.

## What is implemented

All models use the same `distilbert-base-uncased` WordPiece tokenizer and the same dataset partitions. They expose the same forward method and produce one binary logit per review.

| Model | Main idea | Padding handling |
| --- | --- | --- |
| Mean-pooled embeddings | Trainable token embeddings, average pooling, linear classifier | The attention mask removes padded embeddings from both the sum and divisor. |
| CNN | Trainable embeddings, parallel 1-D convolutions with kernel sizes 3/4/5, ReLU, max pooling, dropout | Convolution windows touching padding are excluded before max pooling. |
| BiLSTM | Trainable embeddings and a bidirectional LSTM, followed by dropout and a linear classifier | Packed sequences assume contiguous valid tokens followed by right padding. The collator supplies this layout. |
| DistilBERT | Pretrained `distilbert-base-uncased` with a one-logit classification head | DistilBERT receives only input IDs and its attention mask. |

The scratch models learn their embeddings from the IMDb training split. The DistilBERT training path fine-tunes pretrained language-model weights.

The mean baseline is fast and easy to interpret but discards word order. The CNN learns local phrase patterns efficiently but only within its convolution windows. The BiLSTM represents longer ordered sequences, although its recurrent computation is slower to parallelize. DistilBERT provides contextual pretrained representations and is expected to be strongest, but it has far more parameters and the highest memory and compute cost. These are architectural expectations, not substitutes for measured results.

The technical stack is Python, PyTorch, Hugging Face Transformers and Datasets, Matplotlib, and pytest. No training framework or configuration system is added.

## Dataset and split

The project loads a [pinned revision of IMDb](https://huggingface.co/datasets/stanfordnlp/imdb/commit/e6281661ce1c48d982bc483cf8a173c1bbeb5d31) through Hugging Face `datasets`.

- 20,000 reviews for training;
- 5,000 reviews for validation, stratified from the official training split with seed 42;
- the untouched official 25,000-review test split for final evaluation.

Tokenization truncates to 256 tokens by default and batches are padded dynamically. Use the same seed and tokenizer for every model. Training and validation load only the official training file. Final evaluation loads the separate official test file.

## Installation

Python 3.10 or newer is recommended. Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
```

For a CUDA machine, install the PyTorch build recommended for that CUDA version first, then install the remaining requirements.

## Training

Each architecture can be trained independently. The defaults are intentionally modest: ten epochs and a learning rate of `1e-3` for scratch models, three epochs and `2e-5` for DistilBERT, early stopping patience of two, and validation-loss checkpoint selection.

```bash
python train.py --model mean --seed 42 --max-length 256
python train.py --model cnn --seed 42 --max-length 256
python train.py --model bilstm --seed 42 --max-length 256
python train.py --model distilbert --seed 42 --max-length 256
```

Useful options include `--max-length`, `--batch-size`, `--epochs`, `--learning-rate`, and `--seed`. A quick execution check can use a limited stratified sample:

```bash
python train.py --model mean --epochs 1 --train-samples 512 --validation-samples 128
python evaluate.py --checkpoint checkpoints/mean_smoke.pt --validation-samples 32
```

Limited runs use `run_type: "smoke"` and can only be evaluated on validation.

## Final evaluation and inference

Use validation metrics and errors to tune hyperparameters. For example, run `python evaluate.py --checkpoint checkpoints/mean_full_training.pt` to evaluate the full validation split. Once settings are fixed and all four checkpoints are selected, evaluate on the official test set using the same machine, environment and batch size for every model.

```bash
python evaluate.py --checkpoint checkpoints/mean_full_training.pt --split test --batch-size 16
python evaluate.py --checkpoint checkpoints/cnn_full_training.pt --split test --batch-size 16
python evaluate.py --checkpoint checkpoints/bilstm_full_training.pt --split test --batch-size 16
python evaluate.py --checkpoint checkpoints/distilbert_full_training.pt --split test --batch-size 16
```

Evaluation records accuracy, precision, recall, F1, a confusion matrix, evaluation time, throughput, trainable parameters, and checkpoint size. It updates `results/model_comparison.csv` and the comparison plots as compatible final-test records are added. Older checkpoints without the required training metadata can be used for validation. Train fresh checkpoints for final evaluation.

Predict one review without retraining:

```bash
python predict.py --checkpoint checkpoints/mean_full_training.pt --text "A thoughtful and beautifully acted film."
```

The command prints both class probabilities. A Gradio interface is deliberately omitted because it does not contribute to the architecture comparison.

## Reproducibility and timing

The code seeds Python, NumPy when available, and PyTorch. The training DataLoader has its own seeded generator. Checkpoints record the model settings, tokenizer, dataset revision, sequence length, seed, split sizes, best validation epoch and training environment. DistilBERT checkpoints also store the model configuration. Evaluation records its own hardware, evaluation batch size and exact software versions. For a complete dependency snapshot, run `python -m pip freeze` in the same environment and save the output with the final results.

Reported throughput times the evaluation loop, including batching, device transfers, forward passes, loss calculation and copying outputs back to the CPU. Tokenization is done before timing. CUDA is synchronized around the loop. The comparison rejects missing or mismatched settings. Use a fresh `--results-dir` when starting a comparison in a different environment or with different evaluation settings. Training time includes validation and best-checkpoint saves and reflects each model's own batch size and epoch count.

## Results

No full-dataset training was completed in the current local environment, so there are no benchmark values to report yet.

| Model | Test accuracy | Precision | Recall | F1 | Training time | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean pooling | Not run | Not run | Not run | Not run | Not run | Not run |
| CNN | Not run | Not run | Not run | Not run | Not run | Not run |
| BiLSTM | Not run | Not run | Not run | Not run | Not run | Not run |
| DistilBERT | Not run | Not run | Not run | Not run | Not run | Not run |

Smoke checks use a small validation sample and verify that the pipeline runs. The comparison table is reserved for full test evaluations.

The offline suite checks stratified splitting, dynamic padding, masked CNN pooling, mixed-length BiLSTM batching, DistilBERT loss and restoration, sample-weighted metrics and test-set isolation.

The archived exercise contains a saved 99.23% test accuracy, but it is not a valid project result: the current model cell is incomplete, the saved output has a different number of epochs from the code cell, and the reported test behavior is inconsistent with validation. The extended project removes that number from its reports rather than treating it as reproducible evidence.

## Error analysis

`evaluate.py` saves up to 20 misclassified validation reviews with their predicted probabilities. Use these examples to examine negation, sarcasm, mixed opinions and long reviews before choosing the final settings. `reached_max_length` means the tokenized input filled the configured length. A review of exactly that length can fit without losing tokens.

## Important fixes to the exercise

- completed attention-mask-aware mean pooling;
- retained the original CNN's useful embedding/`ModuleList`/convolution structure while masking invalid pooling windows;
- added a packed-sequence BiLSTM and a trainable DistilBERT classifier;
- made every model return the same `[batch]` logit shape;
- replaced unseeded splitting with a fixed, stratified split;
- replaced averages of batch accuracies/losses with sample-weighted epoch totals;
- separated validation-based selection from final test evaluation;
- added early stopping, checkpoint restoration, reproducible metadata, measured metrics, plots, and focused tests.

## Project structure

```text
neural-sentiment-classification/
├── data.py                 # IMDb split, tokenization and dynamic padding
├── models.py               # all four readable model classes
├── training.py             # shared train/evaluate loops and checkpoints
├── reporting.py            # simple measured-result plots and CSV output
├── train.py                # train one selected model
├── evaluate.py             # final test metrics and error examples
├── predict.py              # checkpoint-based command-line inference
├── tests/test_core.py      # essential offline correctness tests
├── notebooks/              # unchanged course exercise + clean extension
├── results/                # measured metrics and plots; smoke files stay local
└── checkpoints/            # generated weights (not committed)
```

## Running on Google Colab

Select a GPU runtime, upload or clone this folder, install `requirements.txt`, and run one model at a time. Store `checkpoints/` on Google Drive if a session may disconnect. For DistilBERT, start with batch size 16 and reduce it if GPU memory is insufficient. Run `evaluate.py` only after a full training run has selected its best validation checkpoint, then download the JSON/CSV/PNG result files.

## Limitations

- Full IMDb experiments are computationally expensive, especially DistilBERT fine-tuning.
- Truncation can remove sentiment evidence from long reviews.
- Scratch models use a tokenizer vocabulary created for DistilBERT rather than a vocabulary trained specifically for each architecture.
- Reproducibility reduces randomness but exact GPU results can still differ between hardware and library versions.
- The project performs binary English movie-review classification only.

The next step is to train all four models in one GPU environment, review validation metrics and errors, then freeze the selected checkpoints and run the final comparison.

## Course attribution

The unchanged source exercise is in `notebooks/Neural_Networks_Exercise_NPFL124_original.ipynb`. It was curated by Jindřich Libovický for the 2023–2024 NPFL124 Natural Language Processing course at Charles University and was based on Ben Trevett's PyTorch sentiment-analysis notebooks. See [NOTICE.md](NOTICE.md) for the separation between original course material and the later extensions.
