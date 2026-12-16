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
python train.py --model mean --epochs 8 --batch-size 64 --seed 42 --max-length 256 --patience 2
python train.py --model cnn --epochs 8 --batch-size 64 --seed 42 --max-length 256 --patience 2
python train.py --model bilstm --epochs 6 --batch-size 64 --seed 42 --max-length 256 --patience 2
python train.py --model distilbert --epochs 2 --batch-size 8 --seed 42 --max-length 256 --patience 2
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

All four models trained in one Google Colab session on a Tesla T4. The environment used Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 5.24.1, and Datasets 4.8.5. See the [dependency snapshot](results/experiment-requirements.txt) for exact versions. Each final evaluation used the 25,000 official test reviews, batch size 16, and the checkpoint selected by validation loss.

| Model | Test accuracy | Precision | Recall | F1 | Train (s) | Test (s) | Reviews/s | Trainable parameters | Checkpoint (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean pooling | 85.64% | 0.8608 | 0.8504 | 0.8556 | 86.6 | 11.51 | 2,171.2 | 3,906,945 | 14.91 |
| CNN | 85.88% | 0.8575 | 0.8606 | 0.8590 | 118.6 | 14.32 | 1,746.0 | 4,061,017 | 15.50 |
| BiLSTM | 80.52% | 0.7760 | 0.8582 | 0.8150 | 115.5 | 20.82 | 1,201.0 | 4,171,265 | 15.92 |
| DistilBERT | **90.14%** | 0.8699 | 0.9439 | **0.9054** | 1,109.4 | 193.90 | 128.9 | 66,954,241 | 255.46 |

Validation selected epochs 8, 7, 6, and 1 for mean pooling, CNN, BiLSTM, and DistilBERT, respectively. DistilBERT led the CNN by 4.26 percentage points in accuracy. Mean pooling had the smallest checkpoint and processed about 17 times as many reviews per second as DistilBERT. The CNN was the strongest model trained from scratch. The BiLSTM had the most false positives, with 3,096 negative reviews predicted as positive.

The [comparison CSV](results/model_comparison.csv) contains the unrounded measurements. See the [training time](results/training_time.png) and [inference throughput](results/inference_throughput.png) plots.

![Test accuracy and F1 by model](results/model_scores.png)

| Model | Training and validation curves | Official test confusion matrix |
| --- | --- | --- |
| Mean pooling | [Curves](results/mean_full_training_curves.png) | [Confusion matrix](results/mean_full_test_confusion.png) |
| CNN | [Curves](results/cnn_full_training_curves.png) | [Confusion matrix](results/cnn_full_test_confusion.png) |
| BiLSTM | [Curves](results/bilstm_full_training_curves.png) | [Confusion matrix](results/bilstm_full_test_confusion.png) |
| DistilBERT | [Curves](results/distilbert_full_training_curves.png) | [Confusion matrix](results/distilbert_full_test_confusion.png) |

The Colab checkpoints are stored in `MyDrive/NeuralSentiment/colab-run/checkpoints`. The earlier RTX 3050 run is archived separately.

Smoke checks use a small validation sample and verify that the pipeline runs. The comparison table is reserved for full test evaluations.

The offline suite checks stratified splitting, dynamic padding, masked CNN pooling, mixed-length BiLSTM batching, DistilBERT loss and restoration, sample-weighted metrics and test-set isolation.

The archived exercise contains a saved 99.23% test accuracy, but it is not a valid project result: the current model cell is incomplete, the saved output has a different number of epochs from the code cell, and the reported test behavior is inconsistent with validation. The extended project removes that number from its reports rather than treating it as reproducible evidence.

## Error analysis

`evaluate.py` stores up to 20 misclassified validation reviews per model. Three examples from this run illustrate how praise and criticism can appear in the same review.

- Validation review 20 was labeled negative but scored 0.57 positive from DistilBERT and 0.70 from the CNN. The reviewer criticized the production while praising the premise and describing how it held their attention.
- Validation review 19 was labeled negative but scored 0.66 positive from BiLSTM. The reviewer praised the preceding film while criticizing the sequel under review.
- Validation review 50 was labeled positive but scored 0.25 positive from DistilBERT. It opened by criticizing Jackie Chan's recent work and later praised a stunt. The tokenized input filled the 256-token limit. The limit flag alone cannot establish whether the later praise was omitted.

These are examples from the saved validation errors. The test set was used for aggregate scoring.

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

Open [the Colab notebook](notebooks/Neural_Sentiment_Colab.ipynb), select a GPU runtime, and run setup. The notebook prompts for the source ZIP if it is missing from Drive. Use the fixed training plan or set `RUN_FINAL_TEST = False` to review validation results before final evaluation. The notebook saves checkpoints, metrics, and plots to Drive and checks that the runtime matches any existing run.

## Limitations

- Full IMDb experiments are computationally expensive, especially DistilBERT fine-tuning.
- Truncation can remove sentiment evidence from long reviews.
- Scratch models use a tokenizer vocabulary created for DistilBERT rather than a vocabulary trained specifically for each architecture.
- Reproducibility reduces randomness but exact GPU results can still differ between hardware and library versions.
- The project performs binary English movie-review classification only.

The benchmark covers one fixed split and one training seed. Throughput measurements apply to the Colab T4 environment used for the run.

## Course attribution

The unchanged source exercise is in `notebooks/Neural_Networks_Exercise_NPFL124_original.ipynb`. It was curated by Jindřich Libovický for the 2023–2024 NPFL124 Natural Language Processing course at Charles University and was based on Ben Trevett's PyTorch sentiment-analysis notebooks. See [NOTICE.md](NOTICE.md) for the separation between original course material and the later extensions.
