# Training and evaluation

## Pipeline at a glance

```
config.yaml ──► scripts/train.py ──► models/<run>/        model.pt, config.json, tokenizer/, val_logits.npz
                                      results/<run>/train_report.json
                     │
                     ▼
            scripts/evaluate.py ──►  models/<run>/temperatures.json
                                      results/<run>/metrics[_final][_bfloat16].json
                                      results/<run>/plots/*_reliability_{before,after}.png
```

`<run>` is the config file name without extension (`configs/emails.yaml` → `emails`), or the name of the
folder given to `train.py --out-dir`.

The examples on this page use a config for customer emails, made from
[`configs/template.yaml`](../configs/template.yaml). The bundled, working config is
[`configs/procurement.yaml`](../configs/procurement.yaml), described in [experiment.md](experiment.md).

## Configuration

```yaml
dataset:
  train: data/splits/emails/train.parquet
  validation: data/splits/emails/validation.parquet
  test: data/splits/emails/test.parquet
  text_column: text                       # optional, default: text

questions:
  - name: refund_requested                # head name, also the key in predictions
    type: yesno                           # choice | yesno | score
    label_column: refund_requested
    weight: 1.0                           # weight of this head in the total loss (default 1.0)
  - name: category
    type: choice                          # classes = sorted distinct labels found in train
    label_column: category
  - name: frustration
    type: score
    label_column: frustration
    levels: [1, 2, 3, 4, 5]               # required for score; order matters

training:                       # optional: every key below is the default
  model: jhu-clsp/mmBERT-base   # any Hugging Face encoder loadable with AutoModel
  max_length: 1024              # tokens; longer texts are truncated
  lr: 3.0e-5
  batch_size: 8
  epochs: 5                     # maximum; early stopping usually ends sooner
  weight_decay: 0.01
  warmup_ratio: 0.1
  seed: 42
```

`dataset` and `questions` are required. The `training` section, or any key in it, can be left out: the
defaults above are used (`TRAINING_DEFAULTS` in `src/data.py`).

Question types:

- **`choice`** — the classes are the distinct labels in the training split. A label that appears in
  validation/test but not in train is an error.
- **`yesno`** — always the classes `no`, `yes`.
- **`score`** — classes are the `levels`, treated as ordered categories. Predictions also report the
  expected value `Σ p(level) · level`.

Choose `max_length` from your data: a page-long document needs ~1024 tokens, a short message fits in
64–128.

### Memory and time

Training memory has a fixed part and a variable part:

- **Fixed, about 4.6 GB**: weights, gradients and AdamW states, all in fp32, for the 307M parameters of
  mmBERT-base. Two thirds of them (197M) are the embeddings of its 256k-token vocabulary.
- **Variable**: the activations, which grow with `batch_size` × the length of the longest document in each
  batch (capped at `max_length`).

With documents of a few hundred tokens, `batch_size` 1–4 fits in an 8 GB GPU. Lower `batch_size` if you run
out of GPU memory; above 8 the throughput hardly improves. Without a GPU training runs on the CPU, roughly
70 times slower. Measured times and memory for the bundled task are in
[results.md](results.md#training-cost).

## Model

`src/model.py` — `MultiHeadClassifier`:

- a shared encoder (`AutoModel.from_pretrained(training.model)`);
- **mean pooling** over non-padding tokens (`cls` pooling is also implemented);
- one head per question: `Dropout(0.1) → Linear(hidden_size, n_classes)`.

One forward pass of the encoder answers every question.

## Loss

`src/losses.py` — the sum over questions of `weight × mean cross-entropy`, where each head's mean is taken only
over the examples that have a label for that question. Rows with an empty label cell (`MISSING_LABEL = -1`)
are masked out, so datasets that label different subsets of questions can be mixed freely.

## Training

```bash
python scripts/train.py --config configs/emails.yaml [--seed 7] [--out-dir models/other]
```

- AdamW, linear warmup (`warmup_ratio`) then linear decay, gradient clipping at 1.0.
- bf16 autocast on CUDA, fp32 on CPU. Without a GPU training runs on the CPU, much more slowly.
- A progress bar per epoch shows batches done, speed, time left, and the current loss, running-average
  loss and learning rate; a second bar follows the validation pass.
- After each epoch: validation NLL and accuracy per head. **Early stopping** on total validation loss
  (weighted sum of per-head NLL) with patience 1. The best epoch's weights are kept.
- Saves the weights, `config.json` (model name, pooling, max length, question specs with their classes,
  dataset paths), the tokenizer, and the best epoch's **validation logits** (`val_logits.npz`) that
  `evaluate.py` uses for calibration.
- `results/<run>/train_report.json`: seed, git commit, training time, per-epoch history.
- **Runs are not bit-for-bit reproducible on a GPU**, even with the same seed: GPU kernels are not
  deterministic. Scores on a validation set of hundreds of documents barely move, but answers on individual
  documents can change. Compare variants over a few seeds (`--seed 1`, `--seed 2`, …), not over a single run.

## Calibration and evaluation

```bash
python scripts/evaluate.py --model-dir models/emails            # validation
python scripts/evaluate.py --model-dir models/emails --final    # test
python scripts/evaluate.py --model-dir models/emails --dtype bfloat16
```

1. **Temperature scaling** (`src/calibration.py`): for each head a single temperature `T` is fitted to minimise
   NLL on the cached validation logits (bounded search, `T ∈ [0.05, 20]`), and written to
   `models/<run>/temperatures.json`. Predictions then use `softmax(logits / T)`. Accuracy doesn't change;
   the confidence becomes honest on documents like those of the validation set. If validation is synthetic,
   it says little about real documents ([results.md](results.md#reference-run)).
2. **Metrics** per head, before and after calibration: accuracy, macro-F1, NLL, Brier score, ECE (10 bins),
   per-class precision/recall/F1, confusion matrix.
3. **Reliability diagrams** (fp32 runs only) in `results/<run>/plots/`.

Only `evaluate.py --final` (and `baseline.py --final`) read the test split. Tune everything on validation and
run `--final` once at the end.

`--dtype bfloat16` re-runs inference in bf16 (the precision `src.predict` uses by default on GPU) to check
that it doesn't hurt calibration; results go to `metrics_bfloat16.json`.

Output files: `metrics.json` (validation), `metrics_final.json` (test), `*_bfloat16.json` variants. Each includes
the temperatures, per-head reports, git commit and library versions.

## Baseline

```bash
python scripts/baseline.py --config configs/emails.yaml [--final]
```

TF-IDF (word 1–2-grams + character 2–5-grams) and one logistic regression per question, written to
`results/<run>/baseline_metrics.json` (`baseline_metrics_final.json` with `--final`). If the fine-tuned
model doesn't clearly beat it, suspect the data first.

## Tests

```bash
pytest -q
```

The unit tests use a fake encoder and tokenizer and small in-memory datasets, so they need no downloads,
trained model or GPU.
