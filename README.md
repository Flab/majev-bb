# majev-bb

*Maybe Another Jev Based on Bert*

**An experiment: answering several questions about a document in one encoder pass, each with a calibrated
probability distribution.**

## Link to the article

https://main--itsallaboutsomething.netlify.app/projects/maybe_another_jev_bert/maybe_another_jev_bert_en/

## What it is

majev-bb is a personal experiment, shared as the code companion of an article that walks through
the reasoning behind it. The starting point was TypeSafe's Jev. TypeSafe has published neither the
architecture, nor the weights, nor a technical paper; it has only said that Jev is transformer-based, trained
on synthetic data only, not autoregressive, answers all the questions about the same state in a single query,
and has calibrated probabilities. The question behind this project was: *since decision problems are very
vertical, why not build something similar on a small BERT-like model that is quick and easy to fine-tune?*

This is **not** a reconstruction of Jev and **not** a paper. The architecture is not new either: a shared
encoder, one classification head per question, and a separate temperature per head for calibration. It is a
combination of well-known pieces, from multi-task BERT models such as MT-DNN to the intent/slot classifiers of
voice NLU systems. What the project tries to share is the path: why an encoder rather than a decoder, how the
heads, the loss and the calibration fit together, and what happens when a model trained only on synthetic
documents meets a real one.

The code contains the minimum needed to try the idea out, so take it for what it is. Questions, remarks
and corrections are welcome.

### How it works

majev-bb fine-tunes a multilingual encoder ([mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base)). The
document is encoded once, and every question is answered by its own head on top of that shared
representation. Questions are declared in a YAML file and come in three types:

| type     | example                                   | output                                      |
| -------- | ----------------------------------------- | ------------------------------------------- |
| `choice` | *Which category is the email about?*      | distribution over classes learned from data |
| `yesno`  | *Does the customer ask for a refund?*     | distribution over `no` / `yes`              |
| `score`  | *How frustrated is the customer, 1–5?*    | distribution over levels + expected value   |

- **Calibration.** After training, a temperature is fitted per head on the validation set, so that a reported
  `0.9` should mean "right about 90% of the time" on documents like those of the validation set. Calibrated
  on synthetic documents, it says little about real ones: the bundled experiment shows it.
- **Partial labels.** A document labelled for only some of the questions still trains those heads; the loss
  is masked per question.
- **Data.** Real labelled documents, synthetic documents generated from rules, or a mix of both.
- **Use.** From Python, from the command line, or behind an Ollama-compatible `/api/chat` endpoint.

## Getting started

There are two ways to use the project: [try the bundled experiment](#try-the-bundled-experiment), or
[build your own](#build-your-own-experiment) with your documents and your questions.

The repository ships the code, the data generators and a real sample document, but no trained model, on
purpose: training the model yourself, changing what goes into it and watching what changes is the point of
the experiment.

### Install

Python 3.12. Everything runs on the CPU too; a CUDA GPU is used automatically when present. Training fits in
8 GB of VRAM with `batch_size` up to 4; the default of 8 needs about 8.5 GB, so a 10 GB card or more.

```bash
git clone <repository-url> majev-bb && cd majev-bb
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_env.py      # versions, GPU (if any); downloads mmBERT-base (~1.2 GB) once
```

Run all commands from the repository root.

### Try the bundled experiment

The bundled experiment reads **Italian purchase requests** and checks them against the company procurement
policy stated inside each document: is the Finance approval there when required, are there enough formal
supplier quotes, should the request be approved, held or rejected, and how urgent is it. It asks: **can a
model trained only on synthetic documents handle a real one?**

```bash
python scripts/prepare_procurement.py                           # generate the synthetic data
python scripts/train.py    --config configs/procurement.yaml    # train: ~2 min on a laptop GPU, ~2 h on CPU
python scripts/evaluate.py --model-dir models/procurement       # calibrate + metrics in results/procurement/
python examples/classify_purchase_request.py                    # run it on a real document
```

The last command classifies a real purchase request the model has never seen, and compares each answer with
the one the policy gives. On synthetic validation data the model is almost always right and well
calibrated. On the real document it answers 2 of the 3 rule-derived questions correctly, and gets the third
**confidently wrong**: it mistakes a discount offered over the phone for a formal supplier quote.

The error is systematic (8 training runs out of 10, with p up to 0.99), so it comes from the data: the
synthetic documents don't teach the difference between a formal and an informal quote the way the real one
expresses it. And calibration fitted on synthetic documents doesn't help: it makes the model confident
whether it is right or not. Closing that gap is where the experiment gets interesting.

The task and the synthetic data generator are described in [docs/experiment.md](docs/experiment.md),
together with [things to try](docs/experiment.md#things-to-try): changing the generator, adding real
documents, swapping the encoder, adding a question. The full results, the training cost and a log of what
changed along the way are in [docs/results.md](docs/results.md).

### Build your own experiment

The example asks three questions about customer emails. To see the whole loop first, the template comes
with a small synthetic data generator for it:

```bash
python scripts/generate_template.py                      # 1,000 synthetic emails -> data/splits/emails/
cp configs/template.yaml configs/emails.yaml
python scripts/train.py    --config configs/emails.yaml  # ~30 s on a laptop GPU
python scripts/evaluate.py --model-dir models/emails
python -m src.predict --model-dir models/emails "Hi, I was charged twice for order 55123. Please refund me!"
```

Then make it yours, in four steps.

**1. Declare the questions.** Copy the template (if you haven't already), which contains the questions of
this example, and edit it:

```bash
cp configs/template.yaml configs/emails.yaml     # the file name becomes the run name: models/emails/
```

```yaml
dataset:
  train: data/splits/emails/train.parquet
  validation: data/splits/emails/validation.parquet
  test: data/splits/emails/test.parquet
questions:
  - name: category
    type: choice
    label_column: category
  - name: refund_requested
    type: yesno
    label_column: refund_requested
  - name: frustration
    type: score
    label_column: frustration
    levels: [1, 2, 3, 4, 5]
```

Training settings (model, `max_length`, learning rate, …) have defaults; see
[docs/training.md](docs/training.md#configuration).

**2. Prepare the data.** One row per document: the text plus one label column per question. Cells may be
left empty when a label is unknown. As a rough guide, you need a few hundred labelled documents per question,
more when a question has many classes.

```csv
id,text,category,refund_requested,frustration
M-001,"Hello, my order arrived damaged...",shipping,yes,4
M-002,"Can I change the delivery address?",shipping,no,1
M-003,"...",billing,,
```

```bash
python scripts/build_dataset.py --config configs/emails.yaml \
    --real data/real/emails.csv --out-dir data/splits/emails --stratify category
```

`data/real/` is git-ignored, so your documents are never committed. More formats and options:
[docs/datasets.md](docs/datasets.md).

Not enough real documents? If the answers follow from rules, generate synthetic ones: copy
`scripts/generate_template.py` and replace its facts, rules and text with yours.
[docs/synthetic.md](docs/synthetic.md) explains how, and how to check that the result teaches the model
to read rather than to match keywords. Keep some real documents to test on.

**3. Train and calibrate.**

```bash
python scripts/train.py    --config configs/emails.yaml     # -> models/emails/
python scripts/evaluate.py --model-dir models/emails        # temperatures, metrics and plots in results/emails/
```

`scripts/baseline.py --config configs/emails.yaml` trains a TF-IDF + logistic regression reference: if the
fine-tuned model doesn't clearly beat it, look at the data first.

**4. Ask the questions.**

```python
from src.predict import Predictor

predictor = Predictor.load("models/emails")
result = predictor.predict([email_text])[0]

result["category"]["answer"]          # e.g. "shipping"
result["category"]["probability"]     # e.g. 0.97
result["category"]["distribution"]    # e.g. {"shipping": 0.97, "billing": 0.02, ...}
result["frustration"]["expected"]     # e.g. 3.8
```

```bash
python -m src.predict --model-dir models/emails "$(cat email.txt)"
python -m src.serve   --model-dir models/emails --port 8420     # Ollama-compatible /api/chat
```

Output schema and server details: [docs/serving.md](docs/serving.md).

## Documentation

| document | contents |
| --- | --- |
| [docs/datasets.md](docs/datasets.md) | data format; real data; merging with synthetic data; labelling |
| [docs/synthetic.md](docs/synthetic.md) | generating a synthetic dataset: the pattern, output format, size, distractors, shortcuts, LLM rendering, testing on real documents |
| [docs/training.md](docs/training.md) | config reference, memory and time, model, loss, training loop, calibration, evaluation outputs, baseline |
| [docs/serving.md](docs/serving.md) | CLI, Python API, output schema, HTTP server |
| [docs/experiment.md](docs/experiment.md) | the purchase-request experiment: task, synthetic generator, things to try, real data |
| [docs/results.md](docs/results.md) | its results: reference run, run-to-run variation, training cost, log of changes |

## Repository layout

```
configs/
  procurement.yaml        config of the bundled experiment
  template.yaml           starting point for your own experiment
docs/                     datasets, synthetic data, training, serving, the experiment and its results
scripts/
  check_env.py            environment sanity check
  generate_template.py    minimal synthetic data generator, starting point for your own
  prepare_procurement.py  generate the experiment's synthetic dataset
  build_dataset.py        build splits from real data, synthetic data, or both
  train.py                training (early stopping on validation loss)
  evaluate.py             temperature fitting + metrics + reliability plots
  baseline.py             TF-IDF + logistic regression reference
src/
  data.py         question specs, label encoding, dataset/collate
  model.py        MultiHeadClassifier, save/load
  losses.py       masked multi-head cross-entropy
  calibration.py  per-head temperature scaling
  metrics.py      accuracy, macro-F1, NLL, Brier, ECE, reliability diagrams
  predict.py      Predictor (Python API + CLI)
  serve.py        Ollama-compatible HTTP server
examples/
  classify_purchase_request.py  run the trained model on a real document
  purchase_request_it.md        the real sample document (Italian)
tests/          unit tests: pytest -q (no downloads needed)
data/real/      your own labelled files (git-ignored)
results/        metrics and plots of the experiment's reference run
```

`data/splits` and `models/` are git-ignored: they are regenerated by the scripts above.

## Proposing a change

One pull request per idea, following these steps:

1. **Problem:** which limit of the current model you want to overcome, and the data that shows it.
2. **Formulation:** the equations of the current model and of the proposed one, in the same notation.
3. **Justification:** what the new model estimates and how it affects calibration, with a proof or with
   references to the papers that contain one.
4. **Code:** an implementation that matches the equations exactly.
5. **Verification:** one change at a time, compared with the current model over several random seeds, with the
   data and code needed to repeat the test.

## Acknowledgements

- [mmBERT](https://huggingface.co/jhu-clsp/mmBERT-base) (JHU CLSP), the multilingual encoder.
- [Ollama](https://ollama.com), optionally used to rewrite synthetic documents with a local LLM.

## License

[MIT](LICENSE) © 2026 Fabio Gagliardi
