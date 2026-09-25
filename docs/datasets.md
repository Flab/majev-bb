# Datasets: real, synthetic, or both

Everything the trainer reads is three Parquet files — `train`, `validation`, `test` — referenced by the
`dataset` section of a config. This page explains the expected format and the ways to produce those files:

1. [Real data only](#1-real-data-only)
2. [Real data merged with synthetic data](#2-real--synthetic)
3. [Synthetic data](#3-synthetic-data)

It ends with [how to label real documents](#labelling-real-documents).

The examples use a config `configs/emails.yaml`, copied from `configs/template.yaml`, with three questions
about customer emails: `category` (choice), `refund_requested` (yesno) and `frustration` (score, 1–5). For a
complete, working task see [experiment.md](experiment.md).

---

## Data format

One row per document. Columns:

| column | required | notes |
| --- | --- | --- |
| `id` | no | unique string. Generated (`real-00000`, …) when absent |
| text column | **yes** | name set by `dataset.text_column` in the config |
| one column per question | yes, but cells may be empty | name set by the question's `label_column` |

A real-data CSV looks like this:

```csv
id,text,category,refund_requested,frustration
M-001,"Hello, my order arrived damaged...",shipping,yes,4
M-002,"Can I change the delivery address?",shipping,no,1
M-003,"...",billing,,
```

Accepted label values (`scripts/build_dataset.py` normalises them):

| question type | accepted values | stored as |
| --- | --- | --- |
| `yesno` | `yes`/`no`, `si`/`sì`/`s` (Italian *yes*), `true`/`false`, `1`/`0`, `y`/`n` — any case | `"yes"` / `"no"` |
| `score` | one of the question's `levels`; `3`, `"3"` and `3.0` are all fine | `"3"` |
| `choice` | any string; the class set is whatever appears in the training split | stripped string |

**Empty cells are allowed.** An example with no label for a question simply doesn't contribute to that
head's loss or metrics (the loss is masked per head, see `src/losses.py`). So if you only have the
`category` for some documents, you can still use them.

Supported file types: `.csv`, `.tsv`, `.jsonl`, `.json`, `.parquet`. Several files can be passed at once.
Put them in `data/real/` — that folder is git-ignored so confidential documents are never committed.

---

## 1. Real data only

When you have enough labelled documents (as a rough guide, a few hundred per class for `choice` questions
and a few hundred per question overall):

```bash
python scripts/build_dataset.py \
    --config    configs/emails.yaml \
    --real      data/real/emails.csv \
    --out-dir   data/splits/emails \
    --stratify  category

python scripts/train.py    --config configs/emails.yaml     # dataset.* must point at data/splits/emails/
python scripts/evaluate.py --model-dir models/emails
```

`build_dataset.py` reads the text column, label columns, types and levels from the config.

If you already have your own train/validation/test split, you don't need `build_dataset.py` at all: write the
three Parquet files yourself (same columns, labels as strings as in the table above) and point the config at
them.

### Options

| flag | default | |
| --- | --- | --- |
| `--real FILE [FILE ...]` | — | real-data files |
| `--synthetic DIR` | — | folder with synthetic `{train,validation,test}.parquet` |
| `--out-dir DIR` | required | output folder |
| `--eval-on {real,all}` | `real` | see [below](#2-real--synthetic) |
| `--val-size`, `--test-size` | 0.15, 0.15 | fractions of the data that is split |
| `--stratify COLUMN` | none | keep class proportions equal across splits (falls back to random if impossible) |
| `--real-repeat N` | 1 | repeat real training rows N times, so a few hundred real documents aren't drowned by thousands of synthetic ones |
| `--id-prefix` | `real` | prefix for generated ids |
| `--seed` | 42 | |

The script also:

- drops real rows with empty text and exact duplicate texts (a duplicate in both train and test would
  inflate the scores);
- refuses ids that appear in both real and synthetic data;
- refuses a `choice` label that occurs in validation/test but never in train (training would crash on it);
- warns when validation or test have fewer than 30 rows;
- writes `manifest.json` next to the splits, with the options used and the label counts per split and source.

Every output row has a `source` column (`real` / `synthetic`), which lets you break metrics down by
source later.

---

## 2. Real + synthetic

Use this when you have some real labelled documents, but not enough to train on alone, and a generator that
produces synthetic ones (see [section 3](#3-synthetic-data)).

```bash
python scripts/generate_template.py --out-dir data/splits/emails_synthetic    # or your own generator
python scripts/build_dataset.py \
    --config     configs/emails.yaml \
    --real       data/real/emails.csv \
    --synthetic  data/splits/emails_synthetic \
    --out-dir    data/splits/emails_mixed \
    --stratify   category
```

By default (`--eval-on real`):

- the **real** documents are split 70/15/15 into train/validation/test;
- **all** synthetic documents (from all three of their splits) go into **train**;
- validation and test therefore contain **real documents only**.

That is usually what you want: temperatures are fitted on validation and the final report is computed on
test, so both should reflect the documents the model will see in production. Pass `--eval-on all` instead
to pool real and synthetic data and split them together.

Then create a config for this dataset. The config's file name becomes the run name, so
`configs/emails_mixed.yaml` produces `models/emails_mixed/` and `results/emails_mixed/`:

```bash
cp configs/emails.yaml configs/emails_mixed.yaml
# edit the dataset paths:
#   train:      data/splits/emails_mixed/train.parquet
#   validation: data/splits/emails_mixed/validation.parquet
#   test:       data/splits/emails_mixed/test.parquet

python scripts/train.py    --config configs/emails_mixed.yaml
python scripts/evaluate.py --model-dir models/emails_mixed
python scripts/evaluate.py --model-dir models/emails_mixed --final
```

### Tips

- **Compare against synthetic-only.** Train on the synthetic data alone too and evaluate it on the same real
  test set. If mixing doesn't beat it, the real documents are telling you something the generator doesn't
  model.
- **Tune `--real-repeat`.** With 1,500 synthetic and 150 real training rows, `--real-repeat 3` to `5` is a
  reasonable starting point. Choose it by validation loss, never by test.
- **Fix the generator from errors.** Real documents the model gets wrong are the best guide to what the
  generator is missing.

---

## 3. Synthetic data

When the answers follow from rules (a policy, a regulation, a checklist), labelled documents can be
generated instead of collected: draw the facts at random, compute each label from the facts with the rules,
and write the facts as text with paraphrases and distractors. The output is the same three Parquet files,
usable on their own or merged with real data as above.

[synthetic.md](synthetic.md) is the complete guide, with a minimal generator to start from
(`scripts/generate_template.py`, for the email example of this page).

---

## Labelling real documents

- **Label what the document says, not what happened.** If something happened but isn't in the text, the
  model cannot know about it: label it as missing.
- **Include the near misses.** Documents that almost satisfy a condition but don't are precisely the cases
  the model needs to see.
- **Leave a cell empty rather than guess.** Missing labels are masked; wrong ones are learned.
- **Two annotators on a sample.** If they disagree often on a question, that question's accuracy ceiling is
  lower than you think. Fix the guidelines before labelling more.
- **Keep a real test set frozen.** Decide it once and run `evaluate.py --final` on it only when you're done
  choosing models and options.
