# Synthetic data: generating your own training set

When the answers to your questions follow from rules (a policy, a regulation, a checklist, a support
procedure), you can generate labelled documents instead of collecting and labelling them by hand. This page
explains how, step by step, with two generators you can start from:

| generator | size | what it shows |
| --- | --- | --- |
| [`scripts/generate_template.py`](../scripts/generate_template.py) | ~160 lines | the minimal structure, on the customer emails of `configs/template.yaml` |
| [`scripts/prepare_procurement.py`](../scripts/prepare_procurement.py) | ~700 lines | a complete generator: many paraphrases, distractors, shortcut fixes, optional LLM rendering ([experiment.md](experiment.md#the-synthetic-data)) |

- [Try the template](#try-the-template)
- [The pattern](#the-pattern)
- [What a generator must write](#what-a-generator-must-write)
- [How many documents](#how-many-documents)
- [Making the text hard enough](#making-the-text-hard-enough)
- [Finding shortcuts](#finding-shortcuts)
- [Rendering with an LLM](#rendering-with-an-llm)
- [Testing on real documents](#testing-on-real-documents)

---

## Try the template

```bash
python scripts/generate_template.py                      # 1,000 emails -> data/splits/emails/
cp configs/template.yaml configs/emails.yaml
python scripts/train.py    --config configs/emails.yaml  # ~30 s on a laptop GPU
python scripts/evaluate.py --model-dir models/emails
python -m src.predict --model-dir models/emails "Hi, I was charged twice for order 55123. Please refund me!"
```

The generator prints the label distribution and writes the three splits that `configs/template.yaml` points
at. Then copy it, and replace the facts, rules and text with those of your domain.

---

## The pattern

Every document is built in three steps, each in its own function:

```python
facts  = generate_facts(rng)        # 1. what the document is about, drawn at random
labels = compute_labels(facts)      # 2. the answer to every question, derived by the rules
text   = render(rng, facts)         # 3. the facts written as text
```

**1. Facts.** Draw everything the rules depend on, plus the details that make a document realistic. In the
template: the issue, the order number, whether the customer wants a refund, the tone, how many times they
already wrote. Draw them independently unless a real dependency exists (only some issues can be refunded).

**2. Labels.** Compute each label from the facts, never from the text. Keep all the rules in one function:
it is your ground truth, the labels are correct by construction, and when a rule changes it changes in one
place. Labels can combine several facts: in the template, frustration is the tone plus one when the customer
has written at least twice before.

**3. Text.** Write the facts so that a reader could derive the labels from the text alone. Every fact the
rules use must appear in the text, clearly enough to be read; a fact that is not in the text cannot be
learned, and its label becomes noise.

---

## What a generator must write

The trainer reads three Parquet files, `train`, `validation` and `test`, with:

| column | content |
| --- | --- |
| `id` | a unique string. Use a prefix (`synth-00042`) so it never clashes with the ids of real documents |
| text column | the document (`text` unless the config's `dataset.text_column` says otherwise) |
| one column per question | its `label_column` in the config. Labels are strings: `"yes"`/`"no"`, the score level as `"3"`, the class name for `choice` |

Two ways to produce the splits:

- **The generator splits** (as both generators do): stratify on the question with the rarest classes, and
  point the config at the output folder. This is the simplest for synthetic-only training.
- **`build_dataset.py` splits**: write the files, then run `build_dataset.py --synthetic <folder>`, alone or
  with `--real`, to get the checks and the `manifest.json` it adds ([datasets.md](datasets.md#2-real--synthetic)).
  With real data too, synthetic documents go to train only and validation/test stay real.

Drop duplicate texts before splitting: the same text in train and test inflates the scores.

---

## How many documents

There is no exact rule; these are the orders of magnitude used here.

- **Start with ~1,000–2,000 documents.** The template uses 1,000 for three questions, the purchase-request
  experiment 1,500 + 250 LLM-written for four. Training takes seconds to minutes
  ([training cost](results.md#training-cost)), so generate more and compare, rather than guessing.
- **Aim for at least ~100 examples per class** of every question, more for classes that are hard to tell
  apart. Check the distribution the generator prints.
- **Balance with the facts' probabilities**, not by discarding documents. If a class is rare, make the facts
  that lead to it more likely (the procurement generator raises the probability of single-quote cases above
  €10,000 for exactly this reason).
- **Keep the hard cases frequent.** Distractors and borderline documents should be a sizeable share (tens of
  percent), not a handful: about one email in five of the template has a refund distractor.

---

## Making the text hard enough

A model trained on synthetic text learns whatever separates the classes in that text. If a keyword is
enough, it learns the keyword. To make it read the content:

- **Several phrasings per fact**, in different registers: "I want my money back", "please reverse the charge".
  The more phrasings, the less the model depends on exact words.
- **Distractors**: text that looks like the positive case but isn't. "I don't want a refund, just send me the
  right item" mentions a refund and must be labelled `no`. In the purchase-request experiment: a manager urging
  "go ahead" in a comment, which is not a formal approval; a discount offered over the phone, which is not a
  formal quote.
- **Variable structure**: shuffle the order of sentences or sections, use different headings or none. A
  label should never be predictable from where something is written.
- **Irrelevant details**: names, dates, amounts, pleasantries that don't affect any label.
- **Realistic length and format**: close to what the model will see in use.

Then check how it does on text you wrote by hand. In our run, the model trained on the template's data got a
hand-written "my parcel arrived broken" wrong (it answered `account`): the templates only ever say
"damaged". Each such miss points at a phrasing or a distractor the generator is missing.

---

## Finding shortcuts

A shortcut is a surface feature that predicts a label on its own in the synthetic data but not in reality.
The model will find it. Three checks:

**1. Cross-tabulate labels against surface features.** Counts of punctuation, names, headings, length:

```python
import pandas as pd

df = pd.read_parquet("data/splits/emails/train.parquet")
df["exclamations"] = df["text"].str.count("!")
print(pd.crosstab(df["frustration"], df["exclamations"]))
```

```
exclamations    0    1
frustration
1              89    0
2             153    0
3             130    0
4             148    0
5              35  144
```

The template has a shortcut left in on purpose: only the angriest tone uses `!`, so an `!` alone says
"frustration 5". Real customers use `!` at every level. The fix is in the text, not in the model: add `!` to
some sentences of the lower levels and take it out of some at level 5.

The same check on a keyword shows a distractor at work: the word "refund" appears in both classes of
`refund_requested`, so it cannot decide the label by itself.

```python
print(pd.crosstab(df["refund_requested"], df["text"].str.contains("refund", case=False)))
```

**2. Run the baseline.** `python scripts/baseline.py --config configs/emails.yaml` trains TF-IDF + logistic
regression. If a bag of words already scores ~100% on a question, that question can be answered by keywords
in your synthetic data. On the template's data the baseline scores 100% on `category` and `refund_requested`
and 85% on `frustration`: the text is still very regular.

**3. Ablate.** Remove one kind of sentence (a distractor, a heading) from the generator, retrain, and see how
the answers on real documents change. The procurement generator's comments in `generate_facts` describe two
shortcuts found this way (the number of supplier names, the heading structure) and how they were removed.

---

## Rendering with an LLM

Templates, however many, remain templates. A local LLM can write the same facts as free prose. The
procurement generator does this through [Ollama](https://ollama.com) (`OllamaWriter`, `LLM_SYSTEM_PROMPT` and
`build_llm_user_prompt` in `prepare_procurement.py`, standard library only); see
[experiment.md](experiment.md#optional-llm-rendered-documents) for how to run it.

The labels must still come from the rules, so the LLM only writes. Its prompt should say:

- **every fact listed must appear**, unchanged in content, free in form;
- **no verdict**: never state the answer (whether the request can be approved, whether a refund is due);
- **no new facts**: no names, amounts or dates beyond those given;
- **vary the structure** and the style from one document to the next.

Give the facts in a form the LLM can't copy as a label. The procurement prompt once passed the urgency as
"4/5", and the LLM wrote "urgenza critica (5/5)" into 84% of its documents: the label was in the text, and a
model trained on them can read it off instead of judging the urgency. The fix was to describe the situation
in words and forbid scores; the generator now also warns when a text contains one. But the words given were
the template's own sentences, and the LLM paraphrased them closely: its documents now echo the templates, a
milder shortcut of their own. What you put in the prompt ends up in the text, so vary it too. The whole
story, with numbers, is in the [results log](results.md#log).

Before training on LLM output, read a sample (`--print-samples` in the procurement generator) and search the
texts for anything that leaks a label: a verdict, a score, a copied line of the prompt. Mix LLM documents
with template ones rather than replacing them: the experiment uses about one LLM document for every six from
templates. LLM rendering is slow, one generation per document.

---

## Testing on real documents

Synthetic validation and test sets come from the same generator as the training set, so they only measure
how well the model learned the generator. On the template's data every head reaches 100% on validation,
while a hand-written email is already enough to find an error. The purchase-request experiment shows the same
at a larger scale: near-perfect on synthetic data, confidently wrong on one question of a real document.

So, even when you train on synthetic data only:

- **keep a small set of real, labelled documents** for testing, even a few dozen;
- use it to decide when the generator is good enough, and to find what it is missing;
- train a few seeds before trusting a difference: the confidence on individual documents, and occasionally the
  answer, changes from run to run ([results.md](results.md#run-to-run-variation)), while synthetic
  scores hardly move;
- when you have more, mix them in ([datasets.md](datasets.md#2-real--synthetic)): with `--eval-on real`,
  validation and test are real documents only, so calibration is fitted on real data too. A model
  calibrated on synthetic validation data is confident on real documents whether it is right or not.
