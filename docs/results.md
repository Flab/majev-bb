# Results of the purchase-request experiment

The measured results of the experiment described in [experiment.md](experiment.md), and a log of what
changed along the way. Raw reports, per-class metrics and reliability diagrams are in
[`results/procurement/`](../results/procurement/).

All runs were made on an NVIDIA RTX 5090 Laptop GPU. The reference data is 1,500 template documents plus
250 LLM-written ones (`prepare_procurement.py --template-count 1500 --llm-count 250`), regenerated on
2026-09-25 after the fix described in the [log](#log).

- [Reference run](#reference-run)
- [Run-to-run variation](#run-to-run-variation)
- [Training cost](#training-cost)
- [Log](#log)

---

## Reference run

`python scripts/train.py --config configs/procurement.yaml` with the default seed, saved in
`results/procurement/`. On the **synthetic** validation set (262 documents, 30 of them LLM-written), after
temperature scaling:

| head | accuracy | macro-F1 | ECE before → after |
| --- | ---: | ---: | ---: |
| finance_requirement_satisfied | 0.992 | 0.991 | 0.0067 → 0.0050 |
| supplier_comparison_satisfied | 0.985 | 0.977 | 0.0147 → 0.0113 |
| recommended_decision | 0.996 | 0.997 | 0.0036 → 0.0001 |
| urgency | 1.000 | 1.000 | 0.0002 → 0.0000 |

These only show that the model learned the synthetic distribution. On the **real** sample document, the
reference run answers 2 of the 3 rule-derived questions correctly:

```
question                         answer     prob  expected  distribution
----------------------------------------------------------------------------------------------------
finance_requirement_satisfied    no        1.000  no        no=1.000, yes=0.000  ok
supplier_comparison_satisfied    yes       0.853  no        yes=0.853, no=0.147  WRONG
recommended_decision             hold      0.999  hold      hold=0.999, reject=0.001, approve=0.000  ok
urgency                          4         1.000  -         4=1.000, 5=0.000, 2=0.000, 3=0.000, 1=0.000
                                 expected value: 4.00
```

The supplier-comparison answer is confidently wrong. The document names a second supplier that offered a
discount over the phone, which doesn't count as a formal quote; the model still reads it as a valid
comparison. The generator does include phone discounts as distractors, but evidently not in a form that
covers how this document puts it.

The probability of 0.85 is also a lesson about calibration: the temperatures were fitted on synthetic
validation documents, where the model is right about 98% of the time, so they make it confident. On real
documents that confidence means little until the model is calibrated on real ones
([Adding real purchase requests](experiment.md#adding-real-purchase-requests)).

---

## Run-to-run variation

Is that error a fluke of one training run? Five more seeds (`train.py --seed 1` … `5`) for each kind of
training data give almost the same scores on the synthetic validation set (supplier comparison between 0.97
and 0.99 in every run). On the real document:

| training data | seed | `supplier_comparison_satisfied` (expected `no`) | `urgency` |
| --- | ---: | --- | --- |
| templates only | 1 | yes, p = 0.97 | 4 (p = 0.93) |
| | 2 | yes, p = 0.99 | 4 (p = 1.00) |
| | 3 | **no**, p = 0.72 | 3 (p = 0.85) |
| | 4 | yes, p = 0.70 | 4 (p = 1.00) |
| | 5 | yes, p = 0.97 | 4 (p = 1.00) |
| templates + 250 LLM | 1 | yes, p = 0.99 | 4 (p = 1.00) |
| | 2 | yes, p = 0.99 | 3 (p = 1.00) |
| | 3 | yes, p = 0.76 | 4 (p = 1.00) |
| | 4 | **no**, p = 0.69 | 4 (p = 1.00) |
| | 5 | yes, p = 0.75 | 4 (p = 1.00) |

`finance_requirement_satisfied` (`no`) and `recommended_decision` (`hold`) were right in all ten runs.

**The supplier-comparison error is a data problem, not bad luck.** It shows up in eight runs out of ten (and
in the reference run), with p between 0.70 and 0.99, with or without the LLM-written documents, while the
same question is answered correctly on 97–99% of the synthetic documents. The two correct answers are the
least confident ones (p = 0.72 and 0.69). The model learns what the generator teaches, and the generator
doesn't teach the difference between a formal quote and an informal offer the way this document expresses
it. The fix belongs in the data: new phrasings and distractors in the generator, or real labelled documents.

The run-to-run variation is secondary but real: GPU training is not bit-for-bit reproducible, so the
confidence changes between runs, and occasionally the answer (even the same seed twice gave `yes`,
p = 0.74, and `no`, p = 0.90). When you change something, train a few seeds of each variant and compare the
pattern, not a single number. And one real document is a very small test set: a few dozen would tell much
more.

---

## Training cost

The model is small enough to train in minutes on a laptop GPU. Measured on an NVIDIA RTX 5090 Laptop GPU
(24 GB) with the reference data (1,225 training documents, about 480 tokens each on average), bf16 autocast.
The measurements were taken before the data was regenerated; the new documents have the same average length
(473 tokens against 478), so they still apply.

| batch_size | max_length | peak VRAM (allocated / reserved) | one epoch | 5 epochs |
| ---: | ---: | --- | ---: | ---: |
| 1 | 1024 | 5.9 / 6.1 GB | 73 s | ~6 min |
| 2 | 1024 | 5.9 / 6.8 GB | 39 s | ~3 min |
| 4 | 1024 | 6.3 / 7.0 GB | 26 s | ~2.2 min |
| **8** | **1024** | **7.9 / 8.5 GB** | **20 s** | **~1.7 min** |
| 16 | 1024 | 10.9 / 13.0 GB | 18 s | ~1.5 min |
| 8 | 256 | 6.1 / 6.9 GB | 12 s | ~1 min |

The bold row is the reference config; its actual run took 123 s including validation after each epoch. The
epoch times cover the training steps only.

- **An 8 GB GPU is enough** with `batch_size` 1–4; the reference `batch_size: 8` needs about 8.5 GB, so a
  10 GB card or more.
- **Throughput stops growing after `batch_size` 8**: about 8k tokens/s with 1, 30k with 8, 32k with 16.
- **`max_length` matters little here**, because batches are padded only to their longest document and the
  synthetic documents are short. Don't go below 1024 anyway: the real sample is 788 tokens.
- **On CPU** (Intel Core Ultra 9 275HX, 24 threads, fp32) a step with `batch_size` 8 takes 9.4 s instead of
  0.13 s: about 24 minutes per epoch and **about 2 hours** for the full run, with a peak of 13 GB of RAM.
- **Inference** needs 1.4 GB of VRAM for one document and 2.1 GB for a batch of 32 (bf16).

Other GPUs and CPUs were not measured: memory should be about the same, times will differ. A different
`batch_size` also changes the training dynamics, so check the validation metrics before comparing runs.

---

## Log

Newest first. Each entry says what changed, why, and what it did to the results.

### 2026-09-25 — Urgency leak in the LLM documents: fixed, data regenerated

**What.** The LLM prompt gave the urgency as a score ("Urgency level (1=none, 5=critical): 5/5") and the LLM
copied it into the text: 210 of the 250 LLM documents contained their own `urgency` label, as "N/5"
("urgenza critica (5/5)"). No template document and no real document contains a score: the label was in the
text, a shortcut that exists only in the synthetic data.

**How it was found.** By reading generated samples (`--print-samples 1`) during a review, then counting the
pattern in the whole dataset.

**Fix.** The prompt now describes the urgency situation in words, using the first template sentence of the
level, and forbids scores; `prepare_procurement.py` warns when a generated text still contains one. The 250
LLM documents were regenerated (none contains a score), and the reference run and the five LLM seeds of the
[run-to-run table](#run-to-run-variation) were redone. The template-only runs didn't need it: template
documents never had the leak.

**Before and after:**

| | before the fix | after the fix |
| --- | --- | --- |
| LLM documents containing their urgency score | 210 / 250 | 0 / 250 |
| reference run, synthetic validation, `urgency` accuracy | 0.992 | 1.000 |
| five LLM seeds, synthetic validation, `urgency` accuracy | 0.94–1.00 | 1.000 in all |
| reference run, real document, supplier comparison | `yes` (wrong), p = 0.97 | `yes` (wrong), p = 0.85 |
| five LLM seeds, real document, supplier comparison wrong | 5 of 5, p 0.89–0.99 | 4 of 5, p 0.75–0.99 |
| reference run, real document, urgency | 5, p = 0.54 (expected value 4.45) | 4, p = 1.00 |
| five LLM seeds, real document, urgency | 4 or 5, p 0.47–1.00 | 3 or 4, p = 1.00 in all |

**Reading.** The supplier-comparison conclusion doesn't change: the error is still systematic. Urgency is
the surprise: removing a shortcut should make it harder, but it became easier on synthetic data (100%
everywhere) and fully confident on the real document. The likely cause is the fix itself. To describe the
situation, the prompt passes a template sentence, and the LLM paraphrases it closely: the LLM documents now
share on average 6.1 three-word sequences with the template urgency sentences, against 0.3 before, and 24 of
them contain the template sentence almost word for word. The LLM texts now describe urgency in template
words: less variety, and a milder shortcut of its own.

**Open.** Describe the urgency to the LLM without template wording (for example concrete facts of the
situation, chosen at random from a separate list), regenerate, and compare with the numbers above.

### Before the release — distractors in the generator

A first version of the generator had a single sentence per fact and no informal remarks. Trained on it, the
model answered two questions of the real document wrong with about 100% confidence: it had learned the
surface phrasing. Paraphrases, shuffled sections and distractors (informal approvals, phone offers) fixed one
of the two. The details are in the docstring and in the comments of `generate_facts` in
`scripts/prepare_procurement.py`.
