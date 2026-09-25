# Inference and serving

A trained model directory (`models/<run>/`) contains everything needed at inference time: weights, question
specs, tokenizer and the fitted temperatures. Run `scripts/evaluate.py` at least once before serving,
otherwise every temperature is 1.0 (uncalibrated).

The examples use a model trained on customer emails, with the questions `category`, `refund_requested` and
`frustration` (see [training.md](training.md#configuration)).

## Device, precision and speed

Everything runs on GPU or CPU. The device defaults to `cuda` when a GPU is available and to `cpu` otherwise
(`--device` / `device=`). The precision defaults to `bfloat16` on GPU and `float32` on CPU, where bf16 is
several times slower (`--dtype` / `dtype=`).

Inference is fast on either device. For a page-long document (~800 tokens) the bundled model takes about
10 ms and 1.4 GB of VRAM on a laptop GPU (RTX 5090 Laptop), and about half a second on a desktop CPU.

## Command line

```bash
python -m src.predict --model-dir models/emails "$(cat email.txt)"
python -m src.predict --model-dir models/emails --dtype float32 "$(cat email1.txt)" "$(cat email2.txt)"
```

One text prints an object; several texts print a list.

## Python

```python
from src.predict import Predictor

# device=None, dtype=None: cuda + bfloat16 if a GPU is available, else cpu + float32
predictor = Predictor.load("models/emails", device=None, dtype=None)
results = predictor.predict(list_of_texts, batch_size=32)
```

## Output schema

For each text, one entry per question:

```jsonc
{
  "category": {
    "distribution": { "shipping": 0.91, "billing": 0.07, "account": 0.02 }, // sorted, most likely first
    "answer": "shipping",                                                 // argmax
    "probability": 0.91                                                   // p(answer)
  },
  "frustration": {
    "distribution": { "4": 0.62, "5": 0.30, "3": 0.08, "2": 0.0, "1": 0.0 },
    "answer": "4",
    "probability": 0.62,
    "expected": 4.22                                                       // score questions only
  }
}
```

Probabilities are calibrated with the per-head temperature, fitted on the validation set: they are
trustworthy on documents like those, not beyond. A common pattern is to act automatically above a probability
threshold and send the rest to a human or to an LLM. Pick the threshold with the reliability diagrams and
per-class metrics in `results/<run>/`, computed on real documents: a model calibrated on synthetic data can be
wrong with p > 0.9 on a real one ([results.md](results.md#reference-run)).

## HTTP server (Ollama-compatible)

```bash
python -m src.serve --model-dir models/emails --port 8420 [--host 0.0.0.0] [--device cpu] [--dtype float32]
```

| endpoint | |
| --- | --- |
| `GET /health` | model dir, question names, device, dtype |
| `POST /api/chat` | Ollama chat contract, non-streaming |

`/api/chat` classifies the **last message with role `user`** and returns the prediction as a JSON string in
`message.content`:

```bash
curl -s localhost:8420/api/chat -H 'Content-Type: application/json' \
  -d "$(jq -n --rawfile doc email.txt '{model: "majev-emails", messages: [{role: "user", content: $doc}]}')"
```

```json
{
  "model": "majev-emails",
  "created_at": "2026-09-24T12:00:00+00:00",
  "message": { "role": "assistant", "content": "{\"category\": {...}, ...}" },
  "done": true,
  "prompt_eval_count": 212,
  "eval_count": 0
}
```

The `model` field is echoed back and otherwise ignored. System messages, temperature and other options are
ignored as well: the model is deterministic. Requests are handled one at a time (a lock around the
predictor, one worker).

Any client that can talk to Ollama can therefore use the classifier by pointing its `host` at this server,
for example the official `ollama` Python package or an agent framework.

The server has no authentication, so by default it listens only on `127.0.0.1`. Pass `--host 0.0.0.0` to
reach it from other machines only if it sits behind something that adds authentication.

A complete script built on the Python API is `examples/classify_purchase_request.py`, described in
[experiment.md](experiment.md#reproduce-it).
