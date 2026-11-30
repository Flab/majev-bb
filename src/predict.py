"""Jev-like inference: one encoder pass per text, one calibrated distribution per question."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from src.data import TRAINING_DEFAULTS
from src.metrics import softmax_probs
from src.model import load_model


class Predictor:
    def __init__(self, model, specs, temperatures, tokenizer, config, device="cpu", dtype="bfloat16"):
        if dtype not in ("float32", "bfloat16"):
            raise ValueError(f"dtype must be 'float32' or 'bfloat16', got '{dtype}'")
        self.model = model.to(device)
        self.model.eval()
        self.specs = specs
        self.temperatures = temperatures
        self.tokenizer = tokenizer
        self.max_length = config.get("max_length") or TRAINING_DEFAULTS["max_length"]
        self.device = device
        self.dtype = dtype

    @classmethod
    def load(cls, model_dir: str, device: str | None = None, dtype: str | None = None) -> "Predictor":
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # bf16 is faster on GPU, but on CPU it is much slower than fp32
        dtype = dtype or ("bfloat16" if device.startswith("cuda") else "float32")
        model, specs, temperatures, tokenizer, config = load_model(model_dir, device=device)
        return cls(model, specs, temperatures, tokenizer, config, device=device, dtype=dtype)

    @torch.no_grad()
    def predict(self, texts: list[str], batch_size: int = 32) -> list[dict]:
        results = []
        autocast_enabled = self.dtype == "bfloat16"
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            encoded = self.tokenizer(
                batch_texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.autocast(device_type=self.device, dtype=torch.bfloat16, enabled=autocast_enabled):
                logits = self.model(encoded["input_ids"], encoded["attention_mask"])
            logits_np = {name: t.float().cpu().numpy() for name, t in logits.items()}

            for i in range(len(batch_texts)):
                entry = {}
                for q in self.specs:
                    temperature = self.temperatures.get(q.name, 1.0)
                    probs = softmax_probs(logits_np[q.name][i : i + 1], temperature=temperature)[0]
                    order = np.argsort(-probs)
                    distribution = {q.classes[j]: float(probs[j]) for j in order}
                    top = int(order[0])
                    entry_q = {
                        "distribution": distribution,
                        "answer": q.classes[top],
                        "probability": float(probs[top]),
                    }
                    if q.type == "score":
                        levels = np.array(q.levels, dtype=float)
                        entry_q["expected"] = float((probs * levels).sum())
                    entry[q.name] = entry_q
                results.append(entry)
        return results


def main():
    parser = argparse.ArgumentParser(description="Predict question distributions for one or more texts.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default=None, help="default: bfloat16 on GPU, float32 on CPU")
    parser.add_argument("text", nargs="+")
    args = parser.parse_args()

    predictor = Predictor.load(args.model_dir, dtype=args.dtype)
    results = predictor.predict(args.text)
    output = results[0] if len(results) == 1 else results
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
