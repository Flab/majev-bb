"""Export a trained majev-bb model directory to a static-shape ONNX file
compatible with pure-Rust `tract-onnx` inference.

Usage:
    python examples/rust-inference/export_onnx.py --model-dir models/procurement --max-length 256
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, ".")
from src.model import load_model


class OrderedHeadsWrapper(nn.Module):
    """Wraps MultiHeadClassifier to return a tuple of head logits in config order."""

    def __init__(self, model, head_names: list[str]):
        super().__init__()
        self.model = model
        self.head_names = head_names

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.model(input_ids, attention_mask)
        return tuple(out[name] for name in self.head_names)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, help="trained model directory containing model.pt and config.json")
    parser.add_argument("--max-length", type=int, default=None, help="override static sequence length for ONNX export")
    parser.add_argument("--opset", type=int, default=14)
    args = parser.parse_args()

    model, specs, _, _, config = load_model(args.model_dir, device="cpu")
    seq_len = args.max_length or config.get("max_length") or 256
    head_names = [q.name for q in specs]

    wrapper = OrderedHeadsWrapper(model, head_names)
    wrapper.eval()

    dummy_ids = torch.ones((1, seq_len), dtype=torch.long)
    dummy_mask = torch.ones((1, seq_len), dtype=torch.long)
    onnx_path = os.path.join(args.model_dir, "model.onnx")

    # Static shape (1, seq_len) + constant folding ensures compatibility with tract-onnx.
    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        onnx_path,
        input_names=["input_ids", "attention_mask"],
        output_names=head_names,
        opset_version=args.opset,
        do_constant_folding=True,
    )
    print(f"Exported static ONNX ({seq_len} tokens, {len(head_names)} heads) to {onnx_path}")


if __name__ == "__main__":
    main()
