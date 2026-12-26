# Pure-Rust CPU Inference Example (`tract-onnx`)

Optional standalone example demonstrating zero-Python CPU inference for a trained `majev-bb` model using [`tract-onnx`](https://github.com/sonos/tract) and HuggingFace [`tokenizers`](https://github.com/huggingface/tokenizers).

## 1. Export a trained checkpoint to static-shape ONNX

From the repository root (requires `onnx` in your Python environment):

```bash
python examples/rust-inference/export_onnx.py --model-dir models/<run_name> --max-length 256
```

This writes `models/<run_name>/model.onnx` alongside the existing `config.json`, `temperatures.json`, and `tokenizer/tokenizer.json`.

> **Note:** Static input shape `(1, max_length)` with `do_constant_folding=True` is used so `tract-onnx` can fold positional/range ops cleanly without dynamic-dimension failures.

## 2. Build and run in Rust

```bash
cd examples/rust-inference
cargo run --release -- ../../models/<run_name> "Request for 10 laptops for the engineering team" --tau 0.85
```

Output is JSON containing calibrated per-head probabilities (using `temperatures.json`), the top predicted class, an `abstain` boolean flag (`confidence < tau`), and inference latency in milliseconds.
