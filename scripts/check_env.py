"""Environment check.

Prints library versions and GPU info, runs a bf16 matmul on the GPU when there
is one, and downloads the mmBERT tokenizer and model to confirm
connectivity/caching. Without a GPU everything runs on the CPU.
"""
import platform
import sys
import time

import torch


def check_versions():
    import huggingface_hub
    import matplotlib
    import pandas
    import pyarrow
    import scipy
    import sklearn
    import transformers
    import yaml

    print("=== Versions ===")
    print(f"python        {platform.python_version()}")
    print(f"torch         {torch.__version__}")
    print(f"transformers  {transformers.__version__}")
    print(f"huggingface_hub {huggingface_hub.__version__}")
    print(f"pandas        {pandas.__version__}")
    print(f"pyarrow       {pyarrow.__version__}")
    print(f"scikit-learn  {sklearn.__version__}")
    print(f"matplotlib    {matplotlib.__version__}")
    print(f"pyyaml        {yaml.__version__}")
    print(f"scipy         {scipy.__version__}")


def check_gpu() -> bool:
    print("\n=== GPU ===")
    if not torch.cuda.is_available():
        print("no CUDA GPU found: training and inference will run on the CPU (training is much slower)")
        return False
    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"device        {name}")
    print(f"capability    {capability[0]}.{capability[1]}")
    print(f"total memory  {total_mem:.1f} GiB")
    print(f"cuda version  {torch.version.cuda}")
    return True


def check_bf16_matmul():
    print("\n=== bf16 matmul on GPU ===")
    device = torch.device("cuda")
    a = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    start = time.time()
    c = a @ b
    torch.cuda.synchronize()
    elapsed = time.time() - start
    print(f"matmul shape  {tuple(c.shape)}, dtype {c.dtype}")
    print(f"elapsed       {elapsed * 1000:.2f} ms")
    assert c.dtype == torch.bfloat16
    assert not torch.isnan(c).any()
    print("bf16 matmul OK")


def check_mmbert_download():
    print("\n=== mmBERT download ===")
    from transformers import AutoModel, AutoTokenizer

    model_name = "jhu-clsp/mmBERT-base"
    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    elapsed = time.time() - start
    print(f"model         {model_name}")
    print(f"download/load time {elapsed:.1f}s")
    print(f"tokenizer vocab size {tokenizer.vocab_size}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model parameters {n_params / 1e6:.1f}M")

    tokens = tokenizer("prova di tokenizzazione", return_tensors="pt")
    with torch.no_grad():
        out = model(**tokens)
    print(f"output hidden size {out.last_hidden_state.shape[-1]}")
    print("mmBERT download/forward OK")


def main():
    check_versions()
    if check_gpu():
        check_bf16_matmul()
    check_mmbert_download()
    print("\nAll checks passed.")


if __name__ == "__main__":
    sys.exit(main())
