"""Fit per-head temperatures and produce the full evaluation report.

Temperatures are always fit on the cached validation logits saved by
scripts/train.py. Metrics are computed on validation by default; only
with --final are they computed on the test split (the only script
allowed to read it, and only when explicitly invoked that way).
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, ".")
from src.calibration import fit_temperature
from src.data import MultiHeadDataset, make_collate_fn, validate_labels
from src.metrics import full_report, reliability_diagram, selective_abstention, softmax_probs
from src.model import load_model


def git_commit_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def library_versions() -> dict:
    import huggingface_hub
    import matplotlib
    import pandas as pd_
    import pyarrow
    import scipy
    import sklearn
    import transformers

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "pandas": pd_.__version__,
        "pyarrow": pyarrow.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "scipy": scipy.__version__,
    }


@torch.no_grad()
def run_inference(model, df, text_column, specs, tokenizer, max_length, device, batch_size=64, dtype="float32"):
    model.eval()
    ds = MultiHeadDataset(df, text_column, specs)
    collate = make_collate_fn(tokenizer, specs, max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    autocast_enabled = dtype == "bfloat16"
    all_logits = {q.name: [] for q in specs}
    all_labels = {q.name: [] for q in specs}
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
            logits = model(batch["input_ids"], batch["attention_mask"])
        for q in specs:
            all_logits[q.name].append(logits[q.name].float().cpu().numpy())
            all_labels[q.name].append(batch[f"{q.name}_label"].cpu().numpy())

    logits_out = {name: np.concatenate(v, axis=0) for name, v in all_logits.items()}
    labels_out = {name: np.concatenate(v, axis=0) for name, v in all_labels.items()}
    return logits_out, labels_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--final", action="store_true", help="evaluate on the test split instead of validation")
    parser.add_argument(
        "--dtype",
        choices=["float32", "bfloat16"],
        default="float32",
        help="inference precision; float32 (default) reuses the cached fp32 validation logits from "
        "training when not --final, bfloat16 always re-runs inference to measure its calibration impact",
    )
    parser.add_argument(
        "--abstention",
        action="store_true",
        help="include calibrated selective-abstention coverage/accuracy curves in metrics.json",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, specs, _, tokenizer, config = load_model(args.model_dir, device=device)

    dataset_cfg = config["dataset"]
    if dataset_cfg is None:
        raise ValueError(f"{args.model_dir}/config.json has no 'dataset' section; retrain with the updated train.py")
    text_column = dataset_cfg["text_column"]

    run_name = os.path.basename(args.model_dir.rstrip("/"))
    results_dir = f"results/{run_name}"
    plots_dir = f"{results_dir}/plots"
    os.makedirs(plots_dir, exist_ok=True)

    # Temperatures are always fit on the cached validation logits from training.
    val_npz = np.load(f"{args.model_dir}/val_logits.npz")
    temperatures = {}
    for q in specs:
        logits = val_npz[f"{q.name}_logits"]
        labels = val_npz[f"{q.name}_labels"]
        mask = labels != -1
        if not mask.any():
            print(f"[warn] {q.name}: no labelled validation examples, temperature left at 1.0")
            temperatures[q.name] = 1.0
            continue
        temperatures[q.name] = fit_temperature(logits[mask], labels[mask])

    with open(os.path.join(args.model_dir, "temperatures.json"), "w") as f:
        json.dump(temperatures, f, indent=2)

    use_cached_val_logits = not args.final and args.dtype == "float32"
    if args.final:
        eval_split_name = "test"
        eval_df = pd.read_parquet(dataset_cfg["test"])
        validate_labels(eval_df, "test", specs)
        eval_logits, eval_labels = run_inference(
            model, eval_df, text_column, specs, tokenizer, config["max_length"], device, dtype=args.dtype
        )
    elif use_cached_val_logits:
        eval_split_name = "validation"
        eval_df = pd.read_parquet(dataset_cfg["validation"])
        eval_logits = {q.name: val_npz[f"{q.name}_logits"] for q in specs}
        eval_labels = {q.name: val_npz[f"{q.name}_labels"] for q in specs}
    else:
        # non-default dtype on validation: cached logits were computed at fp32
        # during training, so re-run inference at the requested precision to
        # actually measure its effect rather than reusing fp32 numbers.
        eval_split_name = "validation"
        eval_df = pd.read_parquet(dataset_cfg["validation"])
        eval_logits, eval_labels = run_inference(
            model, eval_df, text_column, specs, tokenizer, config["max_length"], device, dtype=args.dtype
        )

    head_results = {}
    for q in specs:
        labels = eval_labels[q.name]
        mask = labels != -1
        logits_q = eval_logits[q.name][mask]
        labels_q = labels[mask]
        if not mask.any():
            print(f"{q.name:12s} no labelled {eval_split_name} examples: not evaluated")
            head_results[q.name] = {"n_examples": 0, "temperature": temperatures[q.name]}
            continue

        before = full_report(logits_q, labels_q, q.classes, temperature=1.0)
        after = full_report(logits_q, labels_q, q.classes, temperature=temperatures[q.name])

        if args.dtype == "float32":
            reliability_diagram(
                {"ece": before["ece"], "bins": before["ece_bins"]},
                f"{plots_dir}/{q.name}_{eval_split_name}_reliability_before.png",
                title=f"{q.name}\n{eval_split_name}, before calibration",
            )
            reliability_diagram(
                {"ece": after["ece"], "bins": after["ece_bins"]},
                f"{plots_dir}/{q.name}_{eval_split_name}_reliability_after.png",
                title=f"{q.name}\n{eval_split_name}, after calibration, T={temperatures[q.name]:.3f}",
            )

        head_entry = {
            "n_examples": int(mask.sum()),
            "temperature": temperatures[q.name],
            "before_calibration": before,
            "after_calibration": after,
        }
        if args.abstention:
            cal_probs = softmax_probs(logits_q, temperature=temperatures[q.name])
            head_entry["selective_abstention"] = selective_abstention(cal_probs, labels_q)
        head_results[q.name] = head_entry
        print(
            f"{q.name:12s} T={temperatures[q.name]:.3f}  acc={after['accuracy']:.4f}  "
            f"nll {before['nll']:.4f} -> {after['nll']:.4f}  ece {before['ece']:.4f} -> {after['ece']:.4f}"
        )

    train_report_path = f"results/{run_name}/train_report.json"
    train_report = {}
    if os.path.exists(train_report_path):
        with open(train_report_path) as f:
            train_report = json.load(f)

    metrics = {
        "run_name": run_name,
        "model_dir": args.model_dir,
        "eval_split": eval_split_name,
        "dtype": args.dtype,
        "n_eval_examples": len(eval_df),
        "temperatures": temperatures,
        "heads": head_results,
        "training": {
            "seed": train_report.get("seed"),
            "git_commit": train_report.get("git_commit"),
            "training_time_seconds": train_report.get("training_time_seconds"),
            "best_epoch": train_report.get("best_epoch"),
            "config_path": train_report.get("config_path"),
        },
        "eval_git_commit": git_commit_hash(),
        "library_versions": library_versions(),
    }

    dtype_suffix = "" if args.dtype == "float32" else f"_{args.dtype}"
    out_path = f"{results_dir}/metrics{'_final' if args.final else ''}{dtype_suffix}.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {out_path}, plots to {plots_dir}/")


if __name__ == "__main__":
    main()
