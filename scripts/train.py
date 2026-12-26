"""Train the MultiHeadClassifier with a plain PyTorch loop.

Loss: sum over questions of weighted mean cross-entropy on labelled
examples. Early stopping on total validation loss, patience 1 epoch.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, ".")
from src.data import MultiHeadDataset, build_question_specs, load_yaml_config, make_collate_fn, set_seed, validate_labels
from src.losses import compute_loss
from src.metrics import accuracy, nll_from_probs, softmax_probs
from src.model import MultiHeadClassifier, save_model


def git_commit_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


@torch.no_grad()
def run_validation(model, val_loader, specs, device):
    """Returns (total_val_loss, per_head_nll, per_head_acc, per_head_logits, per_head_labels)."""
    model.eval()
    all_logits = {q.name: [] for q in specs}
    all_labels = {q.name: [] for q in specs}
    for batch in tqdm(val_loader, desc="  validation", leave=False, dynamic_ncols=True):
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(batch["input_ids"], batch["attention_mask"])
        for q in specs:
            all_logits[q.name].append(logits[q.name].float().cpu().numpy())
            all_labels[q.name].append(batch[f"{q.name}_label"].cpu().numpy())

    per_head_logits = {name: np.concatenate(v, axis=0) for name, v in all_logits.items()}
    per_head_labels = {name: np.concatenate(v, axis=0) for name, v in all_labels.items()}

    total_val_loss = 0.0
    per_head_nll = {}
    per_head_acc = {}
    for q in specs:
        labels = per_head_labels[q.name]
        mask = labels != -1
        if not mask.any():
            # no labelled validation example for this head: it can't be scored (an empty mean is NaN,
            # and a NaN total would block early stopping and leave no best epoch)
            per_head_nll[q.name] = None
            per_head_acc[q.name] = None
            continue
        logits_q = per_head_logits[q.name][mask]
        labels_q = labels[mask]
        probs_q = softmax_probs(logits_q, temperature=1.0)
        nll = nll_from_probs(probs_q, labels_q)
        acc = accuracy(labels_q, probs_q.argmax(axis=1))
        per_head_nll[q.name] = nll
        per_head_acc[q.name] = acc
        total_val_loss += q.weight * nll

    return total_val_loss, per_head_nll, per_head_acc, per_head_logits, per_head_labels


def main():
    # line-buffered stdout: epoch summaries show up at once even when output goes to a file or a pipe
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out-dir", default=None, help="defaults to models/<config basename>")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    train_cfg = config["training"]
    seed = args.seed if args.seed is not None else train_cfg["seed"]
    set_seed(seed)

    run_name = args.config.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    out_dir = args.out_dir or f"models/{run_name}"
    # same rule as evaluate.py, so train_report.json and metrics.json end up side by side
    results_dir = f"results/{os.path.basename(out_dir.rstrip('/'))}"
    os.makedirs(results_dir, exist_ok=True)

    text_column = config["dataset"]["text_column"]
    train_df = pd.read_parquet(config["dataset"]["train"])
    val_df = pd.read_parquet(config["dataset"]["validation"])

    specs = build_question_specs(config["questions"], train_df)
    validate_labels(train_df, "train", specs)
    validate_labels(val_df, "validation", specs)
    for q in specs:
        if val_df[q.label_column].isna().all():
            print(f"[warn] question '{q.name}' has no labelled validation examples: it is trained but not validated")

    print(f"Questions: {[(q.name, q.type, len(q.classes)) for q in specs]}")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(train_cfg["model"])
    max_length = train_cfg["max_length"]
    pooling = train_cfg["pooling"]
    loss_type = train_cfg["loss"]
    focal_gamma = float(train_cfg["focal_gamma"])

    train_ds = MultiHeadDataset(train_df, text_column, specs)
    val_ds = MultiHeadDataset(val_df, text_column, specs)
    collate = make_collate_fn(tokenizer, specs, max_length)

    batch_size = train_cfg["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    model = MultiHeadClassifier(train_cfg["model"], specs, pooling=pooling).to(device)

    optimizer = AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    epochs = train_cfg["epochs"]
    total_steps = len(train_loader) * epochs
    warmup_steps = int(train_cfg["warmup_ratio"] * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_val_loss = float("inf")
    best_epoch = -1
    best_state = None
    best_val_logits = None
    best_val_labels = None
    epochs_since_improvement = 0
    patience = 1

    history = []
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        n_batches = 0
        n_skipped = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", unit="batch", dynamic_ncols=True)
        for batch in progress:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(batch["input_ids"], batch["attention_mask"])
                loss, per_head = compute_loss(logits, batch, specs, loss_type=loss_type, focal_gamma=focal_gamma)
            if not loss.requires_grad:
                # no question has a label in this batch (possible with partially labelled data): nothing to learn
                n_skipped += 1
                continue
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss_sum += loss.item()
            n_batches += 1
            progress.set_postfix(loss=f"{loss.item():.4f}", avg=f"{train_loss_sum / n_batches:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
        progress.close()

        if n_skipped:
            print(f"  skipped {n_skipped} batches with no labels for any question")
        if n_batches == 0:
            raise RuntimeError("no training batch has a label for any question: check the label columns of the train split")
        train_loss = train_loss_sum / n_batches
        val_loss, val_nll, val_acc, val_logits, val_labels = run_validation(model, val_loader, specs, device)
        if not np.isfinite(val_loss) or not np.isfinite(train_loss):
            raise RuntimeError(
                f"loss is not finite at epoch {epoch + 1} (train={train_loss}, val={val_loss}): training diverged; "
                "try a lower training.lr"
            )

        elapsed = time.time() - start_time
        print(f"\nEpoch {epoch + 1}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  ({elapsed:.0f}s elapsed)")
        for q in specs:
            if val_nll[q.name] is None:
                print(f"  {q.name:12s} no labelled validation examples")
            else:
                print(f"  {q.name:12s} val_nll={val_nll[q.name]:.4f}  val_acc={val_acc[q.name]:.4f}")

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_nll": val_nll,
                "val_acc": val_acc,
            }
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_logits = val_logits
            best_val_labels = val_labels
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1
            if epochs_since_improvement >= patience:
                print(f"\nEarly stopping after epoch {epoch + 1} (no improvement for {epochs_since_improvement} epochs)")
                break

    training_time = time.time() - start_time
    print(f"\nTraining finished in {training_time:.1f}s. Best epoch: {best_epoch} (val_loss={best_val_loss:.4f})")

    model.load_state_dict(best_state)
    save_model(model, out_dir, tokenizer=tokenizer, max_length=max_length, dataset_config=config["dataset"])

    np.savez(
        f"{out_dir}/val_logits.npz",
        ids=np.array((val_df["id"] if "id" in val_df.columns else val_df.index).astype(str).tolist()),
        **{f"{name}_logits": arr for name, arr in best_val_logits.items()},
        **{f"{name}_labels": arr for name, arr in best_val_labels.items()},
    )

    report = {
        "config_path": args.config,
        "seed": seed,
        "git_commit": git_commit_hash(),
        "training_time_seconds": training_time,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "history": history,
        "questions": {q.name: {"type": q.type, "n_classes": len(q.classes)} for q in specs},
    }
    with open(f"{results_dir}/train_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"Saved model to {out_dir}, validation logits to {out_dir}/val_logits.npz, report to {results_dir}/train_report.json")


if __name__ == "__main__":
    main()
