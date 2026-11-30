"""Build train/validation/test splits from real data, synthetic data, or both.

Three ways to use it:

    # real data only
    python scripts/build_dataset.py --config configs/procurement.yaml \
        --real data/real/procurement.csv --out-dir data/splits/procurement_real

    # real + synthetic (synthetic goes to train only; validation/test are real)
    python scripts/build_dataset.py --config configs/procurement.yaml \
        --real data/real/procurement.csv --synthetic data/splits/procurement \
        --out-dir data/splits/procurement_mixed

    # real + synthetic, everything pooled and re-split
    ... --eval-on all

Real files may be .csv, .tsv, .jsonl, .json or .parquet. They must contain
the config's text column and, for every question, its label column. A
missing label cell (or a whole missing column) is allowed: that example
simply doesn't train/evaluate that head (masked loss, see src/losses.py).

Label normalisation, per question type:
    yesno  true/false, 1/0, yes/no, si/sì, y/n (any case) -> "yes"/"no"
    score  must match one of the question's `levels` (3, "3" and 3.0 all ok)
    choice any value, stripped and stored as a string

Output: <out-dir>/{train,validation,test}.parquet with columns id, <text>,
<label columns...>, source ("real" | "synthetic"), plus manifest.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, ".")
from src.data import load_yaml_config

SPLITS = ["train", "validation", "test"]
YES = {"yes", "y", "true", "1", "si", "sì", "s"}
NO = {"no", "n", "false", "0"}


def read_table(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".tsv":
        return pd.read_csv(path, sep="\t")
    if ext == ".jsonl":
        return pd.read_json(path, lines=True)
    if ext == ".json":
        return pd.read_json(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type '{ext}' for {path} (use csv, tsv, jsonl, json or parquet)")


def _normalize_yesno(value):
    if pd.isna(value):
        return None
    key = str(value).strip().lower()
    if key in YES:
        return "yes"
    if key in NO:
        return "no"
    raise ValueError(f"not a yes/no value: {value!r}")


def _normalize_score(value, levels: list):
    if pd.isna(value):
        return None
    by_str = {str(level): str(level) for level in levels}
    key = str(value).strip()
    if key in by_str:
        return by_str[key]
    try:
        as_float = float(key)
    except ValueError:
        raise ValueError(f"not one of the levels {levels}: {value!r}") from None
    for level in levels:
        try:
            if float(level) == as_float:
                return str(level)
        except (TypeError, ValueError):
            continue
    raise ValueError(f"not one of the levels {levels}: {value!r}")


def _normalize_choice(value):
    if pd.isna(value):
        return None
    return str(value).strip()


def normalize_labels(df: pd.DataFrame, questions: list[dict], source_name: str) -> pd.DataFrame:
    """Coerce every label column to the string form train.py expects; None for missing."""
    df = df.copy()
    for q in questions:
        col = q["label_column"]
        if col not in df.columns:
            print(f"[warn] {source_name}: no column '{col}' — question '{q['name']}' is unlabelled there")
            df[col] = None
            continue
        if q["type"] == "yesno":
            fn = _normalize_yesno
        elif q["type"] == "score":
            fn = lambda v, levels=q["levels"]: _normalize_score(v, levels)  # noqa: E731
        else:
            fn = _normalize_choice
        out, bad = [], []
        for i, v in zip(df.index, df[col]):
            try:
                out.append(fn(v))
            except ValueError as e:
                bad.append(f"row {i}: {e}")
                out.append(None)
        if bad:
            shown = "\n  ".join(bad[:10])
            more = f"\n  ... and {len(bad) - 10} more" if len(bad) > 10 else ""
            raise ValueError(f"{source_name}: invalid labels in column '{col}' ({q['type']}):\n  {shown}{more}")
        df[col] = pd.Series(out, index=df.index, dtype=object)
    return df


def load_real(paths: list[str], text_column: str, questions: list[dict], id_prefix: str) -> pd.DataFrame:
    frames = []
    for path in paths:
        df = read_table(path)
        if text_column not in df.columns:
            raise ValueError(f"{path}: missing text column '{text_column}' (columns: {list(df.columns)})")
        frames.append(normalize_labels(df, questions, path))
    df = pd.concat(frames, ignore_index=True)

    df[text_column] = df[text_column].astype("string").str.strip()
    empty = df[text_column].isna() | (df[text_column] == "")
    if empty.any():
        print(f"[real] dropping {int(empty.sum())} rows with empty text")
        df = df[~empty]

    dup = df.duplicated(subset=[text_column])
    if dup.any():
        print(f"[real] dropping {int(dup.sum())} rows with duplicate text (would leak across splits)")
        df = df[~dup]

    if "id" not in df.columns:
        df["id"] = [f"{id_prefix}-{i:05d}" for i in range(len(df))]
    else:
        ids = df["id"]
        missing_id = ids.isna()
        if pd.api.types.is_float_dtype(ids) and (ids.dropna() % 1 == 0).all():
            ids = ids.astype("Int64")  # a numeric id column with gaps is read as float: keep 7, not "7.0"
        ids = ids.astype(object).where(~missing_id, None).map(lambda v: None if v is None else str(v))
        taken = set(ids.dropna())
        fresh = (f"{id_prefix}-{i:05d}" for i in range(len(df) + len(taken)))
        new_ids = [i for i in fresh if i not in taken][: int(missing_id.sum())]
        ids[missing_id] = new_ids
        df["id"] = ids.astype(str)
    if df["id"].duplicated().any():
        raise ValueError(f"real data has duplicate ids: {df['id'][df['id'].duplicated()].unique()[:10].tolist()}")

    df["source"] = "real"
    return df.reset_index(drop=True)


def load_synthetic(split_dir: str, text_column: str, questions: list[dict]) -> pd.DataFrame:
    frames = []
    for split in SPLITS:
        path = os.path.join(split_dir, f"{split}.parquet")
        if os.path.exists(path):
            frames.append(pd.read_parquet(path))
    if not frames:
        raise ValueError(f"no {{train,validation,test}}.parquet found in {split_dir}")
    df = pd.concat(frames, ignore_index=True)
    if text_column not in df.columns:
        raise ValueError(f"{split_dir}: missing text column '{text_column}'")
    df = normalize_labels(df, questions, split_dir)
    df["id"] = df["id"].astype(str)
    df["source"] = "synthetic"
    return df


def split_frame(df: pd.DataFrame, val_size: float, test_size: float, stratify: str | None, seed: int):
    """Two-stage split into train/validation/test; stratified when every class can be."""

    def strat(frame: pd.DataFrame):
        if stratify is None:
            return None
        col = frame[stratify]
        if col.isna().any() or col.value_counts().min() < 2:
            print(f"[warn] cannot stratify on '{stratify}' (missing values or a class with <2 rows); splitting randomly")
            return None
        return col

    eval_size = val_size + test_size
    train_df, eval_df = train_test_split(df, test_size=eval_size, random_state=seed, stratify=strat(df))
    val_df, test_df = train_test_split(
        eval_df, test_size=test_size / eval_size, random_state=seed, stratify=strat(eval_df)
    )
    return train_df, val_df, test_df


def check_unseen_choice_labels(splits: dict[str, pd.DataFrame], questions: list[dict]) -> None:
    """train.py derives choice classes from train; a class only seen in val/test would crash it."""
    for q in questions:
        if q["type"] != "choice":
            continue
        col = q["label_column"]
        known = set(splits["train"][col].dropna())
        if not known:
            raise ValueError(f"question '{q['name']}' has no labelled examples in train")
        for name in ("validation", "test"):
            unseen = set(splits[name][col].dropna()) - known
            if unseen:
                raise ValueError(
                    f"question '{q['name']}': labels {sorted(unseen)} appear in {name} but never in train. "
                    f"Add more examples of them, or use --stratify {col}."
                )


def build(
    config: dict,
    real_paths: list[str] | None,
    synthetic_dir: str | None,
    eval_on: str,
    val_size: float,
    test_size: float,
    stratify: str | None,
    seed: int,
    real_repeat: int = 1,
    id_prefix: str = "real",
) -> dict[str, pd.DataFrame]:
    text_column = config["dataset"]["text_column"]
    questions = config["questions"]

    real = load_real(real_paths, text_column, questions, id_prefix) if real_paths else None
    synth = load_synthetic(synthetic_dir, text_column, questions) if synthetic_dir else None
    if real is None and synth is None:
        raise ValueError("pass --real, --synthetic, or both")

    if real is not None and synth is not None:
        clash = set(real["id"]) & set(synth["id"])
        if clash:
            raise ValueError(f"ids used by both real and synthetic data: {sorted(clash)[:10]}")

    if real is not None and synth is not None and eval_on == "real":
        train_df, val_df, test_df = split_frame(real, val_size, test_size, stratify, seed)
        if real_repeat > 1:
            train_df = pd.concat([train_df] * real_repeat, ignore_index=True)
        train_df = pd.concat([train_df, synth], ignore_index=True)
    else:
        pool = pd.concat([f for f in (real, synth) if f is not None], ignore_index=True)
        train_df, val_df, test_df = split_frame(pool, val_size, test_size, stratify, seed)
        if real_repeat > 1:
            real_train = train_df[train_df["source"] == "real"]
            train_df = pd.concat([train_df] + [real_train] * (real_repeat - 1), ignore_index=True)

    columns = ["id", text_column] + [q["label_column"] for q in questions] + ["source"]
    splits = {
        "train": train_df.sample(frac=1.0, random_state=seed)[columns].reset_index(drop=True),
        "validation": val_df[columns].reset_index(drop=True),
        "test": test_df[columns].reset_index(drop=True),
    }
    check_unseen_choice_labels(splits, questions)
    return splits


def summarize(splits: dict[str, pd.DataFrame], questions: list[dict]) -> dict:
    summary = {}
    for name, df in splits.items():
        summary[name] = {
            "rows": len(df),
            "by_source": df["source"].value_counts().to_dict(),
            "labels": {
                q["name"]: df[q["label_column"]].value_counts(dropna=False).rename(str).to_dict() for q in questions
            },
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="training config (text column + questions are read from it)")
    parser.add_argument("--real", nargs="+", default=None, help="one or more real-data files")
    parser.add_argument("--synthetic", default=None, help="directory with synthetic {train,validation,test}.parquet")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--eval-on",
        choices=["real", "all"],
        default="real",
        help="with both sources: 'real' (default) keeps validation/test real-only and puts all synthetic data "
        "in train; 'all' pools everything and re-splits",
    )
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--stratify", default=None, help="label column to stratify the split on")
    parser.add_argument("--real-repeat", type=int, default=1, help="repeat real training rows N times (oversampling)")
    parser.add_argument("--id-prefix", default="real", help="prefix for generated ids of real rows without an id")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not (0 < args.val_size < 1 and 0 < args.test_size < 1 and args.val_size + args.test_size < 1):
        parser.error("--val-size and --test-size must be in (0, 1) and sum to less than 1")

    config = load_yaml_config(args.config)
    splits = build(
        config,
        real_paths=args.real,
        synthetic_dir=args.synthetic,
        eval_on=args.eval_on,
        val_size=args.val_size,
        test_size=args.test_size,
        stratify=args.stratify,
        seed=args.seed,
        real_repeat=args.real_repeat,
        id_prefix=args.id_prefix,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    for name, df in splits.items():
        dest = os.path.join(args.out_dir, f"{name}.parquet")
        df.to_parquet(dest, index=False)
        print(f"[splits] wrote {dest} ({len(df)} rows: {df['source'].value_counts().to_dict()})")

    for name in ("validation", "test"):
        if len(splits[name]) < 30:
            print(f"[warn] {name} has only {len(splits[name])} rows: metrics and calibration will be noisy")

    manifest = {
        "config": args.config,
        "real": args.real,
        "synthetic": args.synthetic,
        "eval_on": args.eval_on,
        "val_size": args.val_size,
        "test_size": args.test_size,
        "stratify": args.stratify,
        "real_repeat": args.real_repeat,
        "seed": args.seed,
        "splits": summarize(splits, config["questions"]),
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[splits] wrote {os.path.join(args.out_dir, 'manifest.json')}")
    print(
        f"\nNext: point a config's dataset.train/validation/test at {args.out_dir}/*.parquet, then\n"
        f"  python scripts/train.py --config <that config>"
    )


if __name__ == "__main__":
    main()
