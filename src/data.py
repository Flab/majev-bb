"""Question configuration, label encoding, and the multi-head dataset/collate."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import torch
import yaml

MISSING_LABEL = -1

# Used for every `training` key a config leaves out.
TRAINING_DEFAULTS = {
    "model": "jhu-clsp/mmBERT-base",
    "pooling": "mean",
    "loss": "ce",
    "focal_gamma": 2.0,
    "max_length": 1024,
    "lr": 3.0e-5,
    "batch_size": 8,
    "epochs": 5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "seed": 42,
}


@dataclass
class QuestionSpec:
    name: str
    type: str  # choice | yesno | score
    label_column: str
    weight: float = 1.0
    classes: list[str] = field(default_factory=list)
    levels: Optional[list] = None  # raw levels, score only (same order as classes)
    class_weights: Optional[list[float]] = None  # optional per-class loss weights (same order as classes)

    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "type": self.type,
            "label_column": self.label_column,
            "weight": self.weight,
            "classes": self.classes,
            "levels": self.levels,
        }
        if self.class_weights is not None:
            d["class_weights"] = self.class_weights
        return d

    @staticmethod
    def from_dict(d: dict) -> "QuestionSpec":
        return QuestionSpec(
            name=d["name"],
            type=d["type"],
            label_column=d["label_column"],
            weight=d.get("weight", 1.0),
            classes=d["classes"],
            levels=d.get("levels"),
            class_weights=d.get("class_weights"),
        )


def load_yaml_config(path: str) -> dict:
    """Load a config, filling in `dataset.text_column` ("text") and the `training` defaults."""
    with open(path) as f:
        config = yaml.safe_load(f)
    config["dataset"] = {"text_column": "text", **config["dataset"]}
    config["training"] = {**TRAINING_DEFAULTS, **(config.get("training") or {})}
    return config


def build_question_specs(questions_config: list[dict], train_df: pd.DataFrame) -> list[QuestionSpec]:
    """Build QuestionSpec list, resolving the class list of each question from training data."""
    specs = []
    for qc in questions_config:
        name = qc["name"]
        qtype = qc["type"]
        label_column = qc["label_column"]
        weight = qc.get("weight", 1.0)

        if qtype == "choice":
            values = train_df[label_column].dropna().astype(str).unique().tolist()
            classes = sorted(values)
            levels = None
        elif qtype == "yesno":
            classes = ["no", "yes"]
            levels = None
        elif qtype == "score":
            levels = qc["levels"]
            classes = [str(v) for v in levels]
        else:
            raise ValueError(f"Unknown question type '{qtype}' for question '{name}'")

        class_weights = qc.get("class_weights")
        if class_weights is not None:
            class_weights = [float(w) for w in class_weights]
            if len(class_weights) != len(classes):
                raise ValueError(
                    f"Question '{name}': class_weights length ({len(class_weights)}) "
                    f"must match number of classes ({len(classes)}: {classes})"
                )

        specs.append(
            QuestionSpec(
                name=name,
                type=qtype,
                label_column=label_column,
                weight=weight,
                classes=classes,
                levels=levels,
                class_weights=class_weights,
            )
        )
    return specs


def validate_labels(df: pd.DataFrame, split_name: str, specs: list[QuestionSpec]) -> None:
    """Raise a clear error if `df` contains labels outside a question's known classes."""
    for q in specs:
        col = df[q.label_column]
        seen = set(col.dropna().astype(str).unique().tolist())
        unknown = seen - set(q.classes)
        if unknown:
            raise ValueError(
                f"Unknown labels for question '{q.name}' in split '{split_name}': {sorted(unknown)}. "
                f"Known classes (from training data): {q.classes}"
            )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MultiHeadDataset(torch.utils.data.Dataset):
    """Texts plus, for every question, an integer label id or MISSING_LABEL."""

    def __init__(self, df: pd.DataFrame, text_column: str, specs: list[QuestionSpec]):
        self.texts = df[text_column].tolist()
        self.specs = specs
        self.label_ids: dict[str, list[int]] = {}
        for q in specs:
            class_to_id = {c: i for i, c in enumerate(q.classes)}
            col = df[q.label_column]
            ids = []
            for v in col:
                if pd.isna(v):
                    ids.append(MISSING_LABEL)
                else:
                    ids.append(class_to_id[str(v)])
            self.label_ids[q.name] = ids

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        item = {"text": self.texts[idx]}
        for q in self.specs:
            item[q.name] = self.label_ids[q.name][idx]
        return item


def make_collate_fn(tokenizer, specs: list[QuestionSpec], max_length: int):
    def collate(batch: list[dict]) -> dict:
        texts = [item["text"] for item in batch]
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        out = {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}
        for q in specs:
            labels = torch.tensor([item[q.name] for item in batch], dtype=torch.long)
            out[f"{q.name}_label"] = labels
            out[f"{q.name}_mask"] = labels != MISSING_LABEL
        return out

    return collate
