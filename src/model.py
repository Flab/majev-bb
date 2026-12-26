"""MultiHeadClassifier: one shared encoder, one classification head per question."""
from __future__ import annotations

import json
import os

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from src.data import QuestionSpec


class MultiHeadClassifier(nn.Module):
    def __init__(self, model_name: str, question_specs: list[QuestionSpec], pooling: str = "mean", dropout: float = 0.1):
        super().__init__()
        if pooling not in ("mean", "cls", "attention_fusion"):
            raise ValueError(f"pooling must be 'mean', 'cls', or 'attention_fusion', got '{pooling}'")
        self.model_name = model_name
        self.pooling = pooling
        self.question_specs = question_specs
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        if pooling == "attention_fusion":
            self.attn_pool = nn.Linear(hidden_size, 1)
            self.fusion_proj = nn.Sequential(
                nn.Linear(hidden_size * 3, hidden_size),
                nn.GELU(),
                nn.LayerNorm(hidden_size),
            )
        self.heads = nn.ModuleDict(
            {q.name: nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, len(q.classes))) for q in question_specs}
        )

    def pool(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls":
            return hidden_states[:, 0]
        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        summed = (hidden_states * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        mean_vec = summed / counts
        if self.pooling == "mean":
            return mean_vec
        # attention_fusion: combine [CLS], masked mean, and learned token-attention pooling
        cls_vec = hidden_states[:, 0]
        attn_scores = self.attn_pool(hidden_states).squeeze(-1)
        attn_scores = attn_scores.masked_fill(attention_mask == 0, -1e4)
        attn_weights = torch.softmax(attn_scores, dim=-1).unsqueeze(-1)
        attn_vec = (hidden_states * attn_weights).sum(dim=1)
        return self.fusion_proj(torch.cat([cls_vec, mean_vec, attn_vec], dim=-1))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        encoder_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.pool(encoder_out.last_hidden_state, attention_mask)
        return {name: head(pooled) for name, head in self.heads.items()}


def save_model(
    model: MultiHeadClassifier,
    out_dir: str,
    tokenizer=None,
    temperatures: dict[str, float] | None = None,
    max_length: int | None = None,
    dataset_config: dict | None = None,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))

    config = {
        "model_name": model.model_name,
        "pooling": model.pooling,
        "max_length": max_length,
        "questions": [q.to_dict() for q in model.question_specs],
        "dataset": dataset_config,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    temps = temperatures or {q.name: 1.0 for q in model.question_specs}
    with open(os.path.join(out_dir, "temperatures.json"), "w") as f:
        json.dump(temps, f, indent=2)

    if tokenizer is not None:
        tokenizer.save_pretrained(os.path.join(out_dir, "tokenizer"))


def load_model(model_dir: str, device: str = "cpu"):
    with open(os.path.join(model_dir, "config.json")) as f:
        config = json.load(f)
    specs = [QuestionSpec.from_dict(d) for d in config["questions"]]
    model = MultiHeadClassifier(config["model_name"], specs, pooling=config.get("pooling", "mean"))
    state = torch.load(os.path.join(model_dir, "model.pt"), map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    temps_path = os.path.join(model_dir, "temperatures.json")
    if os.path.exists(temps_path):
        with open(temps_path) as f:
            temperatures = json.load(f)
    else:
        temperatures = {q.name: 1.0 for q in specs}

    tokenizer_dir = os.path.join(model_dir, "tokenizer")
    tokenizer_source = tokenizer_dir if os.path.isdir(tokenizer_dir) else config["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)

    return model, specs, temperatures, tokenizer, config
