"""Multi-head masked cross-entropy loss."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from src.data import QuestionSpec


def compute_loss(
    logits: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], specs: list[QuestionSpec]
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sum over questions of w_q * mean CE on the labelled examples of that question.

    A question with no labelled examples in the batch contributes nothing
    (never take a mean over zero elements).
    """
    device = next(iter(logits.values())).device
    total = torch.zeros((), device=device)
    per_head = {}
    for q in specs:
        mask = batch[f"{q.name}_mask"]
        if mask.sum() == 0:
            continue
        logit_q = logits[q.name][mask]
        label_q = batch[f"{q.name}_label"][mask]
        ce = F.cross_entropy(logit_q, label_q)
        total = total + q.weight * ce
        per_head[q.name] = ce.item()
    return total, per_head
