"""Multi-head masked cross-entropy and focal loss."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from src.data import QuestionSpec


def compute_loss(
    logits: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    specs: list[QuestionSpec],
    loss_type: str = "ce",
    focal_gamma: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sum over questions of w_q * mean loss on the labelled examples of that question.

    Supports standard cross-entropy (`loss_type="ce"`, default) and multi-class
    focal loss (`loss_type="focal"`) with optional per-head `class_weights`.
    A question with no labelled examples in the batch contributes nothing
    (never take a mean over zero elements).
    """
    if loss_type not in ("ce", "focal"):
        raise ValueError(f"loss_type must be 'ce' or 'focal', got '{loss_type}'")

    device = next(iter(logits.values())).device
    total = torch.zeros((), device=device)
    per_head = {}
    for q in specs:
        mask = batch[f"{q.name}_mask"]
        if mask.sum() == 0:
            continue
        logit_q = logits[q.name][mask]
        label_q = batch[f"{q.name}_label"][mask]
        weight_t = (
            torch.tensor(q.class_weights, dtype=logit_q.dtype, device=logit_q.device)
            if q.class_weights is not None
            else None
        )
        if loss_type == "ce":
            head_loss = F.cross_entropy(logit_q, label_q, weight=weight_t)
        else:
            ce_unweighted = F.cross_entropy(logit_q, label_q, reduction="none")
            pt = torch.exp(-ce_unweighted)
            focal_factor = (1.0 - pt).pow(focal_gamma)
            if weight_t is not None:
                alpha_t = weight_t.gather(0, label_q)
                head_loss = (alpha_t * focal_factor * ce_unweighted).mean()
            else:
                head_loss = (focal_factor * ce_unweighted).mean()
        total = total + q.weight * head_loss
        per_head[q.name] = head_loss.item()
    return total, per_head
