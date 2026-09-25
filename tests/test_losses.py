import math

import pytest
import torch

from src.data import QuestionSpec
from src.losses import compute_loss


def make_specs():
    return [
        QuestionSpec(name="a", type="choice", label_column="a", weight=1.0, classes=["x", "y", "z"]),
        QuestionSpec(name="b", type="choice", label_column="b", weight=2.0, classes=["no", "yes"]),
    ]


def test_missing_labels_are_excluded_from_loss():
    specs = make_specs()
    logits = {
        "a": torch.randn(4, 3, requires_grad=True),
        "b": torch.randn(4, 2, requires_grad=True),
    }
    batch = {
        "a_label": torch.tensor([0, 1, -1, 2]),
        "a_mask": torch.tensor([True, True, False, True]),
        "b_label": torch.tensor([-1, -1, -1, -1]),
        "b_mask": torch.tensor([False, False, False, False]),
    }
    loss, per_head = compute_loss(logits, batch, specs)
    assert "b" not in per_head  # entirely missing in this batch -> skipped
    assert "a" in per_head

    # loss should equal CE computed on the 3 non-missing "a" examples only
    import torch.nn.functional as F

    expected = F.cross_entropy(logits["a"][batch["a_mask"]], logits["a"].new_tensor([0, 1, 2], dtype=torch.long))
    assert torch.isclose(loss, expected, atol=1e-6)


def test_batch_with_no_labels_for_any_question_gives_zero_loss():
    specs = make_specs()
    logits = {"a": torch.randn(2, 3), "b": torch.randn(2, 2)}
    batch = {
        "a_label": torch.tensor([-1, -1]),
        "a_mask": torch.tensor([False, False]),
        "b_label": torch.tensor([-1, -1]),
        "b_mask": torch.tensor([False, False]),
    }
    loss, per_head = compute_loss(logits, batch, specs)
    assert per_head == {}
    assert loss.item() == 0.0


def test_weight_scales_the_head_contribution():
    specs = make_specs()  # b has weight 2.0
    logits = {"a": torch.zeros(2, 3), "b": torch.zeros(2, 2)}
    batch = {
        "a_label": torch.tensor([-1, -1]),
        "a_mask": torch.tensor([False, False]),
        "b_label": torch.tensor([0, 1]),
        "b_mask": torch.tensor([True, True]),
    }
    loss, per_head = compute_loss(logits, batch, specs)
    # uniform logits -> CE = log(2); total loss should be weight * CE
    assert loss.item() == pytest.approx(2.0 * math.log(2), abs=1e-5)
