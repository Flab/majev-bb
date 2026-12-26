import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import TRAINING_DEFAULTS, QuestionSpec, build_question_specs
from src.losses import compute_loss
from src.metrics import selective_abstention
from src.model import MultiHeadClassifier


def _make_specs(with_class_weights: bool = False):
    return [
        QuestionSpec(
            name="a",
            type="choice",
            label_column="a",
            weight=1.0,
            classes=["x", "y", "z"],
            class_weights=[1.0, 1.5, 2.5] if with_class_weights else None,
        ),
        QuestionSpec(
            name="b",
            type="yesno",
            label_column="b",
            weight=2.0,
            classes=["no", "yes"],
        ),
    ]


class _DummyEncoder(nn.Module):
    def __init__(self, hidden_size: int = 16):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.emb = nn.Embedding(32, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


def test_training_defaults_preserve_backwards_compatibility():
    assert TRAINING_DEFAULTS["pooling"] == "mean"
    assert TRAINING_DEFAULTS["loss"] == "ce"
    assert TRAINING_DEFAULTS["focal_gamma"] == 2.0


def test_question_spec_class_weights_validation():
    df = pd.DataFrame({"a": ["x", "y", "z"]})
    specs = build_question_specs(
        [{"name": "a", "type": "choice", "label_column": "a", "class_weights": [1.0, 2.0, 3.0]}],
        df,
    )
    assert specs[0].class_weights == [1.0, 2.0, 3.0]
    roundtrip = QuestionSpec.from_dict(specs[0].to_dict())
    assert roundtrip.class_weights == [1.0, 2.0, 3.0]

    with pytest.raises(ValueError, match="class_weights length"):
        build_question_specs(
            [{"name": "a", "type": "choice", "label_column": "a", "class_weights": [1.0, 2.0]}],
            df,
        )


def test_attention_fusion_pooling_forward_and_gradients(monkeypatch):
    monkeypatch.setattr("src.model.AutoModel.from_pretrained", lambda *a, **kw: _DummyEncoder(16))
    specs = _make_specs()

    model_mean = MultiHeadClassifier("dummy", specs, pooling="mean")
    model_attn = MultiHeadClassifier("dummy", specs, pooling="attention_fusion")

    assert not hasattr(model_mean, "attn_pool")
    assert hasattr(model_attn, "attn_pool")

    input_ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    out = model_attn(input_ids, attention_mask)
    assert out["a"].shape == (2, 3)
    assert out["b"].shape == (2, 2)

    loss = out["a"].sum() + out["b"].sum()
    loss.backward()
    assert model_attn.attn_pool.weight.grad is not None


def test_invalid_pooling_raises(monkeypatch):
    monkeypatch.setattr("src.model.AutoModel.from_pretrained", lambda *a, **kw: _DummyEncoder(16))
    with pytest.raises(ValueError, match="pooling must be"):
        MultiHeadClassifier("dummy", _make_specs(), pooling="invalid")


def test_focal_loss_gamma_zero_matches_ce():
    specs = _make_specs(with_class_weights=False)
    logits = {
        "a": torch.randn(4, 3, requires_grad=True),
        "b": torch.randn(4, 2, requires_grad=True),
    }
    batch = {
        "a_label": torch.tensor([0, 1, -1, 2]),
        "a_mask": torch.tensor([True, True, False, True]),
        "b_label": torch.tensor([0, 1, 1, 0]),
        "b_mask": torch.tensor([True, True, True, True]),
    }
    ce_loss, _ = compute_loss(logits, batch, specs, loss_type="ce")
    focal0_loss, _ = compute_loss(logits, batch, specs, loss_type="focal", focal_gamma=0.0)
    assert torch.isclose(ce_loss, focal0_loss, atol=1e-6)


def test_focal_loss_with_class_weights_downweights_easy_examples():
    specs = _make_specs(with_class_weights=True)
    # Very confident correct predictions -> focal loss should be strictly smaller than CE
    logits = {
        "a": torch.tensor([[8.0, -4.0, -4.0], [-4.0, 8.0, -4.0], [-4.0, -4.0, 8.0]]),
        "b": torch.zeros(3, 2),
    }
    batch = {
        "a_label": torch.tensor([0, 1, 2]),
        "a_mask": torch.tensor([True, True, True]),
        "b_label": torch.tensor([-1, -1, -1]),
        "b_mask": torch.tensor([False, False, False]),
    }
    ce_loss, _ = compute_loss(logits, batch, specs, loss_type="ce")
    focal_loss, _ = compute_loss(logits, batch, specs, loss_type="focal", focal_gamma=2.0)
    assert focal_loss.item() < ce_loss.item()


def test_invalid_loss_type_raises():
    specs = _make_specs()
    logits = {"a": torch.zeros(2, 3), "b": torch.zeros(2, 2)}
    batch = {
        "a_label": torch.tensor([0, 1]),
        "a_mask": torch.tensor([True, True]),
        "b_label": torch.tensor([0, 1]),
        "b_mask": torch.tensor([True, True]),
    }
    with pytest.raises(ValueError, match="loss_type must be"):
        compute_loss(logits, batch, specs, loss_type="unknown")


def test_selective_abstention_coverage_and_accuracy():
    # 4 examples: 2 high-confidence correct, 1 medium-confidence wrong, 1 low-confidence wrong
    probs = np.array(
        [
            [0.95, 0.05],
            [0.08, 0.92],
            [0.72, 0.28],
            [0.55, 0.45],
        ]
    )
    y_true = np.array([0, 1, 1, 1])

    curve = selective_abstention(probs, y_true, thresholds=[0.5, 0.8, 0.99])
    assert curve[0]["coverage"] == pytest.approx(1.0)
    assert curve[0]["selective_accuracy"] == pytest.approx(0.5)
    assert curve[0]["abstained"] == 0
    assert curve[0]["abstained_error_rate"] is None

    assert curve[1]["coverage"] == pytest.approx(0.5)
    assert curve[1]["selective_accuracy"] == pytest.approx(1.0)
    assert curve[1]["accepted"] == 2
    assert curve[1]["abstained"] == 2
    assert curve[1]["abstained_error_rate"] == pytest.approx(1.0)

    assert curve[2]["coverage"] == pytest.approx(0.0)
    assert curve[2]["selective_accuracy"] is None
    assert curve[2]["abstained"] == 4
