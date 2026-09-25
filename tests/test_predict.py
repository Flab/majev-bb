"""Predictor output schema for choice/yesno/score, using a fake encoder+tokenizer (no downloads)."""
from types import SimpleNamespace

import torch
import torch.nn as nn

from src.data import QuestionSpec
from src.model import MultiHeadClassifier
from src.predict import Predictor


class _FakeEncoderOutput:
    def __init__(self, last_hidden_state):
        self.last_hidden_state = last_hidden_state


class _FakeEncoder(nn.Module):
    """Stands in for AutoModel: same forward interface, tiny and untrained."""

    def __init__(self, hidden_size):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)

    def forward(self, input_ids, attention_mask):
        batch, seq = input_ids.shape
        hidden = torch.randn(batch, seq, self.config.hidden_size)
        return _FakeEncoderOutput(hidden)


class _FakeTokenizer:
    def __call__(self, texts, padding=True, truncation=True, max_length=16, return_tensors="pt"):
        batch = len(texts)
        seq_len = 5
        return {
            "input_ids": torch.randint(0, 100, (batch, seq_len)),
            "attention_mask": torch.ones(batch, seq_len, dtype=torch.long),
        }


def _build_fake_model(specs, hidden_size=8):
    model = MultiHeadClassifier.__new__(MultiHeadClassifier)
    nn.Module.__init__(model)
    model.model_name = "fake"
    model.pooling = "mean"
    model.question_specs = specs
    model.encoder = _FakeEncoder(hidden_size)
    model.heads = nn.ModuleDict(
        {q.name: nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden_size, len(q.classes))) for q in specs}
    )
    return model


def _make_predictor(dtype="float32"):
    specs = [
        QuestionSpec(name="topic", type="choice", label_column="topic", classes=["billing", "sales", "support"]),
        QuestionSpec(name="urgent", type="yesno", label_column="urgent", classes=["no", "yes"]),
        QuestionSpec(
            name="satisfaction",
            type="score",
            label_column="satisfaction",
            classes=["1", "2", "3", "4", "5"],
            levels=[1, 2, 3, 4, 5],
        ),
    ]
    model = _build_fake_model(specs)
    temperatures = {"topic": 1.2, "urgent": 1.0, "satisfaction": 0.9}
    predictor = Predictor(
        model, specs, temperatures, _FakeTokenizer(), {"max_length": 16}, device="cpu", dtype=dtype
    )
    return predictor


def test_choice_schema():
    predictor = _make_predictor()
    entry = predictor.predict(["ciao come stai"])[0]["topic"]
    assert set(entry.keys()) == {"distribution", "answer", "probability"}
    assert set(entry["distribution"].keys()) == {"billing", "sales", "support"}
    assert entry["answer"] in entry["distribution"]
    assert abs(sum(entry["distribution"].values()) - 1.0) < 1e-5
    assert entry["probability"] == max(entry["distribution"].values())
    assert entry["distribution"][entry["answer"]] == entry["probability"]


def test_yesno_schema():
    predictor = _make_predictor()
    entry = predictor.predict(["testo"])[0]["urgent"]
    assert set(entry["distribution"].keys()) == {"no", "yes"}
    assert entry["answer"] in {"no", "yes"}
    assert "expected" not in entry


def test_score_schema_has_expected_value():
    predictor = _make_predictor()
    entry = predictor.predict(["testo"])[0]["satisfaction"]
    assert set(entry["distribution"].keys()) == {"1", "2", "3", "4", "5"}
    assert "expected" in entry
    assert 1.0 <= entry["expected"] <= 5.0


def test_batched_predict_returns_one_entry_per_text_with_all_questions():
    predictor = _make_predictor()
    out = predictor.predict(["a", "b", "c"], batch_size=2)
    assert len(out) == 3
    for entry in out:
        assert set(entry.keys()) == {"topic", "urgent", "satisfaction"}


def test_bfloat16_dtype_produces_same_output_schema():
    predictor = _make_predictor(dtype="bfloat16")
    entry = predictor.predict(["ciao come stai"])[0]["topic"]
    assert set(entry.keys()) == {"distribution", "answer", "probability"}
    assert abs(sum(entry["distribution"].values()) - 1.0) < 1e-5


def test_invalid_dtype_rejected():
    import pytest

    with pytest.raises(ValueError):
        _make_predictor(dtype="float16")
