"""scripts/build_dataset.py: label normalisation and real/synthetic split policy."""
import importlib.util
import os

import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "build_dataset", os.path.join(os.path.dirname(__file__), "..", "scripts", "build_dataset.py")
)
build_dataset = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_dataset)

CONFIG = {
    "dataset": {"text_column": "text"},
    "questions": [
        {"name": "ok", "type": "yesno", "label_column": "ok"},
        {"name": "decision", "type": "choice", "label_column": "decision"},
        {"name": "urgency", "type": "score", "label_column": "urgency", "levels": [1, 2, 3]},
    ],
}


def _real_csv(tmp_path, n=40):
    rows = [
        {
            "text": f"documento reale {i}",
            "ok": ["Sì", "no", True, 0][i % 4],
            "decision": ["approve", "hold"][i % 2],
            "urgency": [1, 2.0, "3"][i % 3],
        }
        for i in range(n)
    ]
    path = tmp_path / "real.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _synthetic_dir(tmp_path, n=60):
    out = tmp_path / "synth"
    out.mkdir()
    df = pd.DataFrame(
        {
            "id": [f"proc-{i:04d}" for i in range(n)],
            "text": [f"documento sintetico {i}" for i in range(n)],
            "ok": ["yes", "no"] * (n // 2),
            "decision": ["approve", "hold", "reject"] * (n // 3),
            "urgency": ["1", "2", "3"] * (n // 3),
        }
    )
    for name, part in zip(["train", "validation", "test"], [df[:40], df[40:50], df[50:]]):
        part.to_parquet(out / f"{name}.parquet", index=False)
    return str(out)


def test_normalize_labels():
    df = pd.DataFrame({"ok": ["SI", "false", None], "decision": [" hold ", "approve", None], "urgency": [3, "2", None]})
    out = build_dataset.normalize_labels(df, CONFIG["questions"], "test")
    assert out["ok"].tolist() == ["yes", "no", None]
    assert out["decision"].tolist() == ["hold", "approve", None]
    assert out["urgency"].tolist() == ["3", "2", None]


def test_invalid_labels_raise():
    df = pd.DataFrame({"ok": ["maybe"], "decision": ["x"], "urgency": [1]})
    with pytest.raises(ValueError, match="ok"):
        build_dataset.normalize_labels(df, CONFIG["questions"], "test")
    df = pd.DataFrame({"ok": ["yes"], "decision": ["x"], "urgency": [7]})
    with pytest.raises(ValueError, match="urgency"):
        build_dataset.normalize_labels(df, CONFIG["questions"], "test")


def test_real_only(tmp_path):
    splits = build_dataset.build(CONFIG, [_real_csv(tmp_path)], None, "real", 0.2, 0.2, "decision", seed=0)
    assert sum(len(df) for df in splits.values()) == 40
    ids = [set(df["id"]) for df in splits.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert all((df["source"] == "real").all() for df in splits.values())


def test_mixed_eval_on_real_keeps_synthetic_in_train(tmp_path):
    splits = build_dataset.build(
        CONFIG, [_real_csv(tmp_path)], _synthetic_dir(tmp_path), "real", 0.2, 0.2, "decision", seed=0
    )
    assert (splits["train"]["source"] == "synthetic").sum() == 60
    assert (splits["validation"]["source"] == "real").all()
    assert (splits["test"]["source"] == "real").all()


def test_mixed_eval_on_all_pools(tmp_path):
    splits = build_dataset.build(
        CONFIG, [_real_csv(tmp_path)], _synthetic_dir(tmp_path), "all", 0.2, 0.2, None, seed=0
    )
    assert sum(len(df) for df in splits.values()) == 100
    assert set(pd.concat(splits.values())["source"]) == {"real", "synthetic"}


def test_real_repeat_oversamples_train(tmp_path):
    real, synth = _real_csv(tmp_path), _synthetic_dir(tmp_path)
    base = build_dataset.build(CONFIG, [real], synth, "real", 0.2, 0.2, None, 0)
    rep = build_dataset.build(CONFIG, [real], synth, "real", 0.2, 0.2, None, 0, real_repeat=3)
    n_real = (base["train"]["source"] == "real").sum()
    assert (rep["train"]["source"] == "real").sum() == 3 * n_real
    assert len(rep["validation"]) == len(base["validation"])


def test_choice_label_unseen_in_train_raises():
    splits = {
        "train": pd.DataFrame({"decision": ["approve"]}),
        "validation": pd.DataFrame({"decision": ["reject"]}),
        "test": pd.DataFrame({"decision": ["approve"]}),
    }
    with pytest.raises(ValueError, match="never in train"):
        build_dataset.check_unseen_choice_labels(splits, [CONFIG["questions"][1]])


def test_numeric_ids_with_gaps_are_kept_and_filled_without_clashes(tmp_path):
    path = tmp_path / "ids.csv"
    pd.DataFrame({"id": [1, None, 3], "text": ["a", "b", "c"], "ok": ["yes", "no", "yes"]}).to_csv(path, index=False)
    df = build_dataset.load_real([str(path)], "text", CONFIG["questions"][:1], "real")
    assert df["id"].tolist() == ["1", "real-00000", "3"]

    path = tmp_path / "ids2.csv"
    pd.DataFrame({"id": ["real-00000", None], "text": ["a", "b"], "ok": ["yes", "no"]}).to_csv(path, index=False)
    df = build_dataset.load_real([str(path)], "text", CONFIG["questions"][:1], "real")
    assert df["id"].tolist() == ["real-00000", "real-00001"]
