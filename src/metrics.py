"""Classification metrics shared by training validation, the baseline, and evaluate.py."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix as sk_confusion_matrix
from sklearn.metrics import f1_score, precision_recall_fscore_support

EPS = 1e-12


def softmax_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=-1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=-1, keepdims=True)


def nll_from_probs(probs: np.ndarray, y_true: np.ndarray) -> float:
    p_true = probs[np.arange(len(y_true)), y_true]
    return float(-np.log(np.clip(p_true, EPS, 1.0)).mean())


def brier_score(probs: np.ndarray, y_true: np.ndarray, n_classes: int) -> float:
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    present = sorted(set(y_true.tolist()))
    return float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    labels = list(range(len(classes)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        classes[i]: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i in labels
    }


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> np.ndarray:
    return sk_confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> dict:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == y_true).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            bin_conf = float(confidences[mask].mean())
            bin_acc = float(correct[mask].mean())
            ece += (count / n) * abs(bin_acc - bin_conf)
        else:
            bin_conf = None
            bin_acc = None
        bins.append({"lo": float(lo), "hi": float(hi), "count": count, "confidence": bin_conf, "accuracy": bin_acc})
    return {"ece": float(ece), "bins": bins}


def reliability_diagram(ece_result: dict, out_path: str, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = ece_result["bins"]
    centers = [(b["lo"] + b["hi"]) / 2 for b in bins]
    accs = [b["accuracy"] if b["accuracy"] is not None else 0.0 for b in bins]
    counts = [b["count"] for b in bins]
    width = 1.0 / len(bins)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5, 6), height_ratios=[3, 1], sharex=True)
    ax1.bar(centers, accs, width=width * 0.9, edgecolor="black", label="accuracy", color="#4C72B0")
    ax1.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    ax1.set_ylabel("accuracy")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_title(f"{title}, ECE={ece_result['ece']:.4f}" if title else f"ECE={ece_result['ece']:.4f}", fontsize=10)
    ax1.legend()

    ax2.bar(centers, counts, width=width * 0.9, color="#888888")
    ax2.set_ylabel("count")
    ax2.set_xlabel("confidence (top-class probability)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def selective_abstention(
    probs: np.ndarray,
    y_true: np.ndarray,
    thresholds: list[float] | None = None,
) -> list[dict]:
    """Coverage-accuracy trade-off when abstaining below a confidence threshold tau.

    Predictions with top-class probability >= tau are accepted; the rest are
    abstained (e.g. routed to a slower fallback or human review).
    """
    if thresholds is None:
        thresholds = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = predictions == y_true
    n = len(y_true)

    results = []
    for tau in thresholds:
        accepted = confidences >= tau
        n_accepted = int(accepted.sum())
        n_abstained = n - n_accepted
        coverage = float(n_accepted / n) if n > 0 else 0.0
        sel_acc = float(correct[accepted].mean()) if n_accepted > 0 else None
        abstained_err = float((~correct[~accepted]).mean()) if n_abstained > 0 else None
        results.append(
            {
                "threshold": float(tau),
                "coverage": coverage,
                "selective_accuracy": sel_acc,
                "accepted": n_accepted,
                "abstained": n_abstained,
                "abstained_error_rate": abstained_err,
            }
        )
    return results


def full_report(logits: np.ndarray, y_true: np.ndarray, classes: list[str], temperature: float = 1.0) -> dict:
    probs = softmax_probs(logits, temperature)
    y_pred = probs.argmax(axis=1)
    ece_result = expected_calibration_error(probs, y_true, n_bins=10)
    return {
        "temperature": temperature,
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
        "nll": nll_from_probs(probs, y_true),
        "brier": brier_score(probs, y_true, len(classes)),
        "ece": ece_result["ece"],
        "ece_bins": ece_result["bins"],
        "per_class": per_class_report(y_true, y_pred, classes),
        "confusion_matrix": confusion_matrix(y_true, y_pred, classes).tolist(),
    }
