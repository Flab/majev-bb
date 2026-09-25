"""Post-hoc temperature scaling, one temperature per head."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from src.metrics import nll_from_probs, softmax_probs

T_MIN = 0.05
T_MAX = 20.0


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit T minimizing NLL, via a bounded 1-D search over log T in [log(T_MIN), log(T_MAX)].

    The bound matters: on perfectly separable data NLL keeps decreasing as
    T -> 0 and an unbounded optimiser would diverge.
    """

    def nll_at_log_t(log_t: float) -> float:
        t = np.exp(log_t)
        probs = softmax_probs(logits, temperature=t)
        return nll_from_probs(probs, labels)

    result = minimize_scalar(
        nll_at_log_t,
        bounds=(np.log(T_MIN), np.log(T_MAX)),
        method="bounded",
    )
    t = float(np.exp(result.x))
    return min(max(t, T_MIN), T_MAX)


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    return softmax_probs(logits, temperature=temperature)
