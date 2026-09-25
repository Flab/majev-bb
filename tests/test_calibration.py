import numpy as np

from src.calibration import T_MAX, T_MIN, apply_temperature, fit_temperature
from src.metrics import nll_from_probs, softmax_probs

rng = np.random.default_rng(0)


def random_logits(n=200, k=5):
    return rng.normal(size=(n, k)).astype(np.float64)


def test_temperature_one_leaves_probabilities_unchanged():
    logits = random_logits()
    probs_t1 = apply_temperature(logits, 1.0)
    probs_plain = softmax_probs(logits, temperature=1.0)
    np.testing.assert_allclose(probs_t1, probs_plain, atol=1e-10)


def test_argmax_unchanged_for_any_positive_temperature():
    logits = random_logits()
    base_argmax = logits.argmax(axis=1)
    for t in [0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0]:
        probs = apply_temperature(logits, t)
        np.testing.assert_array_equal(probs.argmax(axis=1), base_argmax)


def test_fitted_temperature_does_not_increase_nll_on_fitting_data():
    logits = random_logits()
    labels = rng.integers(0, 5, size=logits.shape[0])
    t = fit_temperature(logits, labels)
    nll_t1 = nll_from_probs(softmax_probs(logits, temperature=1.0), labels)
    nll_t = nll_from_probs(softmax_probs(logits, temperature=t), labels)
    assert nll_t <= nll_t1 + 1e-8


def test_fit_stays_within_bounds_on_perfectly_separable_data():
    n, k = 100, 4
    labels = rng.integers(0, k, size=n)
    logits = np.full((n, k), -1000.0)
    logits[np.arange(n), labels] = 1000.0  # perfectly separable, huge margin
    t = fit_temperature(logits, labels)
    assert T_MIN <= t <= T_MAX
