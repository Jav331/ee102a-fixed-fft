import numpy as np
import pytest

from analysis.metrics import (error_powers, sfdr_db, snr_db, weak_tone_detected,
                              weak_tone_margin_db)


def test_snr_known_ratio():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=10000)
    err = rng.normal(size=10000)
    err *= 1e-3 * np.linalg.norm(ref) / np.linalg.norm(err)  # error energy 60 dB down
    assert snr_db(ref + err, ref) == pytest.approx(60.0, abs=1e-9)


def test_snr_identical_is_inf():
    x = np.arange(8.0)
    assert snr_db(x, x) == float("inf")


def test_error_powers_sum_over_trials():
    s, e = error_powers([1 + 0j, 0], [1, 1])
    assert (s, e) == (2.0, 1.0)


def spectrum_with(N, peaks):
    X = np.zeros(N, dtype=complex)
    for k, a in peaks.items():
        X[k] = a
        X[(N - k) % N] = a  # conjugate-symmetric mirror, like a real signal
    return X


def test_sfdr():
    X = spectrum_with(64, {10: 1.0, 25: 1e-3})
    assert sfdr_db(X, 10) == pytest.approx(60.0)


def test_sfdr_guard_excludes_neighbours():
    X = spectrum_with(64, {10: 1.0, 11: 0.1, 25: 1e-3})
    assert sfdr_db(X, 10, guard=0) == pytest.approx(20.0)
    assert sfdr_db(X, 10, guard=1) == pytest.approx(60.0)


def test_sfdr_counts_dc():
    X = spectrum_with(64, {10: 1.0, 0: 1e-2})
    assert sfdr_db(X, 10) == pytest.approx(40.0)


def test_weak_tone_margin():
    X = spectrum_with(256, {20: 1.0, 70: 1e-3, 100: 1e-4})
    assert weak_tone_margin_db(X, 70, 20) == pytest.approx(20.0)
    assert weak_tone_detected(X, 70, 20)
    X[100] = X[256 - 100] = 1e-2  # a spur above the weak tone
    assert weak_tone_margin_db(X, 70, 20) == pytest.approx(-20.0)
    assert not weak_tone_detected(X, 70, 20)
