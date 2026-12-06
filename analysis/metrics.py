"""Accuracy metrics for a test spectrum against a reference spectrum.

Conventions:
  * SNR is total reference power over total error power across all bins.
  * For real input signals the spectrum is conjugate-symmetric, so the
    spectral-peak metrics only look at bins 0..N/2.
"""

from __future__ import annotations

import numpy as np


def db10(ratio) -> float:
    ratio = float(ratio)
    return float("inf") if ratio == np.inf else 10 * np.log10(ratio)


def error_powers(test, reference) -> tuple[float, float]:
    """(reference energy, error energy), both as sums over all bins.

    Sum these over several trials before taking the ratio, so that averaging
    happens in power and not in dB.
    """
    t = np.asarray(test)
    r = np.asarray(reference)
    return float(np.sum(np.abs(r) ** 2)), float(np.sum(np.abs(t - r) ** 2))


def snr_db(test, reference) -> float:
    """10*log10(sum|ref|^2 / sum|test - ref|^2). Returns inf if they match exactly."""
    sig, err = error_powers(test, reference)
    return float("inf") if err == 0 else db10(sig / err)


def _magnitudes(X, real_input: bool) -> np.ndarray:
    X = np.asarray(X)
    return np.abs(X[: len(X) // 2 + 1] if real_input else X)


def _exclusion_mask(n_bins: int, bins, guard: int) -> np.ndarray:
    """True for bins within +/-guard of any bin in `bins`."""
    mask = np.zeros(n_bins, dtype=bool)
    for b in np.atleast_1d(bins):
        lo, hi = max(0, int(b) - guard), min(n_bins, int(b) + guard + 1)
        mask[lo:hi] = True
    return mask


def sfdr_db(X, signal_bins, guard: int = 0, real_input: bool = True) -> float:
    """Spur-free dynamic range: largest signal peak over largest other bin, in dB.

    signal_bins: bin index (or indices) of the wanted tone(s), in 0..N/2 for
    real input. guard: neighbouring bins also excluded (use >0 for leaky tones).
    DC counts as a spur, because a truncation bias shows up there.
    """
    mag = _magnitudes(X, real_input)
    sig = mag[np.atleast_1d(signal_bins)].max()
    others = mag[~_exclusion_mask(len(mag), signal_bins, guard)]
    spur = others.max() if others.size else 0.0
    return float("inf") if spur == 0 else 20 * np.log10(sig / spur)


def weak_tone_margin_db(X, weak_bin: int, strong_bin: int, guard: int = 0,
                        real_input: bool = True) -> float:
    """How far the weak tone's bin stands above the largest non-signal bin, in dB.

    Positive margin: the weak tone is the biggest thing in the spectrum after
    the strong tone, so it is detectable with no false alarm in this trial.
    """
    mag = _magnitudes(X, real_input)
    excluded = _exclusion_mask(len(mag), [strong_bin, weak_bin], guard)
    floor = mag[~excluded].max()
    weak = mag[weak_bin]
    if floor == 0:
        return float("inf")
    if weak == 0:
        return float("-inf")
    return float(20 * np.log10(weak / floor))


def weak_tone_detected(X, weak_bin: int, strong_bin: int, guard: int = 0,
                       real_input: bool = True) -> bool:
    return weak_tone_margin_db(X, weak_bin, strong_bin, guard, real_input) > 0
