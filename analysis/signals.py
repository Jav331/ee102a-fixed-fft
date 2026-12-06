"""Test signals in full-scale units (|x| < 1 so they fit Q1.(B-1) without overflow).

Frequencies are given in DFT bins: a tone at bin k completes k cycles in N
samples. Integer k is "coherent" (all energy lands in one bin); non-integer k
leaks into neighbouring bins.

The default amplitude of 0.9 leaves headroom so that rounding can never push a
value up to +1.0, which is not representable.
"""

from __future__ import annotations

import numpy as np

DEFAULT_AMPLITUDE = 0.9


def _rng(seed):
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def tone(N: int, k: float, amplitude: float = DEFAULT_AMPLITUDE, phase: float = 0.0,
         complex_: bool = False) -> np.ndarray:
    """A*cos(2*pi*k*n/N + phase), or the complex exponential if complex_."""
    n = np.arange(N)
    arg = 2 * np.pi * k * n / N + phase
    return amplitude * (np.exp(1j * arg) if complex_ else np.cos(arg))


def two_tone(N: int, k_strong: float, k_weak: float, rel_db: float = -60.0,
             amplitude: float = DEFAULT_AMPLITUDE, phases=(0.0, 0.0)) -> np.ndarray:
    """Strong tone plus a tone rel_db below it. The peak stays <= amplitude."""
    r = 10 ** (rel_db / 20)
    a_strong = amplitude / (1 + r)
    return (tone(N, k_strong, a_strong, phases[0])
            + tone(N, k_weak, a_strong * r, phases[1]))


def uniform_complex_noise(N: int, seed=None, amplitude: float = DEFAULT_AMPLITUDE) -> np.ndarray:
    """White complex noise, real and imag parts each uniform on +/-amplitude/sqrt(2).

    This is the input model in Oppenheim & Schafer's fixed-point FFT analysis:
    |x[n]| < amplitude < 1, so the per-stage /2 scaling cannot overflow.
    Mean power E|x|^2 = amplitude^2 / 3.
    """
    rng = _rng(seed)
    a = amplitude / np.sqrt(2)
    return rng.uniform(-a, a, N) + 1j * rng.uniform(-a, a, N)


def white_noise(N: int, rms: float = 0.25, seed=None) -> np.ndarray:
    """Real Gaussian white noise, clipped to +/-DEFAULT_AMPLITUDE."""
    rng = _rng(seed)
    return np.clip(rng.normal(0.0, rms, N), -DEFAULT_AMPLITUDE, DEFAULT_AMPLITUDE)


def chirp(N: int, k0: float, k1: float, amplitude: float = DEFAULT_AMPLITUDE) -> np.ndarray:
    """Linear chirp sweeping from bin k0 to bin k1 over N samples."""
    n = np.arange(N)
    phase = 2 * np.pi * (k0 * n + (k1 - k0) * n**2 / (2 * N)) / N
    return amplitude * np.cos(phase)


def mean_power(x) -> float:
    """Mean |x[n]|^2."""
    return float(np.mean(np.abs(np.asarray(x)) ** 2))
