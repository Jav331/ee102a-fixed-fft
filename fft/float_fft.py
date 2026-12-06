"""Floating-point radix-2 decimation-in-time FFT (the reference model).

Same structure the fixed-point model uses: bit-reverse the input, then
log2(N) stages of butterflies. Stage s combines blocks of size m = 2**s:

    top' = top + W_m^j * bot
    bot' = top - W_m^j * bot,      W_m^j = exp(-2*pi*i*j/m),  j = 0..m/2-1

Each stage costs N/2 butterflies, so the whole transform is (N/2)*log2(N)
complex multiplies instead of the N**2 of the direct DFT.

All functions transform along the last axis, so a 2-D array is a batch of
1-D transforms (used by fft2).
"""

from __future__ import annotations

import numpy as np


def is_power_of_two(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def _check_length(N: int) -> int:
    if not is_power_of_two(N):
        raise ValueError(f"radix-2 FFT needs a power-of-two length, got {N}")
    return N.bit_length() - 1  # log2(N)


def bit_reverse_indices(N: int) -> np.ndarray:
    """Permutation p with p[i] = i with its log2(N) address bits reversed."""
    nu = _check_length(N)
    idx = np.arange(N)
    rev = np.zeros(N, dtype=np.int64)
    for b in range(nu):
        rev |= ((idx >> b) & 1) << (nu - 1 - b)
    return rev


def dit_stage(a: np.ndarray, s: int) -> np.ndarray:
    """Apply butterfly stage s (block size m = 2**s) along the last axis, unscaled."""
    N = a.shape[-1]
    lead = a.shape[:-1]
    m = 1 << s
    half = m >> 1
    w = np.exp(-2j * np.pi * np.arange(half) / m)
    blocks = a.reshape(*lead, N // m, m)
    top = blocks[..., :half]
    bot = blocks[..., half:] * w
    return np.concatenate([top + bot, top - bot], axis=-1).reshape(*lead, N)


def fft(x) -> np.ndarray:
    """Forward DFT, X[k] = sum_n x[n] exp(-2*pi*i*n*k/N), along the last axis."""
    a = np.asarray(x, dtype=np.complex128)
    nu = _check_length(a.shape[-1])
    a = a[..., bit_reverse_indices(a.shape[-1])]
    for s in range(1, nu + 1):
        a = dit_stage(a, s)
    return a


def ifft(X) -> np.ndarray:
    """Inverse DFT, x[n] = (1/N) sum_k X[k] exp(+2*pi*i*n*k/N), via conj trick."""
    X = np.asarray(X, dtype=np.complex128)
    return np.conj(fft(np.conj(X))) / X.shape[-1]


def fft2(x) -> np.ndarray:
    """2-D DFT: 1-D FFT along rows, then along columns."""
    rows = fft(np.asarray(x, dtype=np.complex128))
    return np.swapaxes(fft(np.swapaxes(rows, -1, -2)), -1, -2)


def ifft2(X) -> np.ndarray:
    cols = np.swapaxes(ifft(np.swapaxes(np.asarray(X, dtype=np.complex128), -1, -2)), -1, -2)
    return ifft(cols)


def dft_direct(x) -> np.ndarray:
    """O(N^2) matrix DFT, for checking and for the N^2 vs N log N comparison."""
    x = np.asarray(x, dtype=np.complex128)
    N = x.shape[-1]
    n = np.arange(N)
    W = np.exp(-2j * np.pi * np.outer(n, n) / N)
    return x @ W.T
