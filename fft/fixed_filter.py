"""Fixed-point frequency-domain filtering built on fixed_fft.

Convolution theorem: y = x (*) h  <=>  Y[k] = X[k] H[k]. In hardware:

    x block --fixed_fft (scaled, = DFT/N)--> X~ --(x H, B-bit multiply)--> Y~
        --fixed_fft inverse, unscaled (= N * IDFT)--> y block

and since N * IDFT(DFT(x)/N * H) = IDFT(DFT(x) H), the output comes out in the
same Q1 units as the input. Blocks are joined by overlap-add (block length
L = N - M + 1 for an M-tap filter), with saturating integer adds.

The frequency response H is stored as a table of B-bit words, like the
twiddle ROM, so it must satisfy max|H[k]| < 1 (scale the filter if needed).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fft.fixed_fft import fixed_fft
from fft.float_fft import fft, ifft
from fft.quant import quantize_complex, round_shift, saturate, to_float


@dataclass
class FilterResult:
    y: np.ndarray  # real output, float view of the B-bit words
    B: int
    overflow_count: int


def complex_multiply(ar, ai, br, bi, B: int, mode: str = "round"):
    """(a * b) for B-bit Q1.(B-1) words, full-precision product then one rounding per part."""
    pr = round_shift(ar * br - ai * bi, B - 1, mode)
    pi = round_shift(ar * bi + ai * br, B - 1, mode)
    pr, n_r = saturate(pr, B)
    pi, n_i = saturate(pi, B)
    return pr, pi, n_r + n_i


def response_rom(H, B: int):
    """Quantize a frequency response to B-bit words. Requires max|H| < 1."""
    H = np.asarray(H, dtype=complex)
    if np.max(np.abs(H)) >= 1.0:
        raise ValueError("max |H| must be < 1 to fit Q1.(B-1); scale the filter")
    return quantize_complex(H, B)[:2]


def scale_filter(h, N: int, headroom: float = 0.999) -> np.ndarray:
    """Scale FIR taps h so that max_k |DFT_N(h)[k]| = headroom (< 1)."""
    h = np.asarray(h, dtype=float)
    H = fft(np.concatenate([h, np.zeros(N - len(h))]))
    return h * (headroom / np.max(np.abs(H)))


def fixed_fast_convolve(x, h, B: int, N: int, mode: str = "round") -> FilterResult:
    """Linear convolution x * h (full length) by fixed-point overlap-add with N-point FFTs.

    x: real input in full-scale units (|x| < 1). h: real FIR taps with
    max|DFT_N(h)| < 1 (see scale_filter). Input samples and H are quantized
    to B bits here.
    """
    x = np.asarray(x, dtype=float)
    M = len(h)
    L = N - M + 1
    if L < 1:
        raise ValueError(f"FFT size N={N} too small for a {M}-tap filter")
    Hr, Hi = response_rom(fft(np.concatenate([h, np.zeros(N - M)])), B)
    xq, _, overflow = quantize_complex(x, B)
    acc = np.zeros(len(x) + N, dtype=np.int64)
    zeros = np.zeros(N, dtype=np.int64)
    for start in range(0, len(x), L):
        blk = np.zeros(N, dtype=np.int64)
        seg = xq[start:start + L]
        blk[:len(seg)] = seg
        X = fixed_fft(blk, zeros, B, mode=mode)
        Yr, Yi, n_mul = complex_multiply(X.re, X.im, Hr, Hi, B, mode)
        y = fixed_fft(Yr, Yi, B, mode=mode, inverse=True, scale=False)
        acc[start:start + N] += y.re  # the imaginary part is noise only; a real output ignores it
        overflow += X.overflow_count + n_mul + y.overflow_count
    out, n_ola = saturate(acc[: len(x) + M - 1], B)
    return FilterResult(to_float(out, B), B, overflow + n_ola)


def float_fast_convolve(x, h, N: int) -> np.ndarray:
    """Same overlap-add structure in float64 (the convolution theorem, without quantization)."""
    x = np.asarray(x, dtype=float)
    M = len(h)
    L = N - M + 1
    H = fft(np.concatenate([h, np.zeros(N - M)]))
    out = np.zeros(len(x) + N)
    for start in range(0, len(x), L):
        blk = np.zeros(N)
        seg = x[start:start + L]
        blk[:len(seg)] = seg
        out[start:start + N] += ifft(fft(blk) * H).real
    return out[: len(x) + M - 1]


def fixed_spectral_mask(x, keep, B: int, mode: str = "round") -> FilterResult:
    """One big FFT, zero the bins where keep is False, inverse FFT (the HW7 approach).

    len(x) must be a power of two. Zeroing a bin is exact in fixed point, so
    the only arithmetic noise comes from the two transforms.
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    re, _, overflow = quantize_complex(x, B)
    X = fixed_fft(re, np.zeros(N, dtype=np.int64), B, mode=mode)
    keep = np.asarray(keep, dtype=bool)
    y = fixed_fft(np.where(keep, X.re, 0), np.where(keep, X.im, 0), B, mode=mode,
                  inverse=True, scale=False)
    return FilterResult(to_float(y.re, B), B, overflow + X.overflow_count + y.overflow_count)


def band_mask(N: int, fs: float, centers_hz, half_width_hz: float) -> np.ndarray:
    """Boolean mask passing +/-half_width around each center, at positive AND negative frequencies."""
    f = np.fft.fftfreq(N, d=1.0 / fs)
    keep = np.zeros(N, dtype=bool)
    for fc in centers_hz:
        keep |= np.abs(np.abs(f) - fc) <= half_width_hz
    return keep
