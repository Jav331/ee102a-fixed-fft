"""Fixed-point quantization primitives.

Number format: signed two's-complement Q1.(B-1).
  A B-bit word is an integer q in [-2**(B-1), 2**(B-1) - 1].
  Its real value is q / 2**(B-1), so the representable range is
  [-1, 1 - 2**-(B-1)] with one LSB = 2**-(B-1).
  Note that +1.0 is NOT representable (it matters for the twiddle W^0 = 1).

Integer arrays are numpy int64 throughout. A product of two B-bit words needs
about 2B bits, and a butterfly adds one more, so int64 is exact for B <= 30.

Rounding modes (shared by quantize and round_shift):
  "round"     round to nearest, ties toward +infinity ("round half up"): add
              half an LSB, then drop the low bits. It is the cheapest hardware
              rounding (one adder), but ties always go up, so it is biased
              when ties are common. In this FFT, ties are common in the
              trivial butterflies, where the only dropped bit is the halving
              bit. analysis/theory.py accounts for that bias.
  "round_even" round to nearest, ties to even (convergent rounding). Eliminates
              the +Delta/4 tie bias in trivial butterflies (E[e] = 0), shifting
              tie energy from coherent bias into zero-mean variance.
  "truncate"  drop the low bits in two's complement, i.e. floor (toward
              -infinity). That is what hardware does when it simply discards
              LSBs. It is NOT np.trunc (toward zero).

Overflow handling: saturate to the nearest representable value and count how
many values had to be clipped. With per-stage scaling the FFT sees zero
overflows.
"""

from __future__ import annotations

import numpy as np

MODES = ("round", "round_even", "truncate")


def _check_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def int_range(B: int) -> tuple[int, int]:
    """(min, max) integer held by a B-bit signed word."""
    return -(1 << (B - 1)), (1 << (B - 1)) - 1


def lsb(B: int) -> float:
    """Value of one least-significant bit in Q1.(B-1)."""
    return 2.0 ** -(B - 1)


def to_float(q, B: int) -> np.ndarray:
    """Real value of B-bit Q1.(B-1) words."""
    return np.asarray(q, dtype=np.float64) * lsb(B)


def saturate(v, B: int) -> tuple[np.ndarray, int]:
    """Clip integers to the B-bit range.

    Returns (clipped int64 array, number of entries that were out of range).
    """
    v = np.asarray(v, dtype=np.int64)
    lo, hi = int_range(B)
    n_over = int(np.count_nonzero((v < lo) | (v > hi)))
    return np.clip(v, lo, hi), n_over


def quantize(x, B: int, mode: str = "round") -> tuple[np.ndarray, int]:
    """Real-valued array -> B-bit Q1.(B-1) integer words (int64), saturating.

    Returns (q, n_overflow). Complex inputs are rejected: quantize the real and
    imaginary parts separately.
    """
    _check_mode(mode)
    x = np.asarray(x)
    if np.iscomplexobj(x):
        raise TypeError("quantize takes real values; quantize .real and .imag separately")
    v = x.astype(np.float64) * 2.0 ** (B - 1)
    if mode == "round":
        q = np.floor(v + 0.5)
    elif mode == "round_even":
        q = np.rint(v)
    else:
        q = np.floor(v)
    lo, hi = int_range(B)
    n_over = int(np.count_nonzero((q < lo) | (q > hi)))  # count in float, before the int cast
    return np.clip(q, lo, hi).astype(np.int64), n_over


def quantize_complex(x, B: int, mode: str = "round") -> tuple[np.ndarray, np.ndarray, int]:
    """Complex (or real) array -> (re, im, n_overflow) B-bit words."""
    x = np.asarray(x)
    re, n_re = quantize(np.real(x), B, mode)
    im, n_im = quantize(np.imag(x), B, mode)
    return re, im, n_re + n_im


def round_shift(v, shift: int, mode: str = "round") -> np.ndarray:
    """Divide int64 array v by 2**shift, rounding per `mode`. shift >= 0.

    This is the requantization step in the butterfly: a wide full-precision
    result is shifted back down to B bits. It does not saturate; call
    saturate() on the result.
    """
    _check_mode(mode)
    if shift < 0:
        raise ValueError("shift must be >= 0")
    v = np.asarray(v, dtype=np.int64)
    if shift == 0:
        return v.copy()
    if mode == "round":
        return (v + (1 << (shift - 1))) >> shift
    if mode == "round_even":
        q = v >> shift
        half = 1 << (shift - 1)
        rem = v & ((1 << shift) - 1)
        inc = (rem > half) | ((rem == half) & ((q & 1) != 0))
        return q + inc.astype(np.int64)
    return v >> shift  # numpy >> on signed ints is arithmetic: floor division
