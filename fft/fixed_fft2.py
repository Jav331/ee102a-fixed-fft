"""Bit-accurate 2-D fixed-point radix-2 FFT (row-column separable).

Uses the exact same integer butterfly (`fft.fixed_fft.butterfly` and
`butterfly_bfp_stage`) along rows and then along columns:

  * fixed_fft2:     divides by 2 after every row stage and every column stage.
                    For an M x N image, forward output approximates fft2(x) / (M * N).
                    Inverse (scale=True) approximates ifft2(X).
                    Inverse (scale=False) approximates M * N * ifft2(X).
  * fixed_fft2_bfp: global 2-D Block Floating Point. At each row or column stage,
                    divides the entire 2-D array by 2 ONLY if any butterfly output
                    would overflow B bits, tracking one shared exponent `exp`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fft.fixed_fft import butterfly, butterfly_bfp_stage, twiddle_rom
from fft.float_fft import bit_reverse_indices, is_power_of_two
from fft.quant import int_range, to_float


@dataclass
class Fixed2DResult:
    """Output of fixed_fft2: B-bit 2-D integer words."""

    re: np.ndarray  # int64, shape (M, N)
    im: np.ndarray  # int64, shape (M, N)
    B: int
    overflow_count: int

    def to_complex(self) -> np.ndarray:
        """Real-valued 2-D spectrum. Forward approximates fft2(x) / (M * N)."""
        return to_float(self.re, self.B) + 1j * to_float(self.im, self.B)


@dataclass
class Bfp2DResult:
    """Output of fixed_fft2_bfp: B-bit 2-D words with one shared block exponent."""

    re: np.ndarray  # int64, shape (M, N)
    im: np.ndarray  # int64, shape (M, N)
    B: int
    exp: int
    overflow_count: int
    row_shifts: tuple = field(default=())
    col_shifts: tuple = field(default=())

    def to_dft2(self) -> np.ndarray:
        """Unscaled 2-D transform: approximates fft2(x) or (M*N)*ifft2(X)."""
        return (to_float(self.re, self.B) + 1j * to_float(self.im, self.B)) * (2.0 ** self.exp)

    def to_complex(self) -> np.ndarray:
        """Normalized 2-D transform: approximates fft2(x)/(M*N) or ifft2(X)."""
        M, N = self.re.shape
        return self.to_dft2() / (M * N)


def _check_2d(re, im, B: int, Bw: int):
    re = np.asarray(re, dtype=np.int64)
    im = np.asarray(im, dtype=np.int64)
    if re.ndim != 2 or re.shape != im.shape:
        raise ValueError("re and im must be 2-D arrays of equal shape")
    M, N = re.shape
    if not (is_power_of_two(M) and is_power_of_two(N)):
        raise ValueError(f"2-D radix-2 FFT needs power-of-two dimensions, got {re.shape}")
    if B + Bw > 62:
        raise ValueError("B + twiddle_bits must be <= 62 to stay exact in int64")
    lo, hi = int_range(B)
    if M and N and (min(int(re.min()), int(im.min())) < lo or max(int(re.max()), int(im.max())) > hi):
        raise ValueError(f"inputs must be {B}-bit words in [{lo}, {hi}]")
    return re, im


def _fft_last_axis_fixed(ar, ai, B: int, Bw: int, mode: str, scale: bool):
    """Vectorized 1-D fixed-point FFT along the last axis (bit-exact with fixed_fft)."""
    rows, N = ar.shape
    wr_rom, wi_rom = twiddle_rom(N, Bw)
    rev = bit_reverse_indices(N)
    ar, ai = ar[:, rev], ai[:, rev]
    overflow = 0
    for s in range(1, N.bit_length()):
        m = 1 << s
        h = m >> 1
        wr, wi = wr_rom[:: N // m], wi_rom[:: N // m]
        blk_r, blk_i = ar.reshape(rows, -1, m), ai.reshape(rows, -1, m)
        top_r, top_i, bot_r, bot_i, n_ovf, _ = butterfly(
            blk_r[:, :, :h], blk_i[:, :, :h], blk_r[:, :, h:], blk_i[:, :, h:],
            wr, wi, B, twiddle_bits=Bw, mode=mode, scale=scale, bypass=(np.arange(h) == 0),
        )
        overflow += n_ovf
        ar = np.concatenate([top_r, bot_r], axis=2).reshape(rows, N)
        ai = np.concatenate([top_i, bot_i], axis=2).reshape(rows, N)
    return ar, ai, overflow


def _fft_last_axis_bfp(ar, ai, B: int, Bw: int, mode: str):
    """Vectorized 1-D BFP FFT along the last axis with one shared exponent across all rows."""
    rows, N = ar.shape
    wr_rom, wi_rom = twiddle_rom(N, Bw)
    rev = bit_reverse_indices(N)
    ar, ai = ar[:, rev], ai[:, rev]
    exp, overflow, shifts = 0, 0, []
    for s in range(1, N.bit_length()):
        m = 1 << s
        wr, wi = wr_rom[:: N // m], wi_rom[:: N // m]
        blk_r, blk_i = ar.reshape(rows, -1, m), ai.reshape(rows, -1, m)
        top_r, top_i, bot_r, bot_i, sh, n_ovf, _ = butterfly_bfp_stage(
            blk_r, blk_i, wr, wi, B, twiddle_bits=Bw, mode=mode
        )
        exp += sh
        overflow += n_ovf
        shifts.append(sh)
        ar = np.concatenate([top_r, bot_r], axis=2).reshape(rows, N)
        ai = np.concatenate([top_i, bot_i], axis=2).reshape(rows, N)
    return ar, ai, exp, overflow, tuple(shifts)


def fixed_fft2(
    re,
    im,
    B: int,
    *,
    twiddle_bits: int | None = None,
    mode: str = "round",
    inverse: bool = False,
    scale: bool = True,
) -> Fixed2DResult:
    """M x N fixed-point 2-D FFT with per-stage divide-by-2 (rows, then columns)."""
    Bw = twiddle_bits or B
    re, im = _check_2d(re, im, B, Bw)
    if inverse:
        re, im = im, re

    # Row pass
    ar, ai, ovf_r = _fft_last_axis_fixed(re, im, B, Bw, mode, scale)
    # Column pass (transpose, run along last axis, transpose back)
    ar, ai, ovf_c = _fft_last_axis_fixed(ar.T.copy(), ai.T.copy(), B, Bw, mode, scale)
    ar, ai = ar.T, ai.T

    if inverse:
        ar, ai = ai, ar
    return Fixed2DResult(ar, ai, B, ovf_r + ovf_c)


def fixed_fft2_bfp(
    re,
    im,
    B: int,
    *,
    twiddle_bits: int | None = None,
    mode: str = "round",
    inverse: bool = False,
) -> Bfp2DResult:
    """M x N Block Floating Point 2-D FFT with one global exponent across all stages."""
    Bw = twiddle_bits or B
    re, im = _check_2d(re, im, B, Bw)
    if inverse:
        re, im = im, re

    ar, ai, exp_r, ovf_r, sh_r = _fft_last_axis_bfp(re, im, B, Bw, mode)
    ar, ai, exp_c, ovf_c, sh_c = _fft_last_axis_bfp(ar.T.copy(), ai.T.copy(), B, Bw, mode)
    ar, ai = ar.T, ai.T

    if inverse:
        ar, ai = ai, ar
    return Bfp2DResult(ar, ai, B, exp_r + exp_c, ovf_r + ovf_c, sh_r, sh_c)
