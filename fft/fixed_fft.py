"""Bit-accurate fixed-point radix-2 DIT FFT.

Hardware model:
  * data words: B-bit Q1.(B-1) integers, real and imaginary parts held separately
  * twiddles: a precomputed integer table (a ROM) of Bw-bit Q1.(Bw-1) words,
    W_N^k = exp(-2*pi*i*k/N) for k = 0..N/2-1, rounded to nearest. Bw defaults to B.
  * butterfly: full-precision integer product, then one rounding back to B bits
  * scaling: divide by 2 after every stage, so the forward output is DFT{x}/N
  * overflow: saturate and add up the overflow count

Design decisions (analysis/theory.py models exactly these):
  1. W^0 = 1 is not representable in Q1.(Bw-1); its ROM entry saturates to
     1 - LSB. The datapath never uses that entry: the j = 0 butterfly bypasses
     the multiplier (top +/- bot), as multiplier-less trivial butterflies do in
     real hardware. W = -j is exact in the ROM (0, -1), so its product is exact
     without any special case.
  2. One rounding point per output value. With f = Bw - 1 twiddle fraction bits:
         top' = round((top * 2^f + bot * W) / 2^(f+1))
         bot' = round((top * 2^f - bot * W) / 2^(f+1))
     The full-precision sum is formed first, and one shift drops both the
     product's extra fraction bits and the halving bit.
  3. "round" is round-half-up (see fft/quant.py). In the trivial butterflies
     (W = 1 or -j) the dropped bits are just the halving bit, so a tie occurs
     about half the time and always rounds up, which is a small bias.
  4. The inverse uses the swap trick, IDFT(X) = swap(DFT(swap(X))) / N with
     swap(a + jb) = b + ja. Swapping is free in hardware and needs no
     negation, which would overflow on -1 -> +1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fft.float_fft import bit_reverse_indices, is_power_of_two
from fft.quant import int_range, quantize, round_shift, saturate, to_float


@dataclass
class FixedResult:
    """Output of fixed_fft: B-bit integer words in natural (not bit-reversed) order."""

    re: np.ndarray  # int64
    im: np.ndarray  # int64
    B: int
    overflow_count: int
    # Per stage: fraction of the 2N real outputs whose requantization was exact
    # (all dropped bits zero, so the rounding error was 0). Diagnostic only.
    stage_exact: tuple = field(default=())

    def to_complex(self) -> np.ndarray:
        """Real-valued spectrum. For the forward transform this approximates fft(x)/N."""
        return to_float(self.re, self.B) + 1j * to_float(self.im, self.B)


@dataclass
class BfpResult:
    """Output of fixed_fft_bfp: B-bit words paired with a shared block exponent.

    The unscaled transform value is (re + j*im) * 2^-(B-1) * 2^exp.
    """

    re: np.ndarray  # int64
    im: np.ndarray  # int64
    B: int
    exp: int
    overflow_count: int
    stage_shifts: tuple = field(default=())
    stage_exact: tuple = field(default=())

    def to_dft(self) -> np.ndarray:
        """Unscaled transform: approximates fft(x) for forward, N*ifft(X) for inverse."""
        return (to_float(self.re, self.B) + 1j * to_float(self.im, self.B)) * (2.0 ** self.exp)

    def to_complex(self) -> np.ndarray:
        """Normalized transform: approximates fft(x)/N for forward, ifft(X) for inverse."""
        return self.to_dft() / self.re.shape[-1]


def twiddle_rom(N: int, Bw: int, mode: str = "round") -> tuple[np.ndarray, np.ndarray]:
    """Quantized twiddle table for an N-point FFT.

    Returns (wr, wi): int64 arrays of length N/2 holding the Bw-bit Q1.(Bw-1)
    words for cos(2*pi*k/N) and -sin(2*pi*k/N). Entry 0 (W^0 = 1) saturates to
    1 - LSB; fixed_fft never reads it.
    """
    k = np.arange(N // 2)
    wr, _ = quantize(np.cos(2 * np.pi * k / N), Bw, mode)
    wi, _ = quantize(-np.sin(2 * np.pi * k / N), Bw, mode)
    return wr, wi


def butterfly(tr, ti, br, bi, wr, wi, B: int, *, twiddle_bits: int | None = None,
              mode: str = "round", scale: bool = True, bypass=False):
    """One radix-2 DIT butterfly on integer words (scalars or broadcastable arrays).

    top = R[(t*2^f + W*b) / 2^(f+1)],  bot = R[(t*2^f - W*b) / 2^(f+1)],  f = Bw - 1
    (shift f instead of f+1 when scale=False). bypass=True skips the multiplier
    (W = 1). This is the reference the RTL must match bit for bit.

    Returns (top_re, top_im, bot_re, bot_im, n_overflow, n_exact), where n_exact
    counts the outputs whose dropped bits were all zero.
    """
    Bw = twiddle_bits or B
    f = Bw - 1
    shift = f + 1 if scale else f
    mask = (1 << shift) - 1
    tr, ti, br, bi = (np.asarray(v, dtype=np.int64) for v in (tr, ti, br, bi))
    wr, wi = np.asarray(wr, dtype=np.int64), np.asarray(wi, dtype=np.int64)
    pr = np.where(bypass, br << f, br * wr - bi * wi)  # full-precision product, scale 2^f
    pi = np.where(bypass, bi << f, br * wi + bi * wr)
    tr, ti = tr << f, ti << f
    outs, overflow, exact = [], 0, 0
    for v in (tr + pr, ti + pi, tr - pr, ti - pi):
        exact += int(np.count_nonzero((v & mask) == 0))
        q, n = saturate(round_shift(v, shift, mode), B)
        overflow += n
        outs.append(q)
    return (*outs, overflow, exact)


def fixed_fft(
    re,
    im,
    B: int,
    *,
    twiddle_bits: int | None = None,
    mode: str = "round",
    inverse: bool = False,
    scale: bool = True,
) -> FixedResult:
    """N-point fixed-point FFT of B-bit integer words (natural order).

    re, im: int64 arrays of length N (a power of two), already quantized to B
    bits, e.g. with quant.quantize_complex. twiddle_bits: ROM word length,
    default B. mode: "round" or "truncate". inverse=True computes the IDFT.
    scale=False drops the per-stage /2, for an inverse transform whose output
    is known to fit; overflows then saturate and are counted.

    Forward:                 result.to_complex() ~= np.fft.fft(x) / N
    Inverse:                 result.to_complex() ~= np.fft.ifft(X)
    Inverse, scale=False:    result.to_complex() ~= np.fft.ifft(X) * N
    """
    re = np.asarray(re, dtype=np.int64)
    im = np.asarray(im, dtype=np.int64)
    if re.ndim != 1 or re.shape != im.shape:
        raise ValueError("re and im must be 1-D arrays of equal length")
    N = re.shape[0]
    if not is_power_of_two(N):
        raise ValueError(f"radix-2 FFT needs a power-of-two length, got {N}")
    Bw = twiddle_bits or B
    if B + Bw > 62:
        raise ValueError("B + twiddle_bits must be <= 62 to stay exact in int64")
    lo, hi = int_range(B)
    if N and (min(re.min(), im.min()) < lo or max(re.max(), im.max()) > hi):
        raise ValueError(f"inputs must be {B}-bit words in [{lo}, {hi}]")

    if inverse:
        re, im = im, re
    wr_rom, wi_rom = twiddle_rom(N, Bw)

    rev = bit_reverse_indices(N)
    ar, ai = re[rev], im[rev]
    overflow, exact = 0, []
    for s in range(1, N.bit_length()):  # log2(N) stages
        m = 1 << s
        h = m >> 1
        wr, wi = wr_rom[:: N // m], wi_rom[:: N // m]  # W_m^j = W_N^(j*N/m), j = 0..h-1
        blk_r, blk_i = ar.reshape(-1, m), ai.reshape(-1, m)
        top_r, top_i, bot_r, bot_i, n_ovf, n_exact = butterfly(
            blk_r[:, :h], blk_i[:, :h], blk_r[:, h:], blk_i[:, h:], wr, wi, B,
            twiddle_bits=Bw, mode=mode, scale=scale, bypass=np.arange(h) == 0)  # j = 0: W = 1
        overflow += n_ovf
        exact.append(n_exact / (2 * N))
        ar = np.concatenate([top_r, bot_r], axis=1).reshape(N)
        ai = np.concatenate([top_i, bot_i], axis=1).reshape(N)

    if inverse:
        ar, ai = ai, ar
    return FixedResult(ar, ai, B, overflow, tuple(exact))


def butterfly_bfp_stage(blk_r, blk_i, wr, wi, B: int, *, twiddle_bits: int | None = None,
                        mode: str = "round"):
    """One radix-2 DIT stage with conditional Block Floating Point (BFP) scaling.

    Computes full-precision unscaled butterfly outputs first. If every output
    fits in B-bit Q1.(B-1) after shifting off the twiddle fraction bits f = Bw-1,
    no divide-by-2 is applied (shifted = 0). Otherwise the entire stage divides
    by 2 (shift = f + 1, shifted = 1) and saturates if needed.

    Works on 2-D arrays (n_blocks, m) or batched arrays (..., n_blocks, m).
    Returns (top_r, top_i, bot_r, bot_i, shifted, n_overflow, n_exact).
    """
    Bw = twiddle_bits or B
    f = Bw - 1
    lo, hi = int_range(B)
    h = blk_r.shape[-1] >> 1
    tr = blk_r[..., :h].astype(np.int64)
    ti = blk_i[..., :h].astype(np.int64)
    br = blk_r[..., h:].astype(np.int64)
    bi = blk_i[..., h:].astype(np.int64)
    bypass = np.arange(h) == 0

    pr = np.where(bypass, br << f, br * wr - bi * wi)
    pi = np.where(bypass, bi << f, br * wi + bi * wr)
    tr_s, ti_s = tr << f, ti << f
    raw = (tr_s + pr, ti_s + pi, tr_s - pr, ti_s - pi)

    unscaled = [round_shift(v, f, mode) for v in raw]
    need_scale = any(int(q.min()) < lo or int(q.max()) > hi for q in unscaled)
    if need_scale:
        shift = f + 1
        mask = (1 << shift) - 1
        outs, overflow, exact = [], 0, 0
        for v in raw:
            exact += int(np.count_nonzero((v & mask) == 0))
            q, n = saturate(round_shift(v, shift, mode), B)
            overflow += n
            outs.append(q)
        return (*outs, 1, overflow, exact)

    mask = (1 << f) - 1
    exact = sum(int(np.count_nonzero((v & mask) == 0)) for v in raw)
    return (*unscaled, 0, 0, exact)


def fixed_fft_bfp(
    re,
    im,
    B: int,
    *,
    twiddle_bits: int | None = None,
    mode: str = "round",
    inverse: bool = False,
) -> BfpResult:
    """N-point Block Floating Point (BFP) fixed-point radix-2 DIT FFT.

    Divides a stage by 2 ONLY when at least one butterfly output would overflow
    B bits, tracking the total number of right shifts in `result.exp`.
    """
    re = np.asarray(re, dtype=np.int64)
    im = np.asarray(im, dtype=np.int64)
    if re.ndim != 1 or re.shape != im.shape:
        raise ValueError("re and im must be 1-D arrays of equal length")
    N = re.shape[0]
    if not is_power_of_two(N):
        raise ValueError(f"radix-2 FFT needs a power-of-two length, got {N}")
    Bw = twiddle_bits or B
    if B + Bw > 62:
        raise ValueError("B + twiddle_bits must be <= 62 to stay exact in int64")
    lo, hi = int_range(B)
    if N and (min(int(re.min()), int(im.min())) < lo or max(int(re.max()), int(im.max())) > hi):
        raise ValueError(f"inputs must be {B}-bit words in [{lo}, {hi}]")

    if inverse:
        re, im = im, re
    wr_rom, wi_rom = twiddle_rom(N, Bw)

    rev = bit_reverse_indices(N)
    ar, ai = re[rev], im[rev]
    exp, overflow, shifts, exact = 0, 0, [], []
    for s in range(1, N.bit_length()):
        m = 1 << s
        wr, wi = wr_rom[:: N // m], wi_rom[:: N // m]
        blk_r, blk_i = ar.reshape(-1, m), ai.reshape(-1, m)
        top_r, top_i, bot_r, bot_i, sh, n_ovf, n_exact = butterfly_bfp_stage(
            blk_r, blk_i, wr, wi, B, twiddle_bits=Bw, mode=mode
        )
        exp += sh
        overflow += n_ovf
        shifts.append(sh)
        exact.append(n_exact / (2 * N))
        ar = np.concatenate([top_r, bot_r], axis=1).reshape(N)
        ai = np.concatenate([top_i, bot_i], axis=1).reshape(N)

    if inverse:
        ar, ai = ai, ar
    return BfpResult(ar, ai, B, exp, overflow, tuple(shifts), tuple(exact))
