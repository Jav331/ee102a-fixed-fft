"""Predicted SNR of the fixed-point FFT against word length B and size N.

This models the exact datapath in fft/fixed_fft.py. The derivation is in
report/ (Section 3); in short:

Setup. nu = log2(N) stages. Data LSB D = 2^-(B-1); twiddle LSB Dw = 2^-(Bw-1).
Every butterfly output value (real and imaginary parts separately) is rounded
once, after (top +/- W*bot)/2 has been formed at full precision.

1. Error of one rounding. If a rounding drops S low bits that are uniformly
   random, its error e (in units of D) takes values on a grid of 2^-S and has
       mean  = +2^-(S+1)              (round half up)
             = -(1/2 - 2^-(S+1))      (truncate, i.e. floor)
       var   = (1 - 4^-S) / 12        (both modes)
   * Non-trivial twiddles: the product carries Bw - 1 extra fraction bits, so
     S = Bw. Then var ~ D^2/12, mean ~ 0 for round and ~ -D/2 for truncate.
   * Trivial twiddles (W = 1, bypassed; W = -j, exact): the sum is an exact
     integer and only the halving bit is dropped, so S = 1. Then var = D^2/16
     and the mean is +-D/4: a tie about half the time.
   In stage s (block size m = 2^s) the trivial butterflies are j = 0 and
   j = m/4, so the trivial fraction is tau_s = min(1, 2^(2-s)): all of
   stages 1 and 2, and a shrinking share after that.

2. Propagation of the random part. Noise added at stage s passes through the
   remaining nu - s stages. Each one forms (a +/- W b)/2 from two independent
   noisy inputs, so the noise power goes (s2 + s2)/4 = s2/2 per stage. Summed
   over all N output bins:
       E_rand = N * sum_s 2 * var_s * 2^-(nu - s)       (2 = real + imag)
   With var_s = D^2/12 everywhere this is O&S's result, N * (D^2/3) * (1 - 1/N),
   so the error grows in proportion to N.

3. Propagation of the mean (bias). The mean error is deterministic and the
   same in every block of a stage, so it adds coherently. By superposition,
   the expected output error is the sum over stages of that stage's mean
   pattern pushed through the remaining (exact) stages. Its energy E_bias is
   computed that way, once per (N, mode, Bw), in units of D^2. For
   truncation this term dominates.

4. Twiddle quantization. A non-trivial butterfly multiplies by W + eps,
   where eps is the ROM's (known, deterministic) rounding error, about Dw^2/6
   in mean square. That is a signal-proportional error: at stage s it adds
   variance |eps|^2 P_(s-1) / 4 per output, with P_(s-1) = P_x 2^-(s-1) the
   signal power reaching stage s. It then propagates like (2). In total:
       E_tw = P_x / 2 * sum_s (1 - tau_s) * mean_j |eps_j|^2
   using the actual ROM. It is tiny when Bw = B, and it matters only for a
   short twiddle ROM.

Signal. By Parseval, sum_k |X[k]/N|^2 = (1/N) sum_n |x[n]|^2 = P_x, the mean
input power. So
       SNR = P_x / (E_rand + E_bias + E_tw)
This is the SNR against the float FFT of the same quantized input
(metrics.snr_db over all bins, the sweep's snr_arith_db).

Assumption: butterfly inputs are "busy", so the dropped bits look uniformly
random and independent from one output to the next, as in O&S. Wideband
signals (white noise) satisfy this. Sparse signals (a pure tone) break it:
many intermediate values are exactly zero and round with no error, so the
measured SNR beats this prediction (see FixedResult.stage_exact).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from fft.fixed_fft import twiddle_rom
from fft.float_fft import dit_stage
from fft.quant import to_float


def ideal_quantization_snr_db(B) -> np.ndarray:
    """Quantizing a full-scale sinusoid to B bits: 6.02 B + 1.76 dB."""
    return 6.02 * np.asarray(B, dtype=float) + 1.76


def rounding_mean(S: int, mode: str) -> float:
    """Mean error (in LSBs) of a rounding that drops S uniformly random bits."""
    if S == 0:
        return 0.0
    if mode == "round":
        return 2.0 ** -(S + 1)
    if mode == "round_even":
        return 0.0
    if mode == "truncate":
        return -(0.5 - 2.0 ** -(S + 1))
    raise ValueError(f"unknown mode {mode!r}")


def rounding_var(S: int, mode: str = "round") -> float:
    """Variance (in LSB^2) of a rounding that drops S uniformly random bits."""
    if S == 0:
        return 0.0
    if mode == "round_even":
        # Convergent rounding moves tie bias into zero-mean variance: E[e^2] = Var_round + mu_round^2
        return (1.0 + 2.0 * 4.0 ** -S) / 12.0
    if mode in ("round", "truncate"):
        return (1.0 - 4.0 ** -S) / 12.0
    raise ValueError(f"unknown mode {mode!r}")


def trivial_fraction(s: int) -> float:
    """Share of stage-s butterflies whose twiddle is 1 or -j (no product rounding)."""
    return min(1.0, 2.0 ** (2 - s))


def random_noise_energy(N: int, Bw: int, mode: str = "round") -> float:
    """E_rand / D^2: zero-mean rounding noise summed over all N output bins."""
    nu = N.bit_length() - 1
    total = 0.0
    for s in range(1, nu + 1):
        tau = trivial_fraction(s)
        var_s = tau * rounding_var(1, mode) + (1 - tau) * rounding_var(Bw, mode)
        total += 2 * var_s * 2.0 ** -(nu - s)
    return N * total


@lru_cache(maxsize=None)
def bias_vector(N: int, mode: str, Bw: int, shifts: tuple[int, ...] | None = None) -> np.ndarray:
    """Expected output error vector (in LSB units) by superposition through exact later stages."""
    nu = N.bit_length() - 1
    if shifts is None:
        shifts = (1,) * nu
    out = np.zeros(N, dtype=complex)
    if mode == "round_even":
        return out
    for s in range(1, nu + 1):
        d_s = shifts[s - 1]
        S_triv = 1 if d_s else 0
        S_nt = Bw if d_s else Bw - 1
        mu_triv, mu_nt = rounding_mean(S_triv, mode), rounding_mean(S_nt, mode)
        m, h = 1 << s, 1 << (s - 1)
        trivial = np.zeros(h, dtype=bool)
        trivial[0] = True
        if h >= 2:
            trivial[h // 2] = True
        mu_j = np.where(trivial, mu_triv, mu_nt) * (1 + 1j)  # same mean on real and imag
        a = np.tile(np.concatenate([mu_j, mu_j]), N // m)  # top and bottom outputs of every block
        for later in range(s + 1, nu + 1):
            a = dit_stage(a, later) / (2 if shifts[later - 1] else 1)
        out += a
    return out


@lru_cache(maxsize=None)
def bias_energy(N: int, mode: str, Bw: int) -> float:
    """E_bias / D^2: energy of the expected (mean) output error, by superposition."""
    out = bias_vector(N, mode, Bw)
    return float(np.sum(np.abs(out) ** 2))


@lru_cache(maxsize=None)
def _twiddle_error_sum(N: int, Bw: int) -> float:
    """sum over stages of (1 - tau_s) * mean |W_rom - W|^2 over that stage's non-trivial twiddles.

    The ROM error is deterministic and known, so the exact table is used
    rather than the average Dw^2/6. A given table can do noticeably better
    or worse than average when Bw is small.
    """
    nu = N.bit_length() - 1
    wr, wi = twiddle_rom(N, Bw)
    k = np.arange(N // 2)
    eps2 = np.abs(to_float(wr, Bw) + 1j * to_float(wi, Bw) - np.exp(-2j * np.pi * k / N)) ** 2
    total = 0.0
    for s in range(3, nu + 1):  # stages 1-2 are all trivial
        m, h = 1 << s, 1 << (s - 1)
        j = np.arange(h)
        nontrivial = (j != 0) & (j != h // 2)
        total += (1 - trivial_fraction(s)) * eps2[j[nontrivial] * (N // m)].mean()
    return float(total)


def twiddle_noise_energy(N: int, Bw: int, signal_power: float) -> float:
    """E_tw (absolute units): error from quantized twiddles, proportional to signal power."""
    return signal_power / 2 * _twiddle_error_sum(N, Bw)


def _snr_scalar(B: int, N: int, signal_power: float, mode: str, twiddle_bits) -> float:
    Bw = int(twiddle_bits or B)
    D2 = (2.0 ** -(B - 1)) ** 2
    err = D2 * (random_noise_energy(N, Bw, mode) + bias_energy(N, mode, Bw))
    err += twiddle_noise_energy(N, Bw, signal_power)
    return 10 * np.log10(signal_power / err)


def fft_output_snr_db(B, N, signal_power: float, mode: str = "round",
                      twiddle_bits=None) -> np.ndarray:
    """Predicted output SNR (dB) of fixed_fft against the float FFT of the same quantized input.

    B, N: word length and FFT size (scalars or broadcastable arrays).
    signal_power: mean |x[n]|^2 of the input in full-scale units.
    mode: "round" or "truncate". twiddle_bits: ROM width, default B.
    """
    B_arr, N_arr = np.broadcast_arrays(np.asarray(B), np.asarray(N))
    out = np.array([_snr_scalar(int(b), int(n), signal_power, mode, twiddle_bits)
                    for b, n in zip(B_arr.ravel(), N_arr.ravel())])
    return out.reshape(B_arr.shape) if B_arr.shape else float(out[0])


def oppenheim_schafer_snr_db(B, N, signal_power: float) -> np.ndarray:
    """Textbook model for comparison: every rounding uniform with var D^2/12, no bias."""
    B, N = np.asarray(B, dtype=float), np.asarray(N, dtype=float)
    D2 = 4.0 ** -(B - 1)
    return 10 * np.log10(signal_power / (N * D2 / 3 * (1 - 1 / N)))


def active_fraction(support, s: int) -> float:
    """Share of DIT stage-s blocks that see at least one nonzero input.

    A stage-s block (size m = 2^s) transforms the inputs congruent mod N/m.
    If none of those is in `support`, all its outputs are exactly zero, so
    they round with no error. Busy inputs give 1; sparse spectra give less.
    """
    support = np.asarray(support, dtype=bool)
    m = 1 << s
    return float(support.reshape(m, len(support) // m).any(axis=0).mean())


def bfp_random_noise_energy(N: int, Bw: int, shifts: tuple[int, ...], mode: str = "round") -> float:
    """E_rand / D^2 for a 1-D BFP FFT with shift schedule `shifts` (in Q1 output units)."""
    nu = N.bit_length() - 1
    if len(shifts) != nu:
        raise ValueError(f"shifts must have length log2(N)={nu}, got {len(shifts)}")
    total = 0.0
    for s in range(1, nu + 1):
        d_s = shifts[s - 1]
        tau = trivial_fraction(s)
        S_triv = 1 if d_s else 0
        S_nt = Bw if d_s else Bw - 1
        var_s = tau * rounding_var(S_triv, mode) + (1 - tau) * rounding_var(S_nt, mode)
        rem_shifts = sum(shifts[s:])
        gain = 2.0 ** ((nu - s) - 2 * rem_shifts)
        total += 2 * var_s * gain
    return N * total


def bfp_output_snr_db(B: int, N: int, signal_power: float, shifts: tuple[int, ...],
                      mode: str = "round", twiddle_bits: int | None = None) -> float:
    """Predicted output SNR (dB) of fixed_fft_bfp given its per-stage shift schedule.

    Reduces identically to fft_output_snr_db when shifts = (1, 1, ..., 1).
    """
    shifts = tuple(int(s) for s in shifts)
    Bw = int(twiddle_bits or B)
    nu = N.bit_length() - 1
    K = sum(shifts)
    D2 = (2.0 ** -(B - 1)) ** 2
    sig_q1 = signal_power * (2.0 ** (2 * nu - 2 * K))
    e_rand = bfp_random_noise_energy(N, Bw, shifts, mode)
    e_bias = float(np.sum(np.abs(bias_vector(N, mode, Bw, shifts)) ** 2))
    e_tw = 0.5 * _twiddle_error_sum(N, Bw) * sig_q1
    return float(10 * np.log10(sig_q1 / (D2 * (e_rand + e_bias) + e_tw)))


def fft2_bfp_output_snr_db(B: int, N: int, signal_power: float,
                           row_shifts: tuple[int, ...] | None = None,
                           col_shifts: tuple[int, ...] | None = None,
                           mode: str = "round", twiddle_bits: int | None = None) -> float:
    """Predicted output SNR (dB) of an N x N 2-D fixed-point FFT (fixed scaling or BFP).

    When row_shifts and col_shifts are omitted, defaults to fixed per-stage
    scaling (all 1s), where SNR ~= 6.02(B-1) + 10*log10(3*P) - 20*log10(N) dB
    (double the 1-D penalty in N: 1 full bit lost per doubling of N).
    """
    nu = N.bit_length() - 1
    row_shifts = tuple(int(s) for s in (row_shifts if row_shifts is not None else (1,) * nu))
    col_shifts = tuple(int(s) for s in (col_shifts if col_shifts is not None else (1,) * nu))
    Bw = int(twiddle_bits or B)
    Kr, Kc = sum(row_shifts), sum(col_shifts)
    D2 = (2.0 ** -(B - 1)) ** 2

    # Output signal energy in Q1 units: N^4 * P * 2^(-2*(Kr + Kc))
    sig_q1 = signal_power * (2.0 ** (4 * nu - 2 * (Kr + Kc)))

    # Zero-mean random noise energy in D^2 units:
    # Row pass adds N * E_r; column pass scales it by 2^(nu - 2*Kc) = N * 2^(-2*Kc).
    # Column pass adds N * E_c directly.
    e_row = bfp_random_noise_energy(N, Bw, row_shifts, mode)
    e_col = bfp_random_noise_energy(N, Bw, col_shifts, mode)
    e_rand = (N * N * (2.0 ** (-2 * Kc))) * e_row + N * e_col

    # Exact 2-D bias energy by superposition:
    if mode == "round_even":
        e_bias = 0.0
    else:
        mu_r = bias_vector(N, mode, Bw, row_shifts)
        mu_c = bias_vector(N, mode, Bw, col_shifts)
        # Constant-across-rows row bias adds coherently into DC row k1 = 0 with gain N * 2^(-Kc)
        b2 = np.broadcast_to(mu_c[:, None], (N, N)).copy()
        b2[0, :] += (N * (2.0 ** -Kc)) * mu_r
        e_bias = float(np.sum(np.abs(b2) ** 2))

    # Twiddle error in both row and column passes (multiplicative -> invariant to shifts)
    e_tw = _twiddle_error_sum(N, Bw) * sig_q1
    return float(10 * np.log10(sig_q1 / (D2 * (e_rand + e_bias) + e_tw)))


def fft2_output_snr_db(B, N, signal_power: float, mode: str = "round",
                       twiddle_bits=None) -> np.ndarray:
    """Predicted output SNR (dB) of an N x N fixed-scaling 2-D FFT."""
    B_arr, N_arr = np.broadcast_arrays(np.asarray(B), np.asarray(N))
    out = np.array([fft2_bfp_output_snr_db(int(b), int(n), signal_power, mode=mode,
                                           twiddle_bits=twiddle_bits)
                    for b, n in zip(B_arr.ravel(), N_arr.ravel())])
    return out.reshape(B_arr.shape) if B_arr.shape else float(out[0])


def filter_snr_db(B: int, N: int, signal_power: float, Hq, *,
                  multiply: bool = True, hop: int | None = None, mode: str = "round") -> float:
    """Predicted SNR of fixed-point frequency-domain filtering (fft/fixed_filter.py).

    Datapath: forward fixed_fft (scaled), multiply by the B-bit response Hq
    (or an exact 0/1 mask: multiply=False), inverse fixed_fft unscaled, keep
    the real part, overlap-add blocks with hop L (hop=None means one block).

    Noise per output sample, in D^2 units, following the same rules as
    fft_output_snr_db:
      forward FFT    per-bin noise s_F^2 = (E_rand + E_bias) / N, shaped by |Hq|^2
      multiply       one rounding per real part, 2 var(B-1), only where Hq != 0
                     (a product with 0 is exact)
      inverse        unscaled IDFT sums N bins: N (s_F^2 mean|Hq|^2 + s_mul^2)
                     plus its own rounding (non-trivial products only, since no
                     halving), whose power doubles at each later stage. Only
                     stage blocks with a nonzero input round (active_fraction),
                     which matters when Hq is sparse.
      real part      half of the (isotropic) complex noise power
      overlap-add    each output sample collects noise from N / hop blocks
    Hq: the quantized frequency response actually used (complex, length N).
    signal_power: mean y^2 of the ideal (float) filter output.
    """
    Hq = np.asarray(Hq)
    nu = N.bit_length() - 1
    D2 = (2.0 ** -(B - 1)) ** 2
    support = Hq != 0
    s_F2 = (random_noise_energy(N, B, mode) + bias_energy(N, mode, B)) / N
    s_mul2 = 2 * rounding_var(B - 1, mode) * support.mean() if multiply else 0.0
    inv = sum(2 * (1 - trivial_fraction(s)) * active_fraction(support, s) * rounding_var(B - 1, mode)
              * 2.0 ** (nu - s) for s in range(1, nu + 1))
    per_block = (N * (s_F2 * float(np.mean(np.abs(Hq) ** 2)) + s_mul2) + inv) / 2
    overlap = N / hop if hop else 1.0
    return float(10 * np.log10(signal_power / (D2 * per_block * overlap)))
