"""Fixed-point radar/acoustic altimeter experiments -> results/.

    python -m experiments.altimeter            # full sweep (~15 s)
    python -m experiments.altimeter --quick    # fast smoke test

Connects EE102A Weeks 4, 8, and 9 (correlation theorem, 3-point parabolic
interpolation, windowing, and pulse/FMCW radar altimetry) to the bit-accurate
fixed-point FFT (fixed per-stage scaling vs Block Floating Point).

Outputs:
  results/altimeter_pulse.csv     Pulse altimeter (N=4096 FFT correlation):
                                  correlation SNR, whole-sample vs parabolic RMS
                                  height error (mm), and weak-echo detection vs B.
  results/altimeter_fmcw.csv      FMCW swept-frequency altimeter (N=4096 beat FFT):
                                  weak-echo margin (dB), range error (mm), and
                                  detection rate vs B for fixed scaling vs BFP.
  results/altimeter_example.npz   Representative pulse correlation and FMCW beat
                                  spectra at B=10, 12, 16 (fixed vs BFP vs float)
                                  for report figures.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, firwin

from analysis.metrics import snr_db
from fft.fixed_fft import fixed_fft, fixed_fft_bfp
from fft.fixed_filter import complex_multiply, response_rom
from fft.float_fft import fft, ifft
from fft.quant import quantize_complex, to_float

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# Physical & signal parameters (acoustic realization of Week 9 radar altimeter)
C_SOUND = 343.0
FS = 48_000
D0 = 0.10  # speaker-to-mic direct path (m)

# Pulse altimeter settings
PULSE_F0 = 4000.0
PULSE_DUR = 0.002  # 2 ms Hann-windowed burst
PULSE_N = 4096     # 85.3 ms record (power of two)

# FMCW swept-frequency settings
SWEEP_FMIN = 2000.0
SWEEP_FMAX = 12000.0
SWEEP_T = 0.1      # 100 ms chirp -> slope = 1e5 Hz/s
SWEEP_CUTOFF = 2000.0
SWEEP_N = 4096     # 85.3 ms beat window -> df = 11.72 Hz -> dh = 2.01 cm


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} ({len(rows)} rows)")


# ---------------------------------------------------------------- signal primitives

def tone_pulse(fs: int = FS, f0: float = PULSE_F0, duration: float = PULSE_DUR) -> np.ndarray:
    t = np.arange(int(round(duration * fs))) / fs
    return np.hanning(t.size) * np.cos(2 * np.pi * f0 * t)


def linear_sweep(fs: int = FS, f_min: float = SWEEP_FMIN, f_max: float = SWEEP_FMAX,
                 duration: float = SWEEP_T) -> tuple[np.ndarray, float]:
    t = np.arange(int(round(duration * fs))) / fs
    slope = (f_max - f_min) / duration
    return np.cos(2 * np.pi * (f_min * t + 0.5 * slope * t**2)), slope


def frac_delay(x: np.ndarray, tau: float, fs: int, n_out: int) -> np.ndarray:
    """Delay x by fractional time tau via the Fourier time-shift theorem."""
    n = int(2 ** np.ceil(np.log2(n_out + x.size)))
    f = np.fft.rfftfreq(n, 1.0 / fs)
    y = np.fft.irfft(np.fft.rfft(x, n) * np.exp(-2j * np.pi * f * tau), n)
    return y[:n_out]


def parabolic_peak(y: np.ndarray, k: int) -> tuple[float, float]:
    """3-point parabolic interpolation around index k -> (vertex_index, vertex_value)."""
    if k <= 0 or k >= y.size - 1:
        return float(k), float(y[k])
    a, b, c = float(y[k - 1]), float(y[k]), float(y[k + 1])
    denom = a - 2.0 * b + c
    if denom == 0.0:
        return float(k), b
    p = 0.5 * (a - c) / denom
    p = float(np.clip(p, -0.5, 0.5))
    return k + p, b - 0.25 * (a - c) * p


# ---------------------------------------------------------------- fixed-point correlation

def _matched_filter_rom(pulse: np.ndarray, N: int, B: int, headroom: float = 0.999):
    """Precomputed B-bit ROM for conj(DFT(pulse)) / max|DFT(pulse)|."""
    p_pad = np.zeros(N)
    p_pad[: pulse.size] = pulse
    R_conj = np.conj(fft(p_pad))
    scale = headroom / np.max(np.abs(R_conj))
    Hr, Hi = response_rom(R_conj * scale, B)
    return Hr, Hi, scale


def fixed_correlate(rx: np.ndarray, pulse: np.ndarray, B: int, *,
                    bfp: bool = False, mode: str = "round") -> tuple[np.ndarray, int]:
    """FFT cross-correlation corr = IDFT(S * R*) in B-bit fixed point.

    Fixed-scaling path: scaled forward FFT -> B-bit multiply by normalized R* ROM
    -> unscaled inverse FFT (matching the overlap-add fast-convolution datapath).
    BFP path: BFP forward FFT -> B-bit multiply by R* ROM -> BFP inverse FFT.
    Returns (real correlation array normalized to match float IDFT(S * R*_norm), overflows).
    """
    N = rx.size
    Hr, Hi, _ = _matched_filter_rom(pulse, N, B)
    re, _, ovf_in = quantize_complex(rx, B)
    zeros = np.zeros(N, dtype=np.int64)

    if not bfp:
        S = fixed_fft(re, zeros, B, mode=mode)
        Yr, Yi, ovf_m = complex_multiply(S.re, S.im, Hr, Hi, B, mode=mode)
        y = fixed_fft(Yr, Yi, B, mode=mode, inverse=True, scale=False)
        return to_float(y.re, B), ovf_in + S.overflow_count + ovf_m + y.overflow_count

    S = fixed_fft_bfp(re, zeros, B, mode=mode)
    Yr, Yi, ovf_m = complex_multiply(S.re, S.im, Hr, Hi, B, mode=mode)
    y = fixed_fft_bfp(Yr, Yi, B, mode=mode, inverse=True)
    # Unscaled IDFT is N * ifft = to_dft(), and S was shifted by 2^S.exp instead of N=2^nu
    # Float ref is ifft(fft(rx) * R*_norm) = (1/N) * (N * ifft(S_dft * R*_norm))
    # S.to_dft() = S_q * 2^S.exp, so y.to_dft() * 2^S.exp / N matches ifft(fft(rx) * R*_norm)
    corr = (to_float(y.re, B) * (2.0 ** (S.exp + y.exp))) / N
    return corr, ovf_in + S.overflow_count + ovf_m + y.overflow_count


def float_correlate(rx: np.ndarray, pulse: np.ndarray) -> np.ndarray:
    N = rx.size
    p_pad = np.zeros(N)
    p_pad[: pulse.size] = pulse
    R_conj = np.conj(fft(p_pad))
    R_norm = R_conj * (0.999 / np.max(np.abs(R_conj)))
    return ifft(fft(rx) * R_norm).real


# ---------------------------------------------------------------- Experiment A: pulse altimeter

def _pulse_scene(pulse: np.ndarray, walls: list[float], gains: list[float],
                 noise_std: float, rng: np.random.Generator, start: float = 0.004) -> np.ndarray:
    rx = frac_delay(pulse, start + D0 / C_SOUND, FS, PULSE_N)
    for h, g in zip(walls, gains):
        rx += g * frac_delay(pulse, start + 2.0 * h / C_SOUND, FS, PULSE_N)
    rx += noise_std * rng.standard_normal(PULSE_N)
    # Normalize so peak fits comfortably in [-0.9, 0.9]
    rx *= 0.85 / np.max(np.abs(rx))
    return rx


def _extract_single_height(corr: np.ndarray, pulse_len: int, true_h: float):
    """Locate direct path and echo peak; measure peak-to-RMS-noise ratio and range errors."""
    k_dir = int(np.argmax(corr))
    t_dir_int = k_dir / FS
    t_dir_par = parabolic_peak(corr, k_dir)[0] / FS

    tail_start = k_dir + pulse_len
    tail = corr[tail_start:]
    lag_exp = int(round((2.0 * true_h - D0) / C_SOUND * FS))
    k_exp = k_dir + lag_exp

    # Echo-free noise floor (exclude +/- 2*pulse_len around the true echo)
    idx_tail = np.arange(tail_start, corr.size)
    noise_mask = np.abs(idx_tail - k_exp) > 2 * pulse_len
    noise_rms = float(np.sqrt(np.mean(corr[idx_tail[noise_mask]] ** 2)))
    if noise_rms == 0.0:
        noise_rms = 1e-12

    # Global maximum in tail after direct path (true blind detection!)
    k_echo = tail_start + int(np.argmax(tail))
    peak_val = float(corr[k_echo])
    h_int = (C_SOUND * (k_echo / FS - t_dir_int) + D0) / 2.0
    h_par = (C_SOUND * (parabolic_peak(corr, k_echo)[0] / FS - t_dir_par) + D0) / 2.0
    # Detected if global tail peak is > 5*sigma and within 2 cm (no false alarm or lambda/2 cycle slip)
    detected = (peak_val > 5.0 * noise_rms) and (abs(h_par - true_h) < 0.02)
    return h_int, h_par, detected, peak_val / noise_rms


def run_pulse_experiment(Bs, trials: int) -> tuple[list[dict], dict]:
    pulse = tone_pulse()
    rows = []
    # Weak wall echo = 0.025 (-32 dB below direct path), light acoustic noise so
    # quantization noise vs sub-sample parabolic precision is clearly visible
    echo_gain = 0.025
    noise_std = 0.002

    for scaling in ("fixed", "bfp"):
        bfp = scaling == "bfp"
        for B in Bs:
            snrs, err_int, err_par, dets, margins, ovfs = [], [], [], [], [], 0
            for t in range(trials):
                rng = np.random.default_rng([700, t])
                true_h = float(rng.uniform(1.0, 2.4))
                rx = _pulse_scene(pulse, [true_h], [echo_gain], noise_std, rng)
                ref = float_correlate(rx, pulse)
                corr, ovf = fixed_correlate(rx, pulse, B, bfp=bfp)
                ovfs += ovf
                snrs.append(snr_db(corr, ref))
                h_int, h_par, det, pk_snr = _extract_single_height(corr, pulse.size, true_h)
                dets.append(float(det))
                margins.append(20 * np.log10(max(pk_snr, 1e-6)))
                if det:
                    err_int.append(1e3 * (h_int - true_h))
                    err_par.append(1e3 * (h_par - true_h))
            rows.append(dict(
                scaling=scaling, B=B, N=PULSE_N, trials=trials,
                corr_snr_db=float(np.mean(snrs)),
                detect_rate=float(np.mean(dets)),
                rms_err_int_mm=float(np.sqrt(np.mean(np.square(err_int)))) if err_int else float("nan"),
                rms_err_par_mm=float(np.sqrt(np.mean(np.square(err_par)))) if err_par else float("nan"),
                peak_to_noise_db=float(np.median(margins)),
                overflows=ovfs,
            ))

    # Representative two-wall scene for plotting (walls at 1.50 m and 2.00 m)
    rng = np.random.default_rng(102)
    rx_ex = _pulse_scene(pulse, [1.50, 2.00], [0.04, 0.02], 0.008, rng)
    ref_ex = float_correlate(rx_ex, pulse)
    k0 = int(np.argmax(ref_ex))
    t_dir = parabolic_peak(ref_ex, k0)[0] / FS
    h_axis = (C_SOUND * (np.arange(PULSE_N) / FS - t_dir) + D0) / 2.0
    ex = {"pulse_h_axis": h_axis, "pulse_float": ref_ex / np.max(ref_ex)}
    for B in (10, 12, 16):
        c_fix, _ = fixed_correlate(rx_ex, pulse, B, bfp=False)
        c_bfp, _ = fixed_correlate(rx_ex, pulse, B, bfp=True)
        ex[f"pulse_fixed_B{B}"] = c_fix / np.max(np.abs(c_fix)) if np.max(np.abs(c_fix)) > 0 else c_fix
        ex[f"pulse_bfp_B{B}"] = c_bfp / np.max(np.abs(c_bfp)) if np.max(np.abs(c_bfp)) > 0 else c_bfp
    return rows, ex


# ---------------------------------------------------------------- Experiment B: FMCW sweep altimeter

def _make_fmcw_baseband(walls: list[float], gains: list[float], noise_std: float,
                        rng: np.random.Generator, clutter_gain: float = 0.35,
                        window: str = "hann") -> tuple[np.ndarray, float]:
    """Simulate FMCW chirp receive -> mix -> lowpass -> slice N=4096 beat window.

    Includes a strong near-field clutter / residual direct-path component (at ~0.35 m)
    alongside the weak target wall echo(es), creating the high dynamic-range scene
    where fixed-point FFT word length and scaling strategy are decisive.
    """
    sweep, slope = linear_sweep()
    tx = np.tile(sweep, 3)
    start = 0.0047
    n_rec = tx.size + int(0.03 * FS)
    rx = frac_delay(tx, start + D0 / C_SOUND, FS, n_rec)
    # Near-field desk/cabinet reflection at 0.38 m (strong clutter in passband)
    if clutter_gain > 0:
        rx += clutter_gain * frac_delay(tx, start + 2.0 * 0.38 / C_SOUND, FS, n_rec)
    for h, g in zip(walls, gains):
        rx += g * frac_delay(tx, start + 2.0 * h / C_SOUND, FS, n_rec)
    rx += noise_std * rng.standard_normal(n_rec)

    # Align reference to direct path, mix, and lowpass filter (2 kHz cutoff)
    t_dir = start + D0 / C_SOUND
    ref = frac_delay(tx, t_dir, FS, n_rec)
    h_lp = firwin(511, SWEEP_CUTOFF, fs=FS)
    w = np.convolve(rx * ref, h_lp, mode="same")

    # Slice 4096 samples inside the middle sweep after the 15 ms guard interval
    a = int(round((t_dir + SWEEP_T + 0.014) * FS))
    seg = w[a: a + SWEEP_N].copy()
    seg -= seg.mean()  # remove DC from direct path
    win = np.hanning(SWEEP_N) if window == "hann" else np.ones(SWEEP_N)
    seg *= win
    seg *= 0.85 / np.max(np.abs(seg))  # ADC input gain stage
    return seg, slope


def _fmcw_measure_beat(spec: np.ndarray, slope: float, true_h: float):
    """Measure target beat peak height (with parabolic refinement) and margin over noise floor."""
    N = spec.size
    mag = np.abs(spec[: N // 2 + 1])
    f = np.arange(N // 2 + 1) * FS / N
    df = FS / N
    f_true = slope * (2.0 * true_h - D0) / C_SOUND
    k_true = int(round(f_true / df))

    # Search +/- 2 bins around expected target bin
    lo, hi = max(1, k_true - 2), min(mag.size - 2, k_true + 3)
    k_pk = lo + int(np.argmax(mag[lo:hi]))
    pk_val = float(mag[k_pk])

    # Noise/spur floor in target band [600 Hz, 1800 Hz], excluding +/- 5 bins around target
    band = (f >= 600.0) & (f <= 1800.0)
    mask = band.copy()
    mask[max(0, k_pk - 5): min(mag.size, k_pk + 6)] = False
    floor_max = float(np.max(mag[mask])) if np.any(mask) else 1e-12

    if pk_val == 0.0:
        margin_db = float("-inf")
    elif floor_max == 0.0:
        margin_db = float("inf")
    else:
        margin_db = float(20 * np.log10(pk_val / floor_max))

    k_ref = parabolic_peak(mag, k_pk)[0]
    f_est = k_ref * df
    h_est = (C_SOUND * f_est / slope + D0) / 2.0
    return h_est, margin_db, margin_db > 3.0


def run_fmcw_experiment(Bs, trials: int) -> tuple[list[dict], dict]:
    rows = []
    # Weak wall at ~2.0 m (-46 dB below strong near-field clutter at 0.38 m)
    wall_gain = 0.0018  # relative to direct path (clutter = 0.35 -> ~ -46 dB below clutter!)
    noise_std = 0.0005

    for scaling in ("fixed", "bfp"):
        bfp = scaling == "bfp"
        for B in Bs:
            margins, errs_mm, dets, snrs, ovfs = [], [], [], [], 0
            for t in range(trials):
                rng = np.random.default_rng([800, t])
                true_h = float(rng.uniform(1.6, 2.4))
                seg, slope = _make_fmcw_baseband([true_h], [wall_gain], noise_std, rng)
                re, im, ovf_in = quantize_complex(seg, B)
                xq = to_float(re, B)
                ref_spec = fft(xq) / SWEEP_N
                if bfp:
                    res = fixed_fft_bfp(re, im, B)
                else:
                    res = fixed_fft(re, im, B)
                spec = res.to_complex()
                ovfs += ovf_in + res.overflow_count
                snrs.append(snr_db(spec, ref_spec))
                h_est, margin, det = _fmcw_measure_beat(spec, slope, true_h)
                margins.append(margin)
                dets.append(float(det))
                if det:
                    errs_mm.append(1e3 * (h_est - true_h))
            fin_m = [m for m in margins if np.isfinite(m)]
            rows.append(dict(
                scaling=scaling, B=B, N=SWEEP_N, trials=trials,
                fft_snr_db=float(np.mean(snrs)),
                detect_rate=float(np.mean(dets)),
                median_margin_db=float(np.median(margins)) if margins else float("nan"),
                min_margin_db=float(np.min(margins)) if margins else float("nan"),
                rms_err_mm=float(np.sqrt(np.mean(np.square(errs_mm)))) if errs_mm else float("nan"),
                overflows=ovfs,
            ))

    # Representative spectrum for figure (weak wall at 2.00 m + strong clutter at 0.38 m)
    rng = np.random.default_rng(42)
    seg_ex, slope = _make_fmcw_baseband([2.00], [wall_gain], noise_std, rng)
    f_ex = np.arange(SWEEP_N // 2 + 1) * FS / SWEEP_N
    h_ex = (C_SOUND * f_ex / slope + D0) / 2.0
    ref_ex = np.abs(fft(seg_ex)[: SWEEP_N // 2 + 1]) / SWEEP_N
    ex = {"fmcw_f": f_ex, "fmcw_h": h_ex, "fmcw_float": ref_ex}
    for B in (10, 12, 16):
        re, im, _ = quantize_complex(seg_ex, B)
        ex[f"fmcw_fixed_B{B}"] = np.abs(fixed_fft(re, im, B).to_complex()[: SWEEP_N // 2 + 1])
        ex[f"fmcw_bfp_B{B}"] = np.abs(fixed_fft_bfp(re, im, B).to_complex()[: SWEEP_N // 2 + 1])

    # Week 9 notes instantaneous-frequency check: cos(2*pi*(f_min + slope*t)*t) vs true phase
    t_ax = np.arange(int(SWEEP_T * FS)) / FS
    tau = 2.0 * 2.0 / C_SOUND
    notes_tx = np.cos(2 * np.pi * (SWEEP_FMIN + slope * t_ax) * t_ax)
    notes_rx = np.cos(2 * np.pi * (SWEEP_FMIN + slope * (t_ax - tau)) * (t_ax - tau))
    h_lp = firwin(511, 3000.0, fs=FS)
    w_notes = np.convolve(notes_tx * notes_rx, h_lp, mode="same")[int(tau * FS):]
    W_notes = np.abs(np.fft.rfft((w_notes - w_notes.mean()) * np.hanning(w_notes.size), 2**17))
    f_notes_ax = np.fft.rfftfreq(2**17, 1.0 / FS)
    band = (f_notes_ax > 200) & (f_notes_ax < 3000)
    f_notes_pk = float(f_notes_ax[band][np.argmax(W_notes[band])])
    ex["notes_f_beat"] = np.array(f_notes_pk)
    ex["notes_h_wrong"] = np.array(0.5 * C_SOUND * f_notes_pk / slope)
    return rows, ex


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args(argv)

    Bs = (8, 10, 12, 16) if args.quick else tuple(range(8, 21))
    trials = 4 if args.quick else 20

    pulse_rows, pulse_ex = run_pulse_experiment(Bs, trials)
    fmcw_rows, fmcw_ex = run_fmcw_experiment(Bs, trials)
    write_csv(args.out / "altimeter_pulse.csv", pulse_rows)
    write_csv(args.out / "altimeter_fmcw.csv", fmcw_rows)
    np.savez(args.out / "altimeter_example.npz", **pulse_ex, **fmcw_ex)
    print("wrote results/altimeter_example.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
