"""Word-length sweeps of the fixed-point FFT -> results/*.csv.

    python -m experiments.sweep            # full sweep (under a minute)
    python -m experiments.sweep --quick    # tiny sweep, for smoke tests

Signals:
  noise          complex white noise, uniform real and imag parts (the O&S input model)
  tone           real tone at a random off-bin frequency, like a real recording
  tone_coherent  real tone exactly on a bin (a sparse spectrum). Used for SFDR, and
                 to show how sparse inputs beat the noise model.

results/sweep.csv: one row per (signal, N, B, mode)
  snr_arith_db  fixed output vs float FFT of the SAME quantized input:
                arithmetic noise only, which is what the theory predicts
  snr_total_db  fixed output vs float FFT of the unquantized input:
                arithmetic plus input quantization noise
  sfdr_db       tone_coherent only, median over trials
  sfdr_input_db tone_coherent only: SFDR of the float FFT of the quantized input,
                which isolates the spurs that input quantization alone creates
  overflows     total saturation events (input quantization plus FFT); should be 0

results/weak_tone.csv: one row per (N, B, mode) for a tone 60 dB below a strong tone
  min_margin_db  worst trial: weak bin over largest non-signal bin (>0 means detected)
  detect_rate    fraction of trials where the weak tone was detected

results/stage_exact.csv: fraction of butterfly outputs per stage whose rounding was
  exact (error 0), for each signal at N = 1024, B = 16

results/twiddle.csv: SNR vs twiddle ROM width Bw with B = 20 data words

Each trial's input depends only on (signal, N, trial), so every B and mode sees
the same inputs, which keeps the comparisons between them fair. Input
quantization always rounds, so `mode` only changes the FFT arithmetic.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from analysis.metrics import db10, error_powers, sfdr_db, weak_tone_margin_db
from analysis.signals import mean_power, tone, two_tone, uniform_complex_noise
from fft.fixed_fft import fixed_fft
from fft.float_fft import fft
from fft.quant import quantize_complex, to_float

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

FULL = dict(Ns=(64, 128, 256, 512, 1024, 2048, 4096), Bs=tuple(range(8, 25)),
            modes=("round", "truncate"), trials=20, weak_trials=10,
            exact=dict(N=1024, B=16, trials=10), twiddle=dict(Ns=(256, 1024), B=20, trials=20))
QUICK = dict(Ns=(256, 1024), Bs=(8, 12, 16), modes=("round", "truncate"),
             trials=3, weak_trials=3,
             exact=dict(N=256, B=12, trials=2), twiddle=dict(Ns=(256,), B=16, trials=2))

SIGNALS = ("noise", "tone", "tone_coherent")
WEAK_REL_DB = -60.0


def odd_bin(N: int, frac: float) -> int:
    """An odd bin near frac*N, so the tone frequency shares no factor with N."""
    return int(frac * N) | 1


def make_input(signal: str, N: int, trial: int) -> tuple[np.ndarray, int | None]:
    """(x, tone bin for SFDR or None) for one trial."""
    rng = np.random.default_rng([N, trial, SIGNALS.index(signal)])
    if signal == "noise":
        return uniform_complex_noise(N, seed=rng), None
    phase = rng.uniform(0, 2 * np.pi)
    if signal == "tone":
        return tone(N, 0.1 * N + rng.uniform(0, 1), phase=phase), None
    k = odd_bin(N, 0.1)
    return tone(N, k, phase=phase), k


def run(x: np.ndarray, B: int, **kw):
    """Quantize x, run the fixed FFT; return (result, fixed spectrum, quantized input)."""
    re, im, n_in = quantize_complex(x, B)
    res = fixed_fft(re, im, B, **kw)
    res.overflow_count += n_in
    return res, res.to_complex(), to_float(re, B) + 1j * to_float(im, B)


def snr_row(signal: str, N: int, B: int, mode: str, trials: int) -> dict:
    sig_a = err_a = sig_t = err_t = 0.0
    power, sfdrs, sfdrs_in, overflows = [], [], [], 0
    for t in range(trials):
        x, k = make_input(signal, N, t)
        res, Y, xq = run(x, B, mode=mode)
        Yq = fft(xq) / N
        s, e = error_powers(Y, Yq)
        sig_a, err_a = sig_a + s, err_a + e
        s, e = error_powers(Y, fft(x) / N)
        sig_t, err_t = sig_t + s, err_t + e
        power.append(mean_power(xq))
        overflows += res.overflow_count
        if k is not None:
            sfdrs.append(sfdr_db(Y, k))
            sfdrs_in.append(sfdr_db(Yq, k))
    return dict(signal=signal, N=N, B=B, mode=mode, trials=trials,
                input_power=float(np.mean(power)),
                snr_arith_db=db10(sig_a / err_a) if err_a else float("inf"),
                snr_total_db=db10(sig_t / err_t) if err_t else float("inf"),
                sfdr_db=float(np.median(sfdrs)) if sfdrs else "",
                sfdr_input_db=float(np.median(sfdrs_in)) if sfdrs_in else "",
                overflows=overflows)


def weak_row(N: int, B: int, mode: str, trials: int) -> dict:
    k_strong, k_weak = odd_bin(N, 0.11), odd_bin(N, 0.29)
    margins, overflows = [], 0
    for t in range(trials):
        rng = np.random.default_rng([N, t, 99])
        x = two_tone(N, k_strong, k_weak, WEAK_REL_DB, phases=rng.uniform(0, 2 * np.pi, 2))
        res, Y, _ = run(x, B, mode=mode)
        margins.append(weak_tone_margin_db(Y, k_weak, k_strong))
        overflows += res.overflow_count
    margins = np.array(margins)
    return dict(N=N, B=B, mode=mode, trials=trials, k_strong=k_strong, k_weak=k_weak,
                rel_db=WEAK_REL_DB, min_margin_db=float(margins.min()),
                median_margin_db=float(np.median(margins)),
                detect_rate=float(np.mean(margins > 0)), overflows=overflows)


def exact_rows(N: int, B: int, trials: int) -> list[dict]:
    rows = []
    for signal in SIGNALS:
        frac = np.mean([run(make_input(signal, N, t)[0], B)[0].stage_exact for t in range(trials)], axis=0)
        rows += [dict(signal=signal, N=N, B=B, stage=s + 1, exact_fraction=float(f))
                 for s, f in enumerate(frac)]
    return rows


def twiddle_rows(Ns, B: int, trials: int) -> list[dict]:
    rows = []
    for N in Ns:
        for Bw in range(6, B + 1, 2):
            sig = err = 0.0
            power = []
            for t in range(trials):
                x, _ = make_input("noise", N, t)
                _, Y, xq = run(x, B, twiddle_bits=Bw)
                s, e = error_powers(Y, fft(xq) / N)
                sig, err = sig + s, err + e
                power.append(mean_power(xq))
            rows.append(dict(N=N, B=B, Bw=Bw, trials=trials, input_power=float(np.mean(power)),
                             snr_arith_db=db10(sig / err)))
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} ({len(rows)} rows)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="tiny sweep for smoke tests")
    ap.add_argument("--out", type=Path, default=RESULTS, help="output directory")
    args = ap.parse_args(argv)
    cfg = QUICK if args.quick else FULL

    sweep = [snr_row(sig, N, B, mode, cfg["trials"])
             for sig in SIGNALS for N in cfg["Ns"] for B in cfg["Bs"] for mode in cfg["modes"]]
    weak = [weak_row(N, B, mode, cfg["weak_trials"])
            for N in cfg["Ns"] for B in cfg["Bs"] for mode in cfg["modes"]]
    write_csv(args.out / "sweep.csv", sweep)
    write_csv(args.out / "weak_tone.csv", weak)
    write_csv(args.out / "stage_exact.csv", exact_rows(**cfg["exact"]))
    write_csv(args.out / "twiddle.csv", twiddle_rows(**cfg["twiddle"]))
    total = sum(r["overflows"] for r in sweep) + sum(r["overflows"] for r in weak)
    print(f"total overflow events: {total}")
    return 0 if total == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
