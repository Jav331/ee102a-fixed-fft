"""Block Floating Point (BFP) & convergent rounding sweeps -> results/.

    python -m experiments.bfp            # full sweep (~25 s)
    python -m experiments.bfp --quick    # fast smoke test

Outputs:
  results/bfp_sweep.csv      1-D fixed-scaling vs BFP across N, B, mode
                             (round, round_even, truncate) with exact theory.
  results/bfp_weak_tone.csv  Weak-tone detection (-60 dB below a broadband
                             multi-tone interferer, plus single strong tone)
                             comparing fixed scaling vs BFP across B and N.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from analysis import theory
from analysis.metrics import db10, error_powers, sfdr_db, weak_tone_margin_db
from analysis.signals import DEFAULT_AMPLITUDE, mean_power, tone, two_tone, uniform_complex_noise
from experiments.sweep import odd_bin
from fft.fixed_fft import fixed_fft, fixed_fft_bfp
from fft.float_fft import fft
from fft.quant import quantize_complex, to_float

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} ({len(rows)} rows)")


def multitone_with_weak(N: int, k_weak: int, rel_db: float, rng: np.random.Generator,
                        n_strong: int = 8, amplitude: float = DEFAULT_AMPLITUDE):
    """Broadband interferer (n_strong random-phase tones) + one weak tone at rel_db below peak."""
    n = np.arange(N)
    # Place strong tones at distinct odd bins away from k_weak
    strong_bins = [odd_bin(N, 0.05 + 0.045 * i) for i in range(n_strong)]
    strong_bins = [k for k in strong_bins if abs(k - k_weak) > 3]
    phases = rng.uniform(0, 2 * np.pi, len(strong_bins))
    x_strong = sum(np.cos(2 * np.pi * k * n / N + ph) for k, ph in zip(strong_bins, phases))
    x_strong *= amplitude / np.max(np.abs(x_strong))
    # Weak tone amplitude is rel_db below the RMS-equivalent strong tone amplitude
    weak_amp = (amplitude / np.sqrt(len(strong_bins))) * (10.0 ** (rel_db / 20.0))
    x_weak = weak_amp * np.cos(2 * np.pi * k_weak * n / N + rng.uniform(0, 2 * np.pi))
    x = x_strong + x_weak
    if np.max(np.abs(x)) > 0.95:
        x *= 0.9 / np.max(np.abs(x))
    return x, strong_bins


def weak_margin_multi(Y: np.ndarray, k_weak: int, exclude_bins: list[int]) -> float:
    mag = np.abs(Y[: Y.size // 2 + 1]).copy()
    weak = float(mag[k_weak])
    if weak == 0.0:
        return float("-inf")
    mag[k_weak] = 0.0
    for kb in exclude_bins:
        if 0 <= kb < mag.size:
            mag[kb] = 0.0
    spur = float(mag.max())
    return float("inf") if spur == 0.0 else float(20 * np.log10(weak / spur))


def run_bfp_sweep(Ns, Bs, modes, trials: int) -> list[dict]:
    rows = []
    # White noise across all N, B, mode for both fixed and bfp
    for N in Ns:
        for B in Bs:
            for mode in modes:
                for scaling in ("fixed", "bfp"):
                    sig = err = p_sum = 0.0
                    exps, ths, ovfs = [], [], 0
                    for t in range(trials):
                        x = uniform_complex_noise(N, seed=[500, N, t])
                        re, im, ovf_in = quantize_complex(x, B)
                        xq = to_float(re, B) + 1j * to_float(im, B)
                        P = mean_power(xq)
                        ref = fft(xq) / N
                        if scaling == "fixed":
                            res = fixed_fft(re, im, B, mode=mode)
                            th = float(theory.fft_output_snr_db(B, N, P, mode=mode))
                            exp = N.bit_length() - 1
                        else:
                            res = fixed_fft_bfp(re, im, B, mode=mode)
                            th = theory.bfp_output_snr_db(B, N, P, res.stage_shifts, mode=mode)
                            exp = res.exp
                        a, b = error_powers(res.to_complex(), ref)
                        sig += a
                        err += b
                        p_sum += P
                        ovfs += ovf_in + res.overflow_count
                        exps.append(exp)
                        ths.append(th)
                    rows.append(dict(
                        signal="noise", scaling=scaling, N=N, B=B, mode=mode, trials=trials,
                        input_power=p_sum / trials,
                        snr_arith_db=db10(sig / err) if err else float("inf"),
                        theory_db=float(np.mean(ths)),
                        mean_exp=float(np.mean(exps)),
                        sfdr_db="",
                        overflows=ovfs,
                    ))

    # Also on-bin tone SFDR (fixed vs bfp, round) for N in (256, 1024, 4096)
    for N in [n for n in Ns if n in (256, 1024, 4096)]:
        k = odd_bin(N, 0.1)
        for B in Bs:
            for scaling in ("fixed", "bfp"):
                sfdrs, sig, err, ovfs, exps = [], 0.0, 0.0, 0, []
                for t in range(min(trials, 10)):
                    rng = np.random.default_rng([600, N, t])
                    x = tone(N, k, phase=float(rng.uniform(0, 2 * np.pi)))
                    re, im, ovf_in = quantize_complex(x, B)
                    xq = to_float(re, B) + 1j * to_float(im, B)
                    ref = fft(xq) / N
                    if scaling == "fixed":
                        res = fixed_fft(re, im, B, mode="round")
                        exp = N.bit_length() - 1
                    else:
                        res = fixed_fft_bfp(re, im, B, mode="round")
                        exp = res.exp
                    Y = res.to_complex()
                    a, b = error_powers(Y, ref)
                    sig += a
                    err += b
                    sfdrs.append(sfdr_db(Y, k))
                    ovfs += ovf_in + res.overflow_count
                    exps.append(exp)
                rows.append(dict(
                    signal="tone_coherent", scaling=scaling, N=N, B=B, mode="round",
                    trials=min(trials, 10),
                    input_power=0.5 * DEFAULT_AMPLITUDE**2,
                    snr_arith_db=db10(sig / err) if err else float("inf"),
                    theory_db="",
                    mean_exp=float(np.mean(exps)),
                    sfdr_db=float(np.median(sfdrs)),
                    overflows=ovfs,
                ))
    return rows


def run_weak_tone_bfp(Ns, Bs, trials: int) -> list[dict]:
    rows = []
    rel_db = -60.0
    for scene in ("two_tone", "multitone"):
        for N in Ns:
            k_strong = odd_bin(N, 0.11)
            k_weak = odd_bin(N, 0.43)
            for B in Bs:
                for scaling in ("fixed", "bfp"):
                    margins, exps, ovfs = [], [], 0
                    for t in range(trials):
                        rng = np.random.default_rng([900, N, t])
                        if scene == "two_tone":
                            x = two_tone(N, k_strong, k_weak, rel_db, phases=rng.uniform(0, 2 * np.pi, 2))
                            excl = [k_strong]
                        else:
                            x, excl = multitone_with_weak(N, k_weak, rel_db, rng, n_strong=8)
                        re, im, ovf_in = quantize_complex(x, B)
                        if scaling == "fixed":
                            res = fixed_fft(re, im, B, mode="round")
                            exp = N.bit_length() - 1
                        else:
                            res = fixed_fft_bfp(re, im, B, mode="round")
                            exp = res.exp
                        Y = res.to_complex()
                        m = weak_tone_margin_db(Y, k_weak, k_strong) if scene == "two_tone" else weak_margin_multi(Y, k_weak, excl)
                        margins.append(m)
                        exps.append(exp)
                        ovfs += ovf_in + res.overflow_count
                    m_arr = np.array(margins)
                    rows.append(dict(
                        scene=scene, scaling=scaling, N=N, B=B, trials=trials,
                        min_margin_db=float(m_arr.min()),
                        median_margin_db=float(np.median(m_arr)),
                        detect_rate=float(np.mean(m_arr > 0)),
                        mean_exp=float(np.mean(exps)),
                        overflows=ovfs,
                    ))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args(argv)

    if args.quick:
        Ns = (64, 256, 1024)
        Bs = (8, 12, 16)
        modes = ("round", "round_even", "truncate")
        trials = 3
        weak_Ns = (256, 1024)
        weak_Bs = (8, 10, 12, 14, 16)
        weak_trials = 3
    else:
        Ns = (64, 128, 256, 512, 1024, 2048, 4096)
        Bs = tuple(range(8, 25))
        modes = ("round", "round_even", "truncate")
        trials = 15
        weak_Ns = (256, 1024, 4096)
        weak_Bs = tuple(range(8, 21))
        weak_trials = 10

    sweep_rows = run_bfp_sweep(Ns, Bs, modes, trials)
    weak_rows = run_weak_tone_bfp(weak_Ns, weak_Bs, weak_trials)
    write_csv(args.out / "bfp_sweep.csv", sweep_rows)
    write_csv(args.out / "bfp_weak_tone.csv", weak_rows)
    total_ovf = sum(r["overflows"] for r in sweep_rows) + sum(r["overflows"] for r in weak_rows)
    print(f"total overflow events: {total_ovf}")
    return 0 if total_ovf == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
