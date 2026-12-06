"""2-D fixed-point FFT sweeps and HW8-style motion deblurring -> results/.

    python -m experiments.image2d            # full run (~25 s)
    python -m experiments.image2d --quick    # fast smoke test

Outputs:
  results/fft2_sweep.csv       N x N fixed-scaling vs 2-D BFP output SNR across
                               N = 16..256, B = 8..24, and rounding modes,
                               with exact 2-D theory overlaid.
  results/deblur.csv           Fixed-point 2-D horizontal motion deblurring
                               (L=9 box blur, sinc zeros) comparing naive inverse
                               filtering vs Wiener regularization across B for
                               fixed scaling vs 2-D BFP.
  results/deblur_examples.npz  Ground-truth, blurred, and reconstructed 128x128
                               images at B = 12, 16 for report visual figure.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from analysis import theory
from analysis.metrics import db10, error_powers, snr_db
from fft.fixed_fft2 import fixed_fft2, fixed_fft2_bfp
from fft.fixed_filter import complex_multiply, response_rom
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


def make_test_image(N: int = 128) -> np.ndarray:
    """Deterministic high-contrast synthetic resolution target in [-0.75, 0.75] (zero-centered)."""
    y, x = np.mgrid[0:N, 0:N]
    img = np.full((N, N), 0.12, dtype=float)

    # Outer border frame
    img[6:10, 6:N - 6] = 0.85
    img[N - 10:N - 6, 6:N - 6] = 0.85
    img[6:N - 6, 6:10] = 0.85
    img[6:N - 6, N - 10:N - 6] = 0.85

    # Top-left: vertical resolution bar groups (spatial frequencies hit by horizontal blur!)
    for i in range(4):
        x0 = 18 + i * 8
        img[18:56, x0:x0 + 4] = 0.90
    for i in range(5):
        x0 = 18 + i * 6
        img[64:92, x0:x0 + 3] = 0.90

    # Top-right: concentric rings (radial edges)
    cy, cx = int(0.32 * N), int(0.68 * N)
    r = np.hypot(y - cy, x - cx)
    img[(r >= 16) & (r <= 22)] = 0.88
    img[(r >= 7) & (r <= 11)] = 0.88
    img[r <= 3.5] = 0.92

    # Bottom-right: sharp diagonal diamond + fine vertical slit
    dy, dx = np.abs(y - int(0.72 * N)), np.abs(x - int(0.68 * N))
    img[(dy + dx) <= 18] = 0.80
    img[(dy + dx) <= 9] = 0.20
    img[int(0.58 * N):int(0.86 * N), int(0.47 * N):int(0.47 * N) + 2] = 0.92

    # Bottom-left: smooth ramp block
    ramp = np.linspace(0.2, 0.85, 34)
    img[98:114, 18:52] = ramp[None, :]

    # Center to exact zero mean (standard before 2-D FFT) and scale to [-0.75, 0.75]
    img = img - img.mean()
    img *= 0.75 / np.max(np.abs(img))
    return img


def motion_blur_otf(N: int, L: int) -> np.ndarray:
    """2-D OTF H(u, v) of an L-pixel horizontal box blur (circular convolution)."""
    psf = np.zeros((N, N), dtype=float)
    psf[0, :L] = 1.0 / L
    # Center the kernel so circular shift stays aligned
    psf = np.roll(psf, -(L // 2), axis=1)
    return np.fft.fft2(psf)


def fixed_deblur_2d(blurred: np.ndarray, H: np.ndarray, lam: float, B: int, *,
                    bfp: bool = False, mode: str = "round") -> tuple[np.ndarray, int]:
    """2-D frequency-domain Wiener/inverse deblurring in B-bit fixed point.

    G(u, v) = H*(u, v) / (|H(u, v)|^2 + lam) is normalized by g_max = max|G|
    so G_rom fits in Q1.(B-1), and g_max is restored at the output (a single
    constant output gain).
    """
    N = blurred.shape[0]
    G = np.conj(H) / (np.abs(H) ** 2 + lam)
    g_max = float(np.max(np.abs(G)))
    G_norm = G * (0.999 / g_max)
    Gr, Gi = response_rom(G_norm, B)
    re, _, ovf_in = quantize_complex(blurred, B)
    zeros = np.zeros_like(re)

    if not bfp:
        # Forward scaled (1/N^2) -> multiply by G_norm -> inverse unscaled (N^2 * ifft2)
        F = fixed_fft2(re, zeros, B, mode=mode)
        Yr, Yi, ovf_m = complex_multiply(F.re, F.im, Gr, Gi, B, mode=mode)
        rec = fixed_fft2(Yr, Yi, B, mode=mode, inverse=True, scale=False)
        out = to_float(rec.re, B) * (g_max / 0.999)
        return out, ovf_in + F.overflow_count + ovf_m + rec.overflow_count

    # 2-D BFP forward -> multiply by G_norm -> 2-D BFP inverse
    F = fixed_fft2_bfp(re, zeros, B, mode=mode)
    Yr, Yi, ovf_m = complex_multiply(F.re, F.im, Gr, Gi, B, mode=mode)
    rec = fixed_fft2_bfp(Yr, Yi, B, mode=mode, inverse=True)
    # Forward unscaled DFT is F_q * 2^F.exp; inverse unscaled IDFT*N^2 is rec_q * 2^rec.exp
    # True ifft2(fft2(x) * G_norm) = (rec_q * 2^(F.exp + rec.exp)) / N^2
    out = (to_float(rec.re, B) * (2.0 ** (F.exp + rec.exp)) / (N * N)) * (g_max / 0.999)
    return out, ovf_in + F.overflow_count + ovf_m + rec.overflow_count


def run_fft2_sweep(Ns, Bs, modes, trials: int) -> list[dict]:
    rows = []
    lim = 0.9 / np.sqrt(2)
    for N in Ns:
        for B in Bs:
            for mode in modes:
                for scaling in ("fixed", "bfp"):
                    sig = err = p_sum = 0.0
                    ths, exps, ovfs = [], [], 0
                    for t in range(trials):
                        rng = np.random.default_rng([1100, N, t])
                        x = rng.uniform(-lim, lim, (N, N)) + 1j * rng.uniform(-lim, lim, (N, N))
                        re, im, ovf_in = quantize_complex(x, B)
                        xq = to_float(re, B) + 1j * to_float(im, B)
                        P = float(np.mean(np.abs(xq) ** 2))
                        ref = np.fft.fft2(xq) / (N * N)
                        if scaling == "fixed":
                            res = fixed_fft2(re, im, B, mode=mode)
                            th = float(theory.fft2_output_snr_db(B, N, P, mode=mode))
                            exp = 2 * (N.bit_length() - 1)
                        else:
                            res = fixed_fft2_bfp(re, im, B, mode=mode)
                            th = theory.fft2_bfp_output_snr_db(
                                B, N, P, res.row_shifts, res.col_shifts, mode=mode
                            )
                            exp = res.exp
                        a, b = error_powers(res.to_complex(), ref)
                        sig += a
                        err += b
                        p_sum += P
                        ths.append(th)
                        exps.append(exp)
                        ovfs += ovf_in + res.overflow_count
                    rows.append(dict(
                        scaling=scaling, N=N, B=B, mode=mode, trials=trials,
                        input_power=p_sum / trials,
                        snr_arith_db=db10(sig / err) if err else float("inf"),
                        theory_db=float(np.mean(ths)),
                        mean_exp=float(np.mean(exps)),
                        overflows=ovfs,
                    ))
    return rows


def run_deblur_experiment(Bs, N: int = 128, L: int = 9) -> tuple[list[dict], dict]:
    sharp = make_test_image(N)
    H = motion_blur_otf(N, L)
    # Blurred image with tiny sensor noise (-60 dB) so quantization noise near sinc zeros dominates
    rng = np.random.default_rng(102)
    blurred = np.fft.ifft2(np.fft.fft2(sharp) * H).real
    blurred += 0.0004 * rng.standard_normal((N, N))
    blurred = np.clip(blurred, -0.9, 0.9)

    rows = []
    # Compare near-exact inverse (lam=1e-4, blows up quantization noise near sinc zeros!)
    # vs regularized Wiener (lam=0.01)
    for filter_name, lam in (("naive", 1e-4), ("wiener", 0.01)):
        G = np.conj(H) / (np.abs(H) ** 2 + lam)
        float_rec = np.fft.ifft2(np.fft.fft2(blurred) * G).real
        float_snr = snr_db(float_rec, sharp)
        for scaling in ("fixed", "bfp"):
            bfp = scaling == "bfp"
            for B in Bs:
                rec, ovf = fixed_deblur_2d(blurred, H, lam, B, bfp=bfp)
                rows.append(dict(
                    filter=filter_name, lam=lam, scaling=scaling, N=N, L=L, B=B,
                    snr_vs_sharp_db=snr_db(rec, sharp),
                    snr_vs_float_db=snr_db(rec, float_rec),
                    float_snr_db=float_snr,
                    overflows=ovf,
                ))

    # Save visual examples for report figure
    ex = {
        "sharp": sharp,
        "blurred": blurred,
        "H_mag_row": np.abs(H[0, : N // 2 + 1]),
        "L": np.array(L),
        "N": np.array(N),
        "float_wiener": np.fft.ifft2(np.fft.fft2(blurred) * (np.conj(H) / (np.abs(H) ** 2 + 0.01))).real,
    }
    for B in (12, 16):
        ex[f"naive_fixed_B{B}"] = fixed_deblur_2d(blurred, H, 1e-4, B, bfp=False)[0]
        ex[f"naive_bfp_B{B}"] = fixed_deblur_2d(blurred, H, 1e-4, B, bfp=True)[0]
        ex[f"wiener_fixed_B{B}"] = fixed_deblur_2d(blurred, H, 0.01, B, bfp=False)[0]
        ex[f"wiener_bfp_B{B}"] = fixed_deblur_2d(blurred, H, 0.01, B, bfp=True)[0]
    return rows, ex


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args(argv)

    if args.quick:
        Ns = (16, 32, 64)
        Bs = (10, 14, 18)
        modes = ("round", "round_even", "truncate")
        trials = 2
        deblur_Bs = (10, 12, 16, 20)
    else:
        Ns = (16, 32, 64, 128, 256)
        Bs = (8, 10, 12, 14, 16, 18, 20, 22, 24)
        modes = ("round", "round_even", "truncate")
        trials = 5
        deblur_Bs = (8, 10, 12, 14, 16, 18, 20, 22, 24)

    fft2_rows = run_fft2_sweep(Ns, Bs, modes, trials)
    deblur_rows, deblur_ex = run_deblur_experiment(deblur_Bs)
    write_csv(args.out / "fft2_sweep.csv", fft2_rows)
    write_csv(args.out / "deblur.csv", deblur_rows)
    np.savez(args.out / "deblur_examples.npz", **deblur_ex)
    print("wrote results/deblur_examples.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
