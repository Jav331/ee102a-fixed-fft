"""Tests for convergent rounding, Block Floating Point, 2-D FFT, and applications."""

import numpy as np
import pytest

from analysis.metrics import db10, error_powers
from analysis.signals import mean_power, tone, uniform_complex_noise
from analysis import theory
from experiments.altimeter import fixed_correlate, float_correlate, tone_pulse
from experiments.image2d import fixed_deblur_2d, make_test_image, motion_blur_otf
from fft.fixed_fft import fixed_fft, fixed_fft_bfp
from fft.fixed_fft2 import fixed_fft2, fixed_fft2_bfp
from fft.quant import quantize, quantize_complex, round_shift, to_float


# ---------------------------------------------------------------- convergent rounding

def test_round_even_ties_to_even():
    # shift=1: 3/2 -> 2 (even), 1/2 -> 0 (even), -1/2 -> 0 (even), -3/2 -> -2 (even)
    v = np.array([-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5], dtype=np.int64)
    got = round_shift(v, 1, mode="round_even")
    assert got.tolist() == [-2, -2, -2, -1, 0, 0, 0, 1, 2, 2, 2]


def test_round_even_multibit_shift():
    # shift=2 (divide by 4): ties at +/-2, +/-6
    v = np.array([-7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64)
    got = round_shift(v, 2, mode="round_even")
    assert got.tolist() == [-2, -2, -1, -1, -1, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2]


def test_round_even_moments_match_theory():
    for S in (1, 2, 4):
        # Enumerate all (q_parity, d) pairs uniformly
        vals = np.arange(2 ** (S + 1), dtype=np.int64)
        exact = vals / (2.0 ** S)
        rounded = round_shift(vals, S, mode="round_even").astype(float)
        err = rounded - exact
        assert np.isclose(err.mean(), theory.rounding_mean(S, "round_even"), atol=1e-12)
        assert np.isclose(err.var(), theory.rounding_var(S, "round_even"), atol=1e-12)


def test_round_even_eliminates_bias_energy():
    assert theory.bias_energy(256, "round_even", 16) == 0.0
    assert theory.bias_energy(256, "round", 16) > 0.0


# ---------------------------------------------------------------- 1-D Block Floating Point

@pytest.mark.parametrize("N", [8, 64, 1024])
def test_bfp_matches_float_at_high_precision(N):
    x = uniform_complex_noise(N, seed=10 + N)
    re, im, _ = quantize_complex(x, 28)
    xq = to_float(re, 28) + 1j * to_float(im, 28)
    res = fixed_fft_bfp(re, im, 28)
    assert res.overflow_count == 0
    assert np.max(np.abs(res.to_complex() - np.fft.fft(xq) / N)) < 1e-6


@pytest.mark.parametrize("mode", ["round", "round_even", "truncate"])
@pytest.mark.parametrize("N", [64, 1024])
def test_bfp_theory_matches_measurement(mode, N):
    B = 16
    sig = err = 0.0
    preds = []
    for t in range(12):
        x = uniform_complex_noise(N, seed=[200, N, t])
        re, im, _ = quantize_complex(x, B)
        xq = to_float(re, B) + 1j * to_float(im, B)
        res = fixed_fft_bfp(re, im, B, mode=mode)
        assert res.overflow_count == 0
        a, b = error_powers(res.to_complex(), np.fft.fft(xq) / N)
        sig += a
        err += b
        preds.append(theory.bfp_output_snr_db(B, N, mean_power(xq), res.stage_shifts, mode=mode))
    meas = db10(sig / err)
    assert abs(meas - float(np.mean(preds))) < 0.4


def test_bfp_beats_fixed_scaling_on_white_noise():
    N, B = 1024, 16
    x = uniform_complex_noise(N, seed=42)
    re, im, _ = quantize_complex(x, B)
    xq = to_float(re, B) + 1j * to_float(im, B)
    ref = np.fft.fft(xq) / N
    a1, b1 = error_powers(fixed_fft(re, im, B).to_complex(), ref)
    a2, b2 = error_powers(fixed_fft_bfp(re, im, B).to_complex(), ref)
    assert db10(a2 / b2) - db10(a1 / b1) > 12.0


def test_bfp_theory_reduces_to_fixed_scaling():
    for mode in ("round", "round_even", "truncate"):
        N = 256
        nu = N.bit_length() - 1
        fixed_pred = float(theory.fft_output_snr_db(16, N, 0.27, mode=mode))
        bfp_pred = theory.bfp_output_snr_db(16, N, 0.27, (1,) * nu, mode=mode)
        assert np.isclose(fixed_pred, bfp_pred, atol=1e-10)


# ---------------------------------------------------------------- 2-D Fixed-Point FFT & Deblurring

@pytest.mark.parametrize("N", [16, 64])
def test_fft2_fixed_and_bfp_match_float_at_high_precision(N):
    rng = np.random.default_rng(N)
    x = rng.uniform(-0.6, 0.6, (N, N)) + 1j * rng.uniform(-0.6, 0.6, (N, N))
    re, im, _ = quantize_complex(x, 26)
    xq = to_float(re, 26) + 1j * to_float(im, 26)
    ref = np.fft.fft2(xq) / (N * N)
    r_fix = fixed_fft2(re, im, 26)
    r_bfp = fixed_fft2_bfp(re, im, 26)
    assert r_fix.overflow_count == 0 and r_bfp.overflow_count == 0
    assert np.max(np.abs(r_fix.to_complex() - ref)) < 1e-5
    assert np.max(np.abs(r_bfp.to_complex() - ref)) < 1e-6


@pytest.mark.parametrize("mode", ["round", "truncate"])
def test_fft2_theory_matches_measurement(mode):
    N, B = 64, 16
    rng = np.random.default_rng(77)
    lim = 0.9 / np.sqrt(2)
    x = rng.uniform(-lim, lim, (N, N)) + 1j * rng.uniform(-lim, lim, (N, N))
    re, im, _ = quantize_complex(x, B)
    xq = to_float(re, B) + 1j * to_float(im, B)
    P = float(np.mean(np.abs(xq) ** 2))
    ref = np.fft.fft2(xq) / (N * N)

    r_fix = fixed_fft2(re, im, B, mode=mode)
    a, b = error_powers(r_fix.to_complex(), ref)
    assert abs(db10(a / b) - float(theory.fft2_output_snr_db(B, N, P, mode=mode))) < 0.3

    r_bfp = fixed_fft2_bfp(re, im, B, mode=mode)
    a2, b2 = error_powers(r_bfp.to_complex(), ref)
    pred_bfp = theory.fft2_bfp_output_snr_db(B, N, P, r_bfp.row_shifts, r_bfp.col_shifts, mode=mode)
    assert abs(db10(a2 / b2) - pred_bfp) < 0.3


def test_fixed_deblur_bfp_beats_fixed_at_12_bits():
    N, L = 128, 9
    sharp = make_test_image(N)
    H = motion_blur_otf(N, L)
    blurred = np.fft.ifft2(np.fft.fft2(sharp) * H).real
    G = np.conj(H) / (np.abs(H) ** 2 + 1e-4)
    flt = np.fft.ifft2(np.fft.fft2(blurred) * G).real
    rec_fix, _ = fixed_deblur_2d(blurred, H, 1e-4, 12, bfp=False)
    rec_bfp, _ = fixed_deblur_2d(blurred, H, 1e-4, 12, bfp=True)
    a1, b1 = error_powers(rec_fix, flt)
    a2, b2 = error_powers(rec_bfp, flt)
    assert db10(a2 / b2) > db10(a1 / b1) + 8.0


def test_fixed_correlate_bfp_beats_fixed_at_12_bits():
    pulse = tone_pulse()
    N = 1024
    rx = np.zeros(N)
    rx[100: 100 + pulse.size] += 0.8 * pulse
    rx[500: 500 + pulse.size] += 0.04 * pulse
    ref = float_correlate(rx, pulse)
    c_fix, _ = fixed_correlate(rx, pulse, 12, bfp=False)
    c_bfp, _ = fixed_correlate(rx, pulse, 12, bfp=True)
    a1, b1 = error_powers(c_fix, ref)
    a2, b2 = error_powers(c_bfp, ref)
    assert db10(a2 / b2) > db10(a1 / b1) + 10.0
