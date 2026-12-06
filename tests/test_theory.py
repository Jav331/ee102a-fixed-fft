"""The derived noise model must predict the measured SNR of the real datapath."""

import numpy as np
import pytest

from analysis.metrics import db10, error_powers
from analysis.signals import mean_power, uniform_complex_noise
from analysis.theory import (bias_energy, fft_output_snr_db, ideal_quantization_snr_db,
                             oppenheim_schafer_snr_db, random_noise_energy, rounding_mean,
                             rounding_var, trivial_fraction)
from fft.fixed_fft import fixed_fft
from fft.quant import quantize_complex, to_float


def measured_snr(N, B, mode, trials=20, Bw=None):
    s = e = p = 0.0
    for t in range(trials):
        x = uniform_complex_noise(N, seed=[N, B, t])
        re, im, _ = quantize_complex(x, B)
        r = fixed_fft(re, im, B, mode=mode, twiddle_bits=Bw)
        xq = to_float(re, B) + 1j * to_float(im, B)
        a, b = error_powers(r.to_complex(), np.fft.fft(xq) / N)
        s, e, p = s + a, e + b, p + mean_power(xq)
    return db10(s / e), p / trials


@pytest.mark.parametrize("mode", ["round", "truncate"])
@pytest.mark.parametrize("N", [64, 1024])
@pytest.mark.parametrize("B", [12, 18])
def test_theory_matches_measurement(mode, N, B):
    meas, P = measured_snr(N, B, mode)
    assert abs(meas - fft_output_snr_db(B, N, P, mode)) < 0.3


def test_textbook_model_misses_truncation_bias():
    meas, P = measured_snr(1024, 14, "truncate")
    assert oppenheim_schafer_snr_db(14, 1024, P) - meas > 6


def test_rounding_error_moments():
    # brute force over every value of S dropped bits
    for S in (1, 2, 5):
        d = np.arange(2**S)
        e_round = np.where(d < 2 ** (S - 1), -d, 2**S - d) / 2**S
        e_trunc = -d / 2**S
        assert np.isclose(e_round.mean(), rounding_mean(S, "round"))
        assert np.isclose(e_trunc.mean(), rounding_mean(S, "truncate"))
        assert np.isclose(e_round.var(), rounding_var(S)) and np.isclose(e_trunc.var(), rounding_var(S))


def test_model_pieces():
    assert [trivial_fraction(s) for s in (1, 2, 3, 4, 5)] == [1, 1, 0.5, 0.25, 0.125]
    # all-uniform limit reproduces Oppenheim & Schafer: N D^2/3 (1 - 1/N), in D^2 units
    assert np.isclose(random_noise_energy(2, 30), 2 * 2 * rounding_var(1))
    assert bias_energy(256, "truncate", 16) > 10 * bias_energy(256, "round", 16)
    assert np.isclose(ideal_quantization_snr_db(16), 98.08)


def test_snr_falls_about_3db_per_doubling():
    # slightly under 3 dB at small N (trivial butterflies add less noise), -> 3 dB as N grows
    d = np.diff(fft_output_snr_db(16, np.array([256, 512, 1024, 2048, 4096]), 0.27))
    assert np.all((d > -3.0) & (d < -2.75)) and np.all(np.diff(d) < 0)


def test_broadcasting():
    out = fft_output_snr_db(np.arange(8, 25), 1024, 0.27)
    assert out.shape == (17,) and np.all(np.diff(out) > 5.5)
    assert isinstance(fft_output_snr_db(16, 1024, 0.27), float)
