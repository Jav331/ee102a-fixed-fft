import numpy as np
import pytest
from scipy.signal import firwin

from analysis.metrics import snr_db
from analysis.theory import active_fraction, filter_snr_db
from fft.fixed_filter import (band_mask, complex_multiply, fixed_fast_convolve, fixed_spectral_mask,
                              float_fast_convolve, response_rom, scale_filter)
from fft.float_fft import fft
from fft.quant import quantize_complex, to_float


def test_complex_multiply_exact_cases():
    # (0.5 + 0.25j) * (0.5 - 0.5j) = 0.375 - 0.125j, all exact in Q1.7
    ar, ai, _ = quantize_complex(np.array([0.5 + 0.25j]), 8)
    br, bi, _ = quantize_complex(np.array([0.5 - 0.5j]), 8)
    pr, pi, n = complex_multiply(ar, ai, br, bi, 8)
    assert (pr[0], pi[0], n) == (48, -16, 0)


def test_complex_multiply_saturates_minus_one_squared():
    m1 = np.array([-128])
    pr, _, n = complex_multiply(m1, np.array([0]), m1, np.array([0]), 8)
    assert pr[0] == 127 and n == 1  # (-1)(-1) = +1 does not fit


def test_scale_filter_and_rom_guard():
    h = scale_filter(firwin(65, 0.2), 256)
    assert np.isclose(np.max(np.abs(fft(np.r_[h, np.zeros(191)]))), 0.999)
    with pytest.raises(ValueError):
        response_rom(np.array([1.0 + 0j]), 12)


def test_float_overlap_add_is_exact_convolution():
    rng = np.random.default_rng(0)
    x, h = rng.uniform(-0.9, 0.9, 5000), firwin(33, 0.3)
    assert snr_db(float_fast_convolve(x, h, 128), np.convolve(x, h)) > 250


@pytest.mark.parametrize("N", [128, 512])
def test_fixed_fast_convolution_converges_to_direct(N):
    rng = np.random.default_rng(N)
    x = rng.uniform(-0.9, 0.9, 3000)
    h = scale_filter(firwin(33, 0.3), N)
    r = fixed_fast_convolve(x, h, 24, N)
    assert r.y.shape == (3000 + 32,) and r.overflow_count == 0
    assert snr_db(r.y, np.convolve(x, h)) > 90


def test_fast_convolution_rejects_small_fft():
    with pytest.raises(ValueError):
        fixed_fast_convolve(np.zeros(10), np.ones(65) / 100, 12, 64)


def test_band_mask_is_conjugate_symmetric():
    keep = band_mask(1024, 8000, (500.0, 1200.0), 20.0)
    assert keep.sum() > 0 and np.array_equal(keep[1:], keep[1:][::-1])
    assert not keep[0]


def test_spectral_mask_output_is_real_and_close_to_float():
    rng = np.random.default_rng(1)
    x = rng.uniform(-0.9, 0.9, 4096)
    keep = band_mask(4096, 8000, (700.0,), 50.0)
    ideal = np.fft.ifft(np.fft.fft(x) * keep).real
    assert snr_db(fixed_spectral_mask(x, keep, 24).y, ideal) > 80


def test_active_fraction():
    N = 64
    assert active_fraction(np.ones(N, bool), 3) == 1.0
    one = np.zeros(N, bool)
    one[5] = True  # a single nonzero bin touches one residue class at every stage
    assert [active_fraction(one, s) for s in (1, 6)] == [1 / 32, 1.0]


def test_filter_theory_tracks_measurement():
    rng = np.random.default_rng(2)
    x = rng.uniform(-0.9, 0.9, 20000)
    N, B = 512, 14
    h = scale_filter(firwin(65, 0.25), N)
    L = N - len(h) + 1
    Hr, Hi = response_rom(fft(np.r_[h, np.zeros(N - len(h))]), B)
    Hq = to_float(Hr, B) + 1j * to_float(Hi, B)
    xq = to_float(quantize_complex(x, B)[0], B)
    ref = np.zeros(len(x) + N)
    for st in range(0, len(x), L):
        blk = np.zeros(N)
        seg = xq[st:st + L]
        blk[:len(seg)] = seg
        ref[st:st + N] += np.fft.ifft(np.fft.fft(blk) * Hq).real
    ref = ref[: len(x) + len(h) - 1]
    meas = snr_db(fixed_fast_convolve(x, h, B, N).y, ref)
    assert abs(meas - filter_snr_db(B, N, float(np.mean(ref**2)), Hq, hop=L)) < 2.0
