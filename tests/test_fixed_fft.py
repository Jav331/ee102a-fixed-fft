"""Tests for the bit-accurate fixed-point FFT (fft/fixed_fft.py)."""

import numpy as np
import pytest

from analysis.metrics import error_powers, db10
from analysis.signals import tone, uniform_complex_noise
from fft.fixed_fft import fixed_fft, twiddle_rom
from fft.quant import int_range, lsb, quantize, quantize_complex, to_float


def run(impl, x, B, **kw):
    """Quantize complex x to B bits, run fixed_fft, return (result, quantized x as floats)."""
    x = np.asarray(x, dtype=complex)
    re, _ = impl(quantize, x.real, B)
    im, _ = impl(quantize, x.imag, B)
    res = impl(fixed_fft, re, im, B, **kw)
    return res, to_float(re, B) + 1j * to_float(im, B)


def snr_vs_float(impl, N, B, mode="round", seeds=range(5)):
    """Arithmetic-only SNR: fixed output vs float FFT of the same quantized input."""
    sig = err = 0.0
    for s in seeds:
        res, xq = run(impl, uniform_complex_noise(N, seed=s), B, mode=mode)
        a, b = error_powers(res.to_complex(), np.fft.fft(xq) / N)
        sig, err = sig + a, err + b
    return db10(sig / err)


@pytest.mark.parametrize("N", [8, 256])
@pytest.mark.parametrize("Bw", [8, 16])
def test_twiddle_rom(impl, N, Bw):
    wr, wi = impl(twiddle_rom, N, Bw)
    assert wr.shape == wi.shape == (N // 2,)
    assert wr.dtype == wi.dtype == np.int64
    lo, hi = int_range(Bw)
    assert wr.min() >= lo and wr.max() <= hi and wi.min() >= lo and wi.max() <= hi
    k = np.arange(N // 2)
    # within 1 LSB: allows W^0 = 1 to saturate to 1 - LSB
    assert np.max(np.abs(to_float(wr, Bw) - np.cos(2 * np.pi * k / N))) <= lsb(Bw)
    assert np.max(np.abs(to_float(wi, Bw) + np.sin(2 * np.pi * k / N))) <= lsb(Bw)


@pytest.mark.parametrize("N", [2, 8, 64, 1024])
def test_forward_matches_float_at_high_precision(impl, N):
    res, xq = run(impl, uniform_complex_noise(N, seed=N), 30)
    assert res.re.dtype == np.int64 and res.re.shape == (N,)
    assert res.overflow_count == 0
    assert np.max(np.abs(res.to_complex() - np.fft.fft(xq) / N)) < 1e-7


@pytest.mark.parametrize("N", [8, 1024])
def test_inverse_matches_float_at_high_precision(impl, N):
    X = uniform_complex_noise(N, seed=N + 1)
    res, Xq = run(impl, X, 30, inverse=True)
    assert res.overflow_count == 0
    assert np.max(np.abs(res.to_complex() - np.fft.ifft(Xq))) < 1e-7


@pytest.mark.parametrize("B", [8, 12, 16, 24])
@pytest.mark.parametrize("N", [64, 1024])
@pytest.mark.parametrize("mode", ["round", "truncate"])
def test_no_overflow_with_per_stage_scaling(impl, B, N, mode):
    for x in (uniform_complex_noise(N, seed=B), tone(N, N / 8 + 0.37), tone(N, 3, complex_=True)):
        res, _ = run(impl, x, B, mode=mode)
        assert res.overflow_count == 0


def test_snr_gains_about_6db_per_bit(impl):
    gain = snr_vs_float(impl, 1024, 16) - snr_vs_float(impl, 1024, 12)
    assert 20 < gain < 28  # 4 bits ~ 24 dB


def test_snr_falls_as_n_grows(impl):
    loss = snr_vs_float(impl, 256, 14) - snr_vs_float(impl, 4096, 14)
    assert loss > 6  # theory: ~3 dB per doubling, 4 doublings ~ 12 dB


def test_truncation_noisier_than_rounding(impl):
    assert snr_vs_float(impl, 1024, 12, "round") > snr_vs_float(impl, 1024, 12, "truncate") + 3


# ---------------------------------------------------------------- golden values (hand-checked)
# These pin the exact bit-level behaviour; an RTL implementation must reproduce them.

@pytest.mark.parametrize("mode,expect", [("round", ([2, 2], [-1, -1])), ("truncate", ([1, 1], [-2, -2]))])
def test_two_point_ties(mode, expect):
    # N=2: top = (a+b)/2, bot = (a-b)/2, one rounding each. 3/2 and -3/2 are ties.
    pos = fixed_fft(np.array([3, 0]), np.array([0, 0]), 8, mode=mode)
    neg = fixed_fft(np.array([-3, 0]), np.array([0, 0]), 8, mode=mode)
    assert pos.re.tolist() == expect[0] and neg.re.tolist() == expect[1]


def test_four_point_impulses_are_exact():
    # x = 0.5 * delta[n-1]: X[k]/N = 0.125 * W^k = 16 LSB * (1, -j, -1, j)
    r = fixed_fft(np.array([0, 64, 0, 0]), np.zeros(4, dtype=np.int64), 8)
    assert r.re.tolist() == [16, 0, -16, 0] and r.im.tolist() == [0, -16, 0, 16]
    assert r.overflow_count == 0


def test_w0_rom_entry_saturates_but_is_bypassed():
    wr, wi = twiddle_rom(8, 8)
    assert wr[0] == 127 and wi[0] == 0  # 1.0 does not fit
    # a DC input passes through the W = 1 path exactly: DC bin = mean of x
    r = fixed_fft(np.full(8, 64), np.zeros(8, dtype=np.int64), 8)
    assert r.re.tolist() == [64, 0, 0, 0, 0, 0, 0, 0]


# ---------------------------------------------------------------- inverse, scaling, guards

@pytest.mark.parametrize("N", [16, 512])
def test_forward_then_inverse_returns_x_over_n(N):
    x = uniform_complex_noise(N, seed=3)
    re, im, _ = quantize_complex(x, 24)
    F = fixed_fft(re, im, 24)
    back = fixed_fft(F.re, F.im, 24, inverse=True).to_complex()
    assert np.max(np.abs(back - (to_float(re, 24) + 1j * to_float(im, 24)) / N)) < 1e-5


def test_unscaled_inverse_is_n_times_ifft():
    N, B = 64, 24
    X = uniform_complex_noise(N, seed=4, amplitude=0.9 / N)  # small enough that N*ifft fits
    re, im, _ = quantize_complex(X, B)
    r = fixed_fft(re, im, B, inverse=True, scale=False)
    Xq = to_float(re, B) + 1j * to_float(im, B)
    assert r.overflow_count == 0
    assert np.max(np.abs(r.to_complex() - N * np.fft.ifft(Xq))) < 1e-5


def test_unscaled_overflow_is_counted_not_wrapped():
    r = fixed_fft(np.full(8, 100), np.zeros(8, dtype=np.int64), 8, scale=False)
    assert r.overflow_count > 0 and r.re.max() == 127  # 800 saturates to 127


def test_rejects_out_of_range_and_bad_length():
    with pytest.raises(ValueError):
        fixed_fft(np.array([200, 0]), np.array([0, 0]), 8)
    with pytest.raises(ValueError):
        fixed_fft(np.zeros(6, dtype=np.int64), np.zeros(6, dtype=np.int64), 8)


def test_stage_exact_diagnostic():
    N = 256
    re, im, _ = quantize_complex(uniform_complex_noise(N, seed=1), 16)
    r = fixed_fft(re, im, 16)
    assert len(r.stage_exact) == 8
    # stage 1 is all trivial butterflies: about half the halvings are exact (even sums)
    assert 0.4 < r.stage_exact[0] < 0.6
    assert r.stage_exact[-1] < 0.1  # mostly non-trivial products: almost never exact
