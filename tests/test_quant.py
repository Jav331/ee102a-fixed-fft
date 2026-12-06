"""Tests for the quantization primitives (fft/quant.py)."""

import numpy as np
import pytest

from fft.quant import int_range, lsb, quantize, round_shift, saturate, to_float


def test_format_helpers():
    assert int_range(8) == (-128, 127)
    assert lsb(8) == 2**-7
    assert to_float([-128, 64], 8).tolist() == [-1.0, 0.5]


def test_saturate(impl):
    q, n = impl(saturate, np.array([-200, -128, 0, 127, 128, 500]), 8)
    assert q.tolist() == [-128, -128, 0, 127, 127, 127]
    assert n == 3
    assert q.dtype == np.int64


@pytest.mark.parametrize("mode", ["round", "truncate"])
def test_quantize_saturates_and_counts(impl, mode):
    q, n = impl(quantize, np.array([1.0, -1.0, 2.0, -3.0, 0.0]), 8, mode)
    assert q.tolist() == [127, -128, 127, -128, 0]
    assert n == 3  # 1.0 is out of range too: Q1.7 tops out at 1 - 2**-7
    assert q.dtype == np.int64


@pytest.mark.parametrize("B", [4, 8, 12, 16, 24, 30])
def test_quantize_round_error_within_half_lsb(impl, B):
    x = np.random.default_rng(B).uniform(-1.0, 1.0 - lsb(B), 5000)  # stays in range
    q, n = impl(quantize, x, B, "round")
    assert n == 0
    assert np.max(np.abs(to_float(q, B) - x)) <= lsb(B) / 2 * (1 + 1e-9)


@pytest.mark.parametrize("B", [4, 8, 12, 16, 24, 30])
def test_quantize_truncate_is_floor(impl, B):
    x = np.random.default_rng(B + 100).uniform(-1.0, 1.0 - lsb(B), 5000)
    q, n = impl(quantize, x, B, "truncate")
    err = x - to_float(q, B)
    assert n == 0
    assert np.all(err >= -1e-15) and np.all(err < lsb(B))  # toward -inf, even for negatives


def test_quantize_exact_values_unchanged(impl):
    q, _ = impl(quantize, np.array([-1.0, -0.5, 0.25, 0.75]), 8, "round")
    assert q.tolist() == [-128, -64, 32, 96]


@pytest.mark.parametrize("shift", [0, 1, 5, 15])
def test_round_shift_round(impl, shift):
    v = np.random.default_rng(shift).integers(-(1 << 40), 1 << 40, 5000)
    out = impl(round_shift, v, shift, "round")
    assert out.dtype == np.int64
    assert np.max(np.abs(out - v / 2.0**shift)) <= 0.5


@pytest.mark.parametrize("shift", [0, 1, 5, 15])
def test_round_shift_truncate_is_arithmetic_shift(impl, shift):
    v = np.random.default_rng(shift + 7).integers(-(1 << 40), 1 << 40, 5000)
    out = impl(round_shift, v, shift, "truncate")
    assert np.array_equal(out, v >> shift)


def test_round_shift_negative_examples(impl):
    v = np.array([-5, -4, -3, 3, 4, 5])
    assert impl(round_shift, v, 1, "truncate").tolist() == [-3, -2, -2, 1, 2, 2]
    out = impl(round_shift, v, 1, "round")
    assert out[[1, 4]].tolist() == [-2, 2]  # exact halvings
    assert np.all(np.abs(out - v / 2) <= 0.5)  # ties (+-5/2, +-3/2) may go either way


def test_quantize_rejects_complex_and_bad_mode():
    with pytest.raises(TypeError):
        quantize(np.array([0.1 + 0.2j]), 8)
    with pytest.raises(ValueError):
        quantize(np.array([0.1]), 8, "nearest")


def test_round_is_half_up_and_truncate_is_floor():
    v = np.array([-5, -3, 3, 5])  # all ties when halved
    assert round_shift(v, 1, "round").tolist() == [-2, -1, 2, 3]
    assert round_shift(v, 1, "truncate").tolist() == [-3, -2, 1, 2]


def test_quantize_complex():
    from fft.quant import quantize_complex
    re, im, n = quantize_complex(np.array([0.5 + 0.25j, -1.0 - 0.5j, 1.0 + 0j]), 8)
    assert re.tolist() == [64, -128, 127] and im.tolist() == [32, -64, 0] and n == 1
