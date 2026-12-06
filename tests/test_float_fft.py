import numpy as np
import pytest

from fft.float_fft import (bit_reverse_indices, dft_direct, fft, fft2, ifft, ifft2,
                           is_power_of_two)

SIZES = [1 << p for p in range(0, 13)]  # 1 .. 4096


def rel_err(a, b):
    return np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)


@pytest.mark.parametrize("N", SIZES)
def test_matches_numpy(N):
    rng = np.random.default_rng(N)
    x = rng.normal(size=N) + 1j * rng.normal(size=N)
    assert rel_err(fft(x), np.fft.fft(x)) < 1e-12


@pytest.mark.parametrize("N", SIZES)
def test_inverse_matches_numpy_and_round_trips(N):
    rng = np.random.default_rng(N + 1)
    X = rng.normal(size=N) + 1j * rng.normal(size=N)
    assert rel_err(ifft(X), np.fft.ifft(X)) < 1e-12
    assert rel_err(ifft(fft(X)), X) < 1e-12


def test_real_input():
    x = np.random.default_rng(0).normal(size=1024)
    assert rel_err(fft(x), np.fft.fft(x)) < 1e-12


def test_bit_reverse_n8():
    assert bit_reverse_indices(8).tolist() == [0, 4, 2, 6, 1, 5, 3, 7]


@pytest.mark.parametrize("N", [2, 16, 1024])
def test_bit_reverse_is_an_involution(N):
    p = bit_reverse_indices(N)
    assert np.array_equal(p[p], np.arange(N))


@pytest.mark.parametrize("N", [0, 3, 6, 100, 1000])
def test_rejects_non_power_of_two(N):
    assert not is_power_of_two(N)
    with pytest.raises(ValueError):
        fft(np.zeros(N))


def test_direct_dft_agrees():
    x = np.random.default_rng(1).normal(size=64) + 0j
    assert rel_err(dft_direct(x), fft(x)) < 1e-12


def test_batched_last_axis():
    x = np.random.default_rng(2).normal(size=(5, 128))
    assert rel_err(fft(x), np.fft.fft(x, axis=-1)) < 1e-12


def test_fft2_matches_numpy_and_round_trips():
    x = np.random.default_rng(3).normal(size=(32, 64))
    assert rel_err(fft2(x), np.fft.fft2(x)) < 1e-12
    assert rel_err(ifft2(fft2(x)), x) < 1e-12
