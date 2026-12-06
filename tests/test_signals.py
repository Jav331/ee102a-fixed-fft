import numpy as np

from analysis.signals import (chirp, mean_power, tone, two_tone, uniform_complex_noise,
                              white_noise)


def test_coherent_tone_lands_in_one_bin():
    N, k = 256, 17
    X = np.abs(np.fft.fft(tone(N, k, amplitude=0.5)))
    assert np.isclose(X[k], 0.5 * N / 2)
    others = np.delete(X, [k, N - k])
    assert others.max() < 1e-9


def test_two_tone_relative_level_and_peak():
    N = 4096
    x = two_tone(N, 451, 1187, rel_db=-60)
    X = np.abs(np.fft.fft(x))
    assert np.isclose(20 * np.log10(X[1187] / X[451]), -60, atol=1e-6)
    assert np.max(np.abs(x)) <= 0.9 + 1e-12


def test_uniform_complex_noise_bounds_and_power():
    x = uniform_complex_noise(1 << 16, seed=0, amplitude=0.9)
    assert np.max(np.abs(x)) < 0.9
    assert np.isclose(mean_power(x), 0.9**2 / 3, rtol=0.02)


def test_noise_is_reproducible():
    assert np.array_equal(uniform_complex_noise(64, seed=5), uniform_complex_noise(64, seed=5))


def test_white_noise_clipped():
    assert np.max(np.abs(white_noise(10000, rms=1.0, seed=1))) <= 0.9


def test_chirp_bounded():
    x = chirp(1024, 10, 400)
    assert x.shape == (1024,) and np.max(np.abs(x)) <= 0.9
