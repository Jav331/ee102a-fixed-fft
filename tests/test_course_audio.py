"""Course recordings: skipped when data/ is absent (the files are not redistributed)."""

import numpy as np
import pytest

from analysis import course_audio


@pytest.mark.parametrize("name", list(course_audio.RECORDINGS))
def test_recording_matches_handout(name):
    if not course_audio.available(name):
        pytest.skip(f"{course_audio.RECORDINGS[name].filename} not in data/")
    rec = course_audio.RECORDINGS[name]
    x, fs = course_audio.load(name)
    assert fs == rec.fs and x.shape == (rec.n_samples,)
    assert np.max(np.abs(x)) <= 1.0
    q = x * 32768
    assert np.allclose(q, np.round(q), atol=0.02)  # 16-bit source


def test_peak_normalization():
    if not course_audio.available("chord"):
        pytest.skip("c_major_chord.dat not in data/")
    x, _ = course_audio.load("chord", peak=0.9)
    assert np.isclose(np.max(np.abs(x)), 0.9)


def test_missing_file_message(monkeypatch, tmp_path):
    monkeypatch.setattr(course_audio, "DATA", tmp_path)
    with pytest.raises(FileNotFoundError, match="Canvas"):
        course_audio.load("organ")
