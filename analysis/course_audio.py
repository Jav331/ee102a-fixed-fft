"""Loader for the EE102A course recordings in data/ (gitignored; download from Canvas).

Format, as described in the homework handouts (hw6.pdf, hw7.pdf): plain ASCII,
one sample per line, amplitudes in [-1, 1). Every value sits on the 1/32768
grid, so the recordings are themselves 16-bit audio.

  file                samples  rate (Hz)  source
  c_major_chord.dat     12000     8820    HW7 problem 3: C4/E4/G4 piano chord
  cacophony.dat         90000    24000    HW7 problem 4: many piano keys at once
  pipe-organ.dat       219456     8000    HW6 problem 4 (week-1 class example)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class Recording:
    name: str
    filename: str
    fs: int
    n_samples: int
    notes_hz: tuple = ()  # reference frequencies from the handout


RECORDINGS = {
    "chord": Recording("chord", "c_major_chord.dat", 8820, 12000, (261.63, 329.63, 392.00)),
    "cacophony": Recording("cacophony", "cacophony.dat", 24000, 90000, (174.6, 220.0, 261.6)),
    "organ": Recording("organ", "pipe-organ.dat", 8000, 219456),
}


def available(name: str) -> bool:
    return (DATA / RECORDINGS[name].filename).exists()


def load(name: str, peak: float | None = None) -> tuple[np.ndarray, int]:
    """(samples, sample rate). peak: rescale so max |x| = peak, like an input gain stage."""
    rec = RECORDINGS[name]
    path = DATA / rec.filename
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: download {rec.filename} from Canvas into data/")
    x = np.loadtxt(path, dtype=np.float64)
    if x.shape != (rec.n_samples,):
        raise ValueError(f"{rec.filename}: expected {rec.n_samples} samples, got {x.shape}")
    if peak is not None:
        x = x * (peak / np.max(np.abs(x)))
    return x, rec.fs
