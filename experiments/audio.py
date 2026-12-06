"""Fixed-point FFT applications on the course recordings -> results/.

    python -m experiments.audio            # ~1 minute; needs data/*.dat
    python -m experiments.audio --quick

Experiments (each recording is scaled to a 0.9 peak first, like an input gain stage):
  chord     C-major chord (HW7 #3): 8192-point Hann-windowed spectrum at several B,
            compared with float -> results/chord_spectra.npz
  organ     pipe organ (HW6 #4): 129-tap 1 kHz low-pass FIR by overlap-add fast
            convolution, N = 256/1024/4096, against np.convolve -> results/fastconv.csv,
            plus output spectra -> results/organ_psd.npz
  fmajor    cacophony (HW7 #4): extract the F-major chord (174.6/220/261.6 Hz, +/-5 Hz)
            with one 65536-point FFT and a brick-wall mask -> results/fmajor.csv

WAV files for listening go to results/audio/ (gitignored): the float reference
and the fixed-point outputs at a few word lengths, all with the same gain so
the added noise is directly comparable.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import firwin, welch

from analysis import course_audio
from analysis.metrics import snr_db
from analysis.theory import filter_snr_db
from fft.fixed_fft import fixed_fft
from fft.fixed_filter import (band_mask, fixed_fast_convolve, fixed_spectral_mask,
                              float_fast_convolve, response_rom, scale_filter)
from fft.float_fft import fft, ifft
from fft.quant import quantize_complex, to_float

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PEAK = 0.9

ORGAN_CUTOFF_HZ, ORGAN_TAPS = 1000.0, 129
FMAJOR_HZ, FMAJOR_HALF_WIDTH = (174.6, 220.0, 261.6), 5.0


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)")


def write_wavs(out_dir: Path, stem: str, fs: int, versions: dict[str, np.ndarray]) -> None:
    """float32 WAVs. The filter outputs share one gain, set by the loudest of them, so their
    noise levels compare directly and nothing clips. The unfiltered input is normalized on its own."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gain = 0.9 / max(np.max(np.abs(y)) for tag, y in versions.items() if tag != "input")
    for tag, y in versions.items():
        g = 0.9 / np.max(np.abs(y)) if tag == "input" else gain
        wavfile.write(out_dir / f"{stem}_{tag}.wav", fs, (y * g).astype(np.float32))
    print(f"wrote results/audio/{stem}_*.wav ({len(versions)} files)")


def db20(x) -> np.ndarray:
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


# ---------------------------------------------------------------- chord spectra

def chord_spectra(Bs, out: Path) -> None:
    x, fs = course_audio.load("chord", peak=PEAK)
    N = 8192
    seg = x[:N] * np.hanning(N)
    f = np.arange(N // 2 + 1) * fs / N
    spectra = {"float": db20(fft(seg)[: N // 2 + 1] / N)}
    for B in Bs:
        re, im, _ = quantize_complex(seg, B)
        spectra[f"B{B}"] = db20(fixed_fft(re, im, B).to_complex()[: N // 2 + 1])
    np.savez(out / "chord_spectra.npz", f=f, fs=fs, N=N, notes=course_audio.RECORDINGS["chord"].notes_hz,
             Bs=np.array(Bs), **spectra)
    print(f"wrote results/chord_spectra.npz (B = {list(Bs)})")


# ---------------------------------------------------------------- organ fast convolution

def organ_fastconv(Bs, Ns, seconds: float, out: Path, wav_Bs) -> None:
    x_full, fs = course_audio.load("organ", peak=PEAK)
    x = x_full[: int(seconds * fs)]
    h0 = firwin(ORGAN_TAPS, ORGAN_CUTOFF_HZ, fs=fs)
    rows = []
    for N in Ns:
        h = scale_filter(h0, N)
        M, L = len(h), N - len(h) + 1
        ideal = np.convolve(x, h)  # direct convolution, unquantized
        flt = float_fast_convolve(x, h, N)
        for B in Bs:
            xq = to_float(quantize_complex(x, B)[0], B)
            Hr, Hi = response_rom(fft(np.concatenate([h, np.zeros(N - M)])), B)
            Hq = to_float(Hr, B) + 1j * to_float(Hi, B)
            ref = _float_ola(xq, Hq, N, M)  # same quantized x and H, exact arithmetic
            r = fixed_fast_convolve(x, h, B, N)
            rows.append(dict(N=N, B=B, taps=M, hop=L,
                             snr_arith_db=snr_db(r.y, ref), snr_total_db=snr_db(r.y, ideal),
                             theory_db=filter_snr_db(B, N, float(np.mean(ref**2)), Hq, hop=L),
                             float_ola_vs_direct_db=snr_db(flt, ideal),
                             stopband_atten_db=stopband_attenuation(x, r.y, fs),
                             overflows=r.overflow_count))
    write_csv(out / "fastconv.csv", rows)

    # spectra of the filtered organ (N = 1024) and WAVs for listening
    N = 1024
    h = scale_filter(h0, N)
    psd = {}
    f, psd["input"] = welch(x, fs, nperseg=2048)
    psd["float"] = welch(np.convolve(x, h), fs, nperseg=2048)[1]
    wav = {"input": x, "float": np.convolve(x, h)}
    for B in sorted(set(wav_Bs) | {8, 12, 16}):
        y = fixed_fast_convolve(x, h, B, N).y
        psd[f"B{B}"] = welch(y, fs, nperseg=2048)[1]
        if B in wav_Bs:
            wav[f"B{B}"] = y
    np.savez(out / "organ_psd.npz", f=f, fs=fs, cutoff=ORGAN_CUTOFF_HZ, **psd)
    print("wrote results/organ_psd.npz")
    write_wavs(out / "audio", "organ_lowpass", fs, wav)


def _float_ola(xq, Hq, N, M):
    L = N - M + 1
    y = np.zeros(len(xq) + N)
    for st in range(0, len(xq), L):
        blk = np.zeros(N)
        seg = xq[st:st + L]
        blk[:len(seg)] = seg
        y[st:st + N] += ifft(fft(blk) * Hq).real
    return y[: len(xq) + M - 1]


def stopband_attenuation(x, y, fs, edge_hz: float = 1300.0) -> float:
    """dB by which the stopband (f > edge) power of the output sits below the input's."""
    f, Px = welch(x, fs, nperseg=2048)
    _, Py = welch(y[: len(x)], fs, nperseg=2048)
    band = f > edge_hz
    return float(10 * np.log10(Px[band].mean() / Py[band].mean()))


# ---------------------------------------------------------------- F major from the cacophony

def fmajor(Bs, out: Path, wav_Bs) -> None:
    c, fs = course_audio.load("cacophony", peak=PEAK)
    N = 65536
    c = c[:N]
    keep = band_mask(N, fs, FMAJOR_HZ, FMAJOR_HALF_WIDTH)
    ideal = ifft(fft(c) * keep).real
    rows, wav = [], {"input": c, "float": ideal}
    for B in Bs:
        cq = to_float(quantize_complex(c, B)[0], B)
        ref = ifft(fft(cq) * keep).real
        r = fixed_spectral_mask(c, keep, B)
        rows.append(dict(N=N, B=B, kept_bins=int(keep.sum()),
                         snr_arith_db=snr_db(r.y, ref), snr_total_db=snr_db(r.y, ideal),
                         theory_db=filter_snr_db(B, N, float(np.mean(ref**2)), keep.astype(float),
                                                 multiply=False),
                         overflows=r.overflow_count))
        if B in wav_Bs:
            wav[f"B{B}"] = r.y
    write_csv(out / "fmajor.csv", rows)
    write_wavs(out / "audio", "fmajor", fs, wav)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args(argv)
    missing = [n for n in course_audio.RECORDINGS if not course_audio.available(n)]
    if missing:
        print(f"missing course audio {missing}: download the .dat files from Canvas into data/",
              file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    if args.quick:
        chord_spectra((8, 16), args.out)
        organ_fastconv((10, 16), (256,), 2.0, args.out, wav_Bs=(10,))
        fmajor((12, 16), args.out, wav_Bs=(12,))
    else:
        chord_spectra((8, 10, 12, 16), args.out)
        organ_fastconv((8, 10, 12, 14, 16, 18, 20, 24), (256, 1024, 4096), 10.0, args.out,
                       wav_Bs=(8, 10, 12, 16))
        fmajor((8, 10, 12, 14, 16, 18, 20, 24), args.out, wav_Bs=(8, 10, 12, 16))
    return 0


if __name__ == "__main__":
    sys.exit(main())
