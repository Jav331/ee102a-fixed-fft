# How Many Bits Does an FFT Need?

EE102A (Signals and Systems I, Stanford, Fall 2026) final project.

A bit-accurate fixed-point radix-2 FFT, a quantization-noise model that predicts its
accuracy, and applications to the course recordings. **Report:**
[`report/report.pdf`](report/report.pdf) (8 pages, plus a one-page hardware appendix).

![Core result](report/figures/core_pair.png)

## Results in one paragraph

With B-bit words and a divide-by-2 after every stage, the output SNR follows
**SNR ≈ 6.02(B − 1) + 10·log10(3P) − 10·log10(N)** dB, where P is the mean input power:
each bit buys 6 dB, and each factor of 4 in N costs one bit. A noise model that counts the
datapath's actual rounding points (cheap ties in trivial butterflies, bias added coherently
by superposition, the real twiddle-ROM error) predicts the measurement to within 0.3 dB for
B ≥ 12, for both rounding and truncation. The textbook model is 1.2 dB off at small N and
about 10 dB off for truncation. Sparse spectra beat the model, because zero-valued
intermediates round exactly. The fixed output LSB caps SFDR at 6.02B − 13 dB, so a tone
60 dB below a strong one disappears unless B ≥ 13–14. A 1024-point FFT needs 16 bits for
60 dB and 22 bits for 96 dB.

Hardware (appendix): a SystemVerilog butterfly and unrolled 16- and 8-point FFTs match the
Python model bit for bit on 16,200 cocotb/Verilator vectors. In Yosys generic gates the
butterfly grows as B^1.9 and the FFT as B^1.6, while SNR grows linearly (6 dB/bit), so a dB
costs more at large B (on average about 560 gates from B = 8 to 16, 860 from 16 to 24).

| Target SNR | N = 256 | 1024 | 4096 | 65536 |
|---|---|---|---|---|
| 60 dB | 15 | 16 | 17 | 19 |
| 96 dB | 21 | 22 | 23 | 25 |

## Layout

```
fft/
  float_fft.py     radix-2 DIT reference FFT/IFFT, 2-D FFT, direct DFT
  quant.py         Q1.(B-1) quantize / saturate / round-shift (round half up, truncate)
  fixed_fft.py     bit-accurate fixed-point FFT (W^0 bypass, one rounding per output,
                   swap-trick inverse, optional unscaled inverse, exactness diagnostic)
  fixed_filter.py  B-bit complex multiply, overlap-add fast convolution, spectral masking
analysis/
  theory.py        the noise model: fft_output_snr_db, filter_snr_db
  signals.py       test signals      metrics.py  SNR, SFDR, weak-tone margin
  course_audio.py  loader for the Canvas .dat recordings
experiments/
  sweep.py         B x N x mode sweeps          -> results/*.csv
  audio.py         chord / organ / cacophony    -> results/*.csv|npz, results/audio/*.wav
make_figures.py    every figure                 -> report/figures/
rtl/
  butterfly.sv     SystemVerilog butterfly, bit-exact with fft.fixed_fft.butterfly
  gen_fft.py       generates a fully unrolled N-point FFT (twiddles from the Python ROM)
  test_rtl.py      cocotb + Verilator: RTL vs Python model, bit for bit
  synth.py         Yosys gate counts vs B        -> results/hw_cost.csv
report/            report.tex, report.pdf
tests/             149 pytest tests
```

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest                 # all tests (course-audio tests skip without data/)
.venv/bin/python -m experiments.sweep      # ~15 s
.venv/bin/python -m experiments.audio      # ~10 s, needs data/*.dat
.venv/bin/python make_figures.py
cd report && tectonic -X compile report.tex
```

Hardware stretch goal (needs Verilator, cocotb and Yosys):

```bash
.venv/bin/pip install cocotb
.venv/bin/python -m pytest rtl/            # RTL vs Python model, bit-exact (~20 s)
.venv/bin/python -m rtl.synth              # Yosys gate counts (slow: ~15 min)
```

The course recordings (`pipe-organ.dat`, `c_major_chord.dat`, `cacophony.dat`) come from
the EE102A Canvas page. Download them into `data/`. They are gitignored and not
redistributed. `results/` and `report/figures/` are committed, so the figures and report
rebuild without them.

## Listening

`python -m experiments.audio` writes WAV files to `results/audio/`. Each one is the
float reference or a fixed-point output at B = 8, 10, 12 or 16, all at the same gain:
- `organ_lowpass_*.wav`: 1 kHz low-pass of the organ
- `fmajor_*.wav`: F major extracted from the cacophony
