# How Many Bits Does an FFT Need?

EE102A (Signals and Systems I, Stanford, Fall 2026) two-person final project — **Javed Chowdhury & Adam Alhousiki**.

A bit-accurate fixed-point radix-2 FFT framework (1-D and 2-D, fixed per-stage scaling and Block Floating Point, round-half-up / convergent round-half-to-even / truncation), exact quantization-noise models that predict measured SNR to within 0.4 dB for round/truncate (and 0.72 dB for round_even), and applications to course audio filtering, pulse/FMCW radar altimetry, and 2-D motion deblurring.

**Report:** [`report/report.pdf`](report/report.pdf)

![Core result](report/figures/core_pair.png)

## Key Results

- **1-D Fixed Scaling:** With $B$-bit words and divide-by-2 after every stage,
  $\mathrm{SNR} \approx 6.02(B - 1) + 10\log_{10}(3P) - 10\log_{10}N\ \mathrm{dB}$.
  Counting actual rounding points (trivial butterflies, coherent bias by superposition, real twiddle ROM) matches measurements within 0.34 dB for `round`/`truncate` (and 0.45 dB for `round_even`) for $B \ge 12$.
- **Block Floating Point (BFP) & Convergent Rounding:** Conditional per-stage scaling shifts on only ~half the stages for wideband signals, turning the polynomial $-10\log_{10}N$ loss into logarithmic $-10\log_{10}(\log_2 N)$ and saving **21.2 dB (3.5 bits)** at $N=4096$. Convergent rounding (`round_even`) eliminates trivial-butterfly tie bias ($E_{\mathrm{bias}}=0$), adding +0.7–1.2 dB. On a $-60\ \mathrm{dB}$ weak tone under an 8-tone jammer ($N=1024$), BFP cuts the required word length from $B=15$ to $B=12$ (**3 bits saved**).
- **Audio Filtering (HW6/HW7):** Overlap-add organ low-pass and 65536-point F-major spectral extraction from the cacophony, matched by an extended active-block filter noise model within 1.8 dB.
- **Radar / Acoustic Altimetry (Weeks 4, 8, 9):** Fixed-point $N=4096$ pulse matched-filter correlation ($\mathrm{IDFT}(S \cdot R^*)$) with 3-point parabolic interpolation and FMCW swept-frequency beat-FFT processing. BFP boosts pulse correlation SNR by **+27.7 dB (4.6 bits)**, achieving 100% detection and $0.17\ \mathrm{mm}$ RMS error at $B=12$ (vs. $B=16$ for fixed scaling), and adds $+10.7\ \mathrm{dB}$ weak-wall margin in FMCW at $B=12$.
- **2-D FFT & Motion Deblurring (Extending HW8):** Fixed-scaling 2-D $N \times N$ FFTs suffer double the 1-D penalty ($-20\log_{10}N\ \mathrm{dB}$, 1 full bit per doubling of $N$), verified at $B=16$ to within 0.13 dB for `round`/`truncate` (0.03 dB for $N \ge 64$, and 0.51 dB for `round_even` at $16 \times 16$). Global 2-D BFP saves **31.0 dB (5.1 bits)** at $256 \times 256$ and extends HW8's 2-D FFT convolution to 12-bit near-exact motion deblurring ($128 \times 128$, $L=9$ box blur), staying sharp where fixed scaling explodes near $\mathrm{sinc}$ zeros ($+12.8\ \mathrm{dB}$ vs. $-3.1\ \mathrm{dB}$).
- **Hardware (Appendix A):** SystemVerilog butterfly and unrolled 16- and 8-point FFTs verified bit-for-bit on 16,200 cocotb/Verilator vectors; Yosys gate counts scale as $B^{1.9}$ (butterfly) and $B^{1.6}$ (16-pt FFT).

## Layout

```
fft/
  float_fft.py     radix-2 DIT reference FFT/IFFT, 2-D FFT, direct DFT
  quant.py         Q1.(B-1) quantize / saturate / round-shift (round, round_even, truncate)
  fixed_fft.py     bit-accurate 1-D fixed-point FFT (fixed scaling & Block Floating Point)
  fixed_fft2.py    bit-accurate 2-D fixed-point FFT (fixed scaling & global 2-D BFP)
  fixed_filter.py  B-bit complex multiply, overlap-add fast convolution, spectral masking
analysis/
  theory.py        exact noise models: 1-D fixed, 1-D BFP, 2-D fixed/BFP, filter SNR
  signals.py       test signals      metrics.py  SNR, SFDR, weak-tone margin
  course_audio.py  loader for the Canvas .dat recordings
experiments/
  sweep.py         1-D fixed-scaling B x N x mode sweeps      -> results/*.csv
  bfp.py           1-D BFP, convergent rounding, weak tones   -> results/bfp_*.csv
  audio.py         chord / organ / cacophony                  -> results/*.csv|npz, results/audio/*.wav
  altimeter.py     fixed-point pulse & FMCW radar altimeters  -> results/altimeter_*.csv|npz
  image2d.py       2-D FFT sweeps & motion deblurring (extending HW8) -> results/fft2_sweep.csv, deblur.*
make_figures.py    every report figure                        -> report/figures/
rtl/
  butterfly.sv     SystemVerilog butterfly, bit-exact with fft.fixed_fft.butterfly
  gen_fft.py       generates a fully unrolled N-point FFT
  test_rtl.py      cocotb + Verilator bit-exact verification
  synth.py         Yosys gate counts vs B                     -> results/hw_cost.csv
report/            report.tex, report.pdf
tests/             170 Python unit tests (+ 9 RTL tests)
```

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest                   # all Python tests
.venv/bin/python -m experiments.sweep        # 1-D fixed-scaling sweep (~15 s)
.venv/bin/python -m experiments.bfp          # 1-D BFP & convergent rounding (~30 s)
.venv/bin/python -m experiments.altimeter    # pulse & FMCW altimeters (~20 s)
.venv/bin/python -m experiments.image2d      # 2-D FFT & motion deblurring (~25 s)
.venv/bin/python -m experiments.audio        # ~10 s, needs Canvas data/*.dat
.venv/bin/python make_figures.py
cd report && pdflatex report.tex && pdflatex report.tex
```
