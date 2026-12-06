"""Hardware cost vs word length: Yosys gate counts -> results/hw_cost.csv.

    python -m rtl.synth            # needs yosys; a few minutes

For each B, synthesize to a generic gate library (AND/OR/XOR/MUX... via ABC)
and count cells:
  butterfly   one radix-2 butterfly with twiddle inputs (a general complex multiplier)
  fft16       the fully unrolled 16-point FFT from rtl/gen_fft.py (constant twiddles,
              so the multipliers shrink to constant-coefficient adders)
For fft16 the measured output SNR (white noise, same metric as the sweep) is
recorded too, which gives the accuracy-vs-cost trade-off.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from analysis.metrics import db10, error_powers
from analysis.signals import mean_power, uniform_complex_noise
from fft.fixed_fft import fixed_fft
from fft.quant import quantize_complex, to_float
from rtl.gen_fft import write as write_fft

RTL = Path(__file__).resolve().parent
ROOT = RTL.parent
GATES = "AND,NAND,OR,NOR,XOR,XNOR,ANDNOT,ORNOT,MUX"


def yosys_cells(sources, top: str, chparam: str = "") -> int:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "stat.json"
        script = (f"read_verilog -sv {' '.join(str(s) for s in sources)}; {chparam} "
                  f"synth -top {top} -flatten; abc -g {GATES}; opt_clean; tee -q -o {out} stat -json")
        subprocess.run(["yosys", "-q", "-p", script], check=True, capture_output=True, text=True)
        stat = json.loads(out.read_text())
    design = stat.get("design", stat)
    return int(design.get("num_cells", sum(m["num_cells"] for m in stat["modules"].values())))


def measured_snr(N: int, B: int, trials: int = 400) -> float:
    sig = err = 0.0
    for t in range(trials):
        x = uniform_complex_noise(N, seed=[N, B, t, 5])
        re, im, _ = quantize_complex(x, B)
        xq = to_float(re, B) + 1j * to_float(im, B)
        s, e = error_powers(fixed_fft(re, im, B).to_complex(), np.fft.fft(xq) / N)
        sig, err = sig + s, err + e
    return db10(sig / err)


def main(argv=None) -> int:
    quick = "--quick" in (argv or sys.argv[1:])
    Bs = (8, 16) if quick else (8, 10, 12, 14, 16, 18, 20, 24)
    rows = []
    for B in Bs:
        bf = yosys_cells([RTL / "butterfly.sv"], "butterfly", f"chparam -set B {B} -set BW {B} butterfly;")
        path, name = write_fft(16, B)
        fft = yosys_cells([RTL / "butterfly.sv", path], name)
        snr = measured_snr(16, B)
        rows.append(dict(B=B, butterfly_cells=bf, fft16_cells=fft, fft16_snr_db=snr))
        print(f"B={B:2d}  butterfly {bf:6d} cells   fft16 {fft:7d} cells   fft16 SNR {snr:6.2f} dB", flush=True)
    out = ROOT / "results" / "hw_cost.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
