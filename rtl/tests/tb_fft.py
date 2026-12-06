"""cocotb testbench: generated unrolled FFT vs fft.fixed_fft.fixed_fft, bit for bit."""

import os
import random
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.triggers import Timer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fft.fixed_fft import fixed_fft  # noqa: E402
from fft.quant import quantize_complex  # noqa: E402

N, B = int(os.environ["TB_N"]), int(os.environ["TB_B"])
MODE = "round" if os.environ["TB_ROUND"] == "1" else "truncate"
N_VECTORS = int(os.environ.get("TB_VECTORS", "300"))
MASK = (1 << B) - 1


def pack(words) -> int:
    return sum((int(w) & MASK) << (i * B) for i, w in enumerate(words))


def unpack(value: int) -> np.ndarray:
    out = [(value >> (i * B)) & MASK for i in range(N)]
    return np.array([w - (1 << B) if w >> (B - 1) else w for w in out], dtype=np.int64)


@cocotb.test()
async def fft_matches_model(dut):
    rng = np.random.default_rng(N * 1000 + B)
    py = random.Random(7)
    mismatches = 0
    for n in range(N_VECTORS):
        kind = py.random()
        if kind < 0.1:  # full-scale square-ish waves stress the datapath
            x = 0.9 * np.sign(rng.standard_normal(N)) + 0j
        else:
            a = 0.9 / np.sqrt(2)
            x = rng.uniform(-a, a, N) + 1j * rng.uniform(-a, a, N)
        re, im, _ = quantize_complex(x, B)
        dut.x_re.value, dut.x_im.value = pack(re), pack(im)
        await Timer(1, unit="ns")
        ref = fixed_fft(re, im, B, mode=MODE)
        got_re, got_im = unpack(dut.y_re.value.to_unsigned()), unpack(dut.y_im.value.to_unsigned())
        ok = (np.array_equal(got_re, ref.re) and np.array_equal(got_im, ref.im)
              and int(dut.ovf.value) == int(ref.overflow_count > 0))
        if not ok:
            mismatches += 1
            if mismatches <= 3:
                dut._log.error(f"vector {n}: RTL re {got_re[:4]}... model {ref.re[:4]}...")
    assert mismatches == 0, f"{mismatches}/{N_VECTORS} vectors differ"
    dut._log.info(f"{N_VECTORS} input vectors bit-exact (N={N}, B={B}, {MODE})")
