"""cocotb testbench: RTL butterfly vs fft.fixed_fft.butterfly, bit for bit."""

import os
import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import Timer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fft.fixed_fft import butterfly  # noqa: E402

B, BW = int(os.environ["TB_B"]), int(os.environ["TB_BW"])
MODE = "round" if os.environ["TB_ROUND"] == "1" else "truncate"
N_VECTORS = int(os.environ.get("TB_VECTORS", "3000"))


def rand_word(bits, rng):
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    r = rng.random()
    if r < 0.05:
        return lo  # extremes exercise saturation
    if r < 0.10:
        return hi
    if r < 0.20:
        return rng.randint(-4, 4)  # small values hit the exact and tie cases
    return rng.randint(lo, hi)


@cocotb.test()
async def butterfly_matches_model(dut):
    rng = random.Random(1234 + B * 100 + BW)
    mismatches = 0
    for n in range(N_VECTORS):
        t_re, t_im, b_re, b_im = (rand_word(B, rng) for _ in range(4))
        w_re, w_im = rand_word(BW, rng), rand_word(BW, rng)
        bypass = int(rng.random() < 0.25)
        dut.t_re.value, dut.t_im.value, dut.b_re.value, dut.b_im.value = t_re, t_im, b_re, b_im
        dut.w_re.value, dut.w_im.value, dut.bypass.value = w_re, w_im, bypass
        await Timer(1, unit="ns")
        tr, ti, br, bi, n_ovf, _ = butterfly(t_re, t_im, b_re, b_im, w_re, w_im, B,
                                             twiddle_bits=BW, mode=MODE, bypass=bool(bypass))
        got = (dut.top_re.value.to_signed(), dut.top_im.value.to_signed(),
               dut.bot_re.value.to_signed(), dut.bot_im.value.to_signed(), int(dut.ovf.value))
        want = (int(tr), int(ti), int(br), int(bi), int(n_ovf > 0))
        if got != want:
            mismatches += 1
            if mismatches <= 5:
                dut._log.error(f"vector {n}: in t=({t_re},{t_im}) b=({b_re},{b_im}) w=({w_re},{w_im}) "
                               f"bypass={bypass}: RTL {got} != model {want}")
    assert mismatches == 0, f"{mismatches}/{N_VECTORS} vectors differ"
    dut._log.info(f"{N_VECTORS} vectors bit-exact (B={B}, BW={BW}, {MODE})")
