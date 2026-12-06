"""Build the RTL with Verilator and run the cocotb testbenches (bit-exact vs the Python model).

    .venv/bin/python -m pytest rtl/        # ~2 minutes; needs verilator and cocotb

Kept out of the default test run (testpaths = tests) because it compiles C++.
"""

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

pytest.importorskip("cocotb_tools")
from cocotb_tools.runner import get_runner  # noqa: E402

from rtl.gen_fft import write as write_fft  # noqa: E402

RTL = Path(__file__).resolve().parent
TESTS = RTL / "tests"
BUILD = RTL / "build"

pytestmark = pytest.mark.skipif(shutil.which("verilator") is None, reason="verilator not installed")


def run(toplevel, sources, test_module, env, tag, parameters=None):
    build_dir = BUILD / f"sim_{tag}"
    runner = get_runner("verilator")
    runner.build(sources=sources, hdl_toplevel=toplevel, parameters=parameters or {},
                 build_dir=build_dir, build_args=["-Wno-fatal"], always=True)
    results = runner.test(hdl_toplevel=toplevel, test_module=test_module, test_dir=TESTS,
                          build_dir=build_dir, extra_env={k: str(v) for k, v in env.items()})
    cases = list(ET.parse(results).getroot().iter("testcase"))
    assert cases, "cocotb ran no tests"
    failures = [c.get("name") for c in cases if c.find("failure") is not None or c.find("error") is not None]
    assert not failures, f"cocotb failures: {failures}"


@pytest.mark.parametrize("B,BW,ROUND", [(8, 8, 1), (12, 10, 1), (16, 16, 1), (16, 16, 0), (24, 24, 1)])
def test_butterfly_bit_exact(B, BW, ROUND):
    run("butterfly", [RTL / "butterfly.sv"], "tb_butterfly",
        dict(TB_B=B, TB_BW=BW, TB_ROUND=ROUND), f"bf_{B}_{BW}_{ROUND}",
        parameters=dict(B=B, BW=BW, ROUND=ROUND, SCALE=1))


@pytest.mark.parametrize("N,B,ROUND", [(16, 12, 1), (16, 16, 1), (16, 16, 0), (8, 24, 1)])
def test_fft_bit_exact(N, B, ROUND):
    path, name = write_fft(N, B, round_=bool(ROUND))
    run(name, [RTL / "butterfly.sv", path], "tb_fft", dict(TB_N=N, TB_B=B, TB_ROUND=ROUND),
        f"fft_{N}_{B}_{ROUND}")
