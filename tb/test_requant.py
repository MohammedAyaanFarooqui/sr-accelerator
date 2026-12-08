import random
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model.golden import requantize          # the answer key

PARAMS = ROOT / "model" / "int8_qat_params.npz"
ACC_MIN, ACC_MAX = -(1 << 19), (1 << 19) - 1


def layer_settings():
    p = np.load(PARAMS)
    return [(i, int(p[f"m0_{i}"]), int(p[f"shift_{i}"])) for i in (1, 2, 3)]


async def start(dut):
    random.seed(2)
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value = 1
    dut.valid_in.value = 0
    dut.acc.value = 0
    dut.m0.value = 1
    dut.shift.value = 1
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst.value = 0


async def run_stream(dut, accs, m0, shift, gaps=False):
    """Send one accumulator value per clock; collect every output flagged valid."""
    dut.m0.value = int(m0)
    dut.shift.value = int(shift)
    got, i = [], 0
    while i < len(accs):
        if gaps and random.random() < 0.4:
            dut.valid_in.value = 0                          # a bubble: the data must be ignored
            dut.acc.value = random.randint(ACC_MIN, ACC_MAX)
        else:
            dut.valid_in.value = 1
            dut.acc.value = int(accs[i])
            i += 1
        await RisingEdge(dut.clk)
        if int(dut.valid_out.value):
            got.append(int(dut.y.value))
    dut.valid_in.value = 0
    for _ in range(6):                                      # let the pipeline drain
        await RisingEdge(dut.clk)
        if int(dut.valid_out.value):
            got.append(int(dut.y.value))
    return np.array(got, dtype=np.int64)


def check(layer, accs, got):
    expected = requantize(accs.astype(np.int64), 0, 1) if False else None   # placeholder, replaced below
    return expected


@cocotb.test()
async def active_region_exhaustive(dut):
    await start(dut)
    for i, m0, shift in layer_settings():
        top = (256 << shift) // m0                           # where the output first saturates
        accs = np.arange(-3000, top + 3000, dtype=np.int64)
        got = await run_stream(dut, accs, m0, shift)
        expected = requantize(accs, m0, shift)
        assert len(got) == len(expected), f"layer {i}: got {len(got)} outputs, expected {len(expected)}"
        bad = np.nonzero(got != expected)[0]
        assert len(bad) == 0, (f"layer {i}: {len(bad)} mismatches, first at acc={accs[bad[0]]}: "
                               f"got {got[bad[0]]}, expected {expected[bad[0]]}")
        dut._log.info(f"layer {i}: {len(accs)} values match")


@cocotb.test()
async def full_range_random_and_extremes(dut):
    await start(dut)
    for i, m0, shift in layer_settings():
        edge_cases = [ACC_MIN, ACC_MIN + 1, -1, 0, 1, ACC_MAX - 1, ACC_MAX]
        rand = [random.randint(ACC_MIN, ACC_MAX) for _ in range(20000)]
        accs = np.array(edge_cases + rand, dtype=np.int64)
        got = await run_stream(dut, accs, m0, shift)
        expected = requantize(accs, m0, shift)
        assert len(got) == len(expected)
        assert np.array_equal(got, expected), f"layer {i}: mismatch in full-range test"


@cocotb.test()
async def valid_bubbles(dut):
    await start(dut)
    for i, m0, shift in layer_settings():
        top = (256 << shift) // m0
        accs = np.array([random.randint(-5000, top) for _ in range(3000)], dtype=np.int64)
        got = await run_stream(dut, accs, m0, shift, gaps=True)
        expected = requantize(accs, m0, shift)
        assert len(got) == len(expected), f"layer {i}: {len(got)} outputs for {len(expected)} inputs"
        assert np.array_equal(got, expected), f"layer {i}: wrong values or order with gaps"