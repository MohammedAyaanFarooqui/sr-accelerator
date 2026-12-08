import random
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

PARAMS = Path(__file__).resolve().parent.parent / "model" / "int8_qat_params.npz"


async def start(dut):
    random.seed(1)
    np.random.seed(1)
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.rst.value = 1
    dut.en.value = 0
    dut.first.value = 0
    dut.x.value = 0
    dut.w.value = 0
    dut.bias.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst.value = 0


async def run_sum(dut, xs, ws, bias):
    """Feed one dot product through the MAC, one product per clock; return the final acc."""
    dut.en.value = 1
    dut.bias.value = int(bias)
    for k, (x, w) in enumerate(zip(xs, ws)):
        dut.x.value = int(x)
        dut.w.value = int(w)
        dut.first.value = 1 if k == 0 else 0
        await RisingEdge(dut.clk)
    dut.en.value = 0
    await Timer(1, units="ns")
    return dut.acc.value.signed_integer


@cocotb.test()
async def random_short_sums(dut):
    await start(dut)
    for _ in range(300):
        n = random.randint(1, 8)
        xs = [random.randint(0, 255) for _ in range(n)]
        ws = [random.randint(-128, 127) for _ in range(n)]
        bias = random.randint(-100000, 100000)
        got = await run_sum(dut, xs, ws, bias)
        assert got == bias + sum(x * w for x, w in zip(xs, ws)), (xs, ws, bias, got)


@cocotb.test()
async def real_network_channels(dut):
    await start(dut)
    p = np.load(PARAMS)
    for i in (1, 2, 3):
        w_all = p[f"w{i}"].astype(np.int64)
        b_all = p[f"b{i}"].astype(np.int64)
        for o in range(w_all.shape[0]):
            ws = w_all[o].flatten()
            bias = int(b_all[o])
            for _ in range(5):
                xs = np.random.randint(0, 256, len(ws))
                expected = bias + int(np.dot(xs.astype(np.int64), ws))
                assert await run_sum(dut, xs, ws, bias) == expected, (i, o)
            # Worst cases: 255 only where it pushes the sum furthest up, or furthest down.
            for xs in (np.where(ws > 0, 255, 0), np.where(ws < 0, 255, 0)):
                expected = bias + int(np.dot(xs.astype(np.int64), ws))
                assert await run_sum(dut, xs, ws, bias) == expected, (i, o, "worst case")


@cocotb.test()
async def holds_when_disabled(dut):
    await start(dut)
    got = await run_sum(dut, [200, 100], [50, -3], 7)
    assert got == 7 + 200 * 50 + 100 * -3
    dut.x.value, dut.w.value = 255, 127
    for _ in range(5):
        await RisingEdge(dut.clk)
    await Timer(1, units="ns")
    assert dut.acc.value.signed_integer == got