import os
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model.export import read_hex

VEC = ROOT / "tb" / "vectors"
PARAMS = ROOT / "model" / "int8_qat_params.npz"

LAYER = int(os.environ.get("LAYER", "1"))
LANES = int(os.environ.get("P", "4"))
SRC, CIN, K, COUT = {1: ("in", 1, 5, 16), 2: ("act1", 16, 3, 16), 3: ("act2", 16, 3, 4)}[LAYER]
H = W = 16
TAPS = CIN * K * K
NG = COUT // LANES
IMAGES = ["natural", "noise", "white"]


async def start(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for name in ("w_we", "w_addr", "w_data", "b_we", "b_addr", "b_data", "m0", "shift",
                 "in_we", "in_y", "in_x", "in_c", "in_data", "start"):
        getattr(dut, name).value = 0
    dut.rst.value = 1
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def load_config(dut):
    """Load weights, biases and the requantize constants, as the real system would at power-up."""
    p = np.load(PARAMS)
    weights = read_hex(VEC / f"w{LAYER}.hex", 8, False)       # raw bits, not sign-converted
    biases = read_hex(VEC / f"b{LAYER}.hex", 24, False)
    assert len(weights) == COUT * TAPS and len(biases) == COUT

    dut.w_we.value = 1
    for addr, v in enumerate(weights):
        dut.w_addr.value = addr
        dut.w_data.value = int(v)
        await RisingEdge(dut.clk)
    dut.w_we.value = 0

    dut.b_we.value = 1
    for addr, v in enumerate(biases):
        dut.b_addr.value = addr
        dut.b_data.value = int(v)
        await RisingEdge(dut.clk)
    dut.b_we.value = 0

    dut.m0.value = int(p[f"m0_{LAYER}"])
    dut.shift.value = int(p[f"shift_{LAYER}"])
    await RisingEdge(dut.clk)


async def write_frame(dut, frame):
    dut.in_we.value = 1
    for y in range(H):
        for x in range(W):
            for c in range(CIN):
                dut.in_y.value = y
                dut.in_x.value = x
                dut.in_c.value = c
                dut.in_data.value = int(frame[c, y, x])
                await RisingEdge(dut.clk)
    dut.in_we.value = 0


async def run_image(dut, frame):
    await write_frame(dut, frame)
    got = np.full((COUT, H, W), -1, dtype=np.int64)
    count = np.zeros((COUT, H, W), dtype=np.int64)

    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    limit = H * W * NG * TAPS + 10 * LANES + 1000
    cycles = 0
    while True:
        await RisingEdge(dut.clk)          # signals read here are the ones from the cycle just ended
        cycles += 1
        if int(dut.out_valid.value):
            c, y, x = int(dut.out_c.value), int(dut.out_y.value), int(dut.out_x.value)
            got[c, y, x] = int(dut.out_data.value)
            count[c, y, x] += 1
        if int(dut.done.value):
            break
        assert cycles < limit, "timed out waiting for done"
    return got, count, cycles


@cocotb.test()
async def layer_matches_golden(dut):
    await start(dut)
    await load_config(dut)
    for name in IMAGES:
        frame = read_hex(VEC / f"{name}_{SRC}.hex", 8, False).reshape(CIN, H, W)
        want = read_hex(VEC / f"{name}_act{LAYER}.hex", 8, False).reshape(COUT, H, W)

        got, count, cycles = await run_image(dut, frame)

        assert np.all(count == 1), (f"{name}: each output must arrive exactly once "
                                    f"({np.sum(count == 0)} missing, {np.sum(count > 1)} duplicated)")
        bad = np.argwhere(got != want)
        assert len(bad) == 0, (f"{name}: {len(bad)} mismatches; first at (channel, y, x) = {tuple(bad[0])}: "
                               f"got {got[tuple(bad[0])]}, expected {want[tuple(bad[0])]}")

        assert int(dut.busy.value) == 0, "busy should be low once done is seen"
        await RisingEdge(dut.clk)
        assert int(dut.done.value) == 0, "done should be a single-cycle pulse"

        ideal = H * W * NG * TAPS
        dut._log.info(f"layer {LAYER} P={LANES} {name}: all {COUT * H * W} outputs match; "
                      f"{cycles} cycles (ideal {ideal}, overhead {cycles - ideal})")