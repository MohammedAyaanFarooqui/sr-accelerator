import os
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model.data_utils import bicubic_upscale, crop_to_even, downscale, load_y
from model.evaluate import score
from model.export import read_hex
from model.golden import load_params, upscale_int

VEC = ROOT / "tb" / "vectors"
PARAMS = ROOT / "model" / "int8_qat_params.npz"

S = int(os.environ.get("S", "16"))
P1 = int(os.environ.get("P1", "16"))
P2 = int(os.environ.get("P2", "16"))
P3 = int(os.environ.get("P3", "4"))
LAYERS = {1: (1, 5, 16), 2: (16, 3, 16), 3: (16, 3, 4)}      # (input channels, kernel, output channels)


async def start(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for name in ("ld_sel", "ld_w_we", "ld_w_addr", "ld_w_data", "ld_b_we", "ld_b_addr", "ld_b_data",
                 "in_we", "in_y", "in_x", "in_data", "start"):
        getattr(dut, name).value = 0
    dut.rst.value = 1
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def load_layer(dut, layer):
    weights = read_hex(VEC / f"w{layer}.hex", 8, False)
    biases = read_hex(VEC / f"b{layer}.hex", 24, False)
    dut.ld_sel.value = layer
    dut.ld_w_we.value = 1
    for addr, v in enumerate(weights):
        dut.ld_w_addr.value = addr
        dut.ld_w_data.value = int(v)
        await RisingEdge(dut.clk)
    dut.ld_w_we.value = 0
    dut.ld_b_we.value = 1
    for addr, v in enumerate(biases):
        dut.ld_b_addr.value = addr
        dut.ld_b_data.value = int(v)
        await RisingEdge(dut.clk)
    dut.ld_b_we.value = 0
    dut.ld_sel.value = 0


def test_inputs():
    """(name, low-res SxS crop, matching high-res ground truth or None)."""
    items = []
    for name in ("baby", "bird"):
        hr = crop_to_even(load_y(ROOT / "data" / "set5" / f"{name}.png"))
        lr = downscale(hr)
        top, left = lr.shape[0] // 2 - S // 2, lr.shape[1] // 2 - S // 2
        items.append((name, lr[top:top + S, left:left + S],
                      hr[2 * top:2 * top + 2 * S, 2 * left:2 * left + 2 * S]))
    rng = np.random.default_rng(5)
    items.append(("noise", rng.integers(0, 256, (S, S), dtype=np.uint8), None))
    items.append(("white", np.full((S, S), 255, dtype=np.uint8), None))
    return items


async def run_image(dut, lr):
    dut.in_we.value = 1
    for y in range(S):
        for x in range(S):
            dut.in_y.value = y
            dut.in_x.value = x
            dut.in_data.value = int(lr[y, x])
            await RisingEdge(dut.clk)
    dut.in_we.value = 0

    got = np.full((2 * S, 2 * S), -1, dtype=np.int64)
    count = np.zeros((2 * S, 2 * S), dtype=np.int64)

    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    est = S * S * ((16 // P1) * 25 + (16 // P2) * 144 + (4 // P3) * 144)
    limit = est + 5000
    cycles = 0
    while True:
        await RisingEdge(dut.clk)
        cycles += 1
        if int(dut.pix_valid.value):
            y, x = int(dut.pix_y.value), int(dut.pix_x.value)
            got[y, x] = int(dut.pix_data.value)
            count[y, x] += 1
        if int(dut.done.value):
            break
        assert cycles < limit, "timed out waiting for done"
    return got, count, cycles, est


@cocotb.test()
async def whole_pipeline_matches_golden(dut):
    await start(dut)
    for layer in (1, 2, 3):
        await load_layer(dut, layer)
    params = load_params(PARAMS)
    (ROOT / "results").mkdir(exist_ok=True)

    for name, lr, hr in test_inputs():
        got, count, cycles, est = await run_image(dut, lr)
        want = upscale_int(params, lr).astype(np.int64)

        assert np.all(count == 1), (f"{name}: every high-res pixel must be written exactly once "
                                    f"({np.sum(count == 0)} missing, {np.sum(count > 1)} duplicated)")
        bad = np.argwhere(got != want)
        assert len(bad) == 0, (f"{name}: {len(bad)} mismatching pixels; first at (y, x) = {tuple(bad[0])}: "
                               f"got {got[tuple(bad[0])]}, expected {want[tuple(bad[0])]}")
        assert int(dut.busy.value) == 0, "busy should be low once done is seen"

        msg = f"{name}: all {4 * S * S} pixels bit-exact; {cycles} cycles (layer sum {est})"
        if hr is not None:
            bic = bicubic_upscale(lr)
            msg += (f"; PSNR vs ground truth: hardware {score(hr, got.astype(np.uint8))[0]:.2f} dB, "
                    f"bicubic {score(hr, bic)[0]:.2f} dB")
            strip = np.hstack([bic, got.astype(np.uint8), hr])
            Image.fromarray(strip).resize((strip.shape[1] * 4, strip.shape[0] * 4), Image.NEAREST).save(
                ROOT / "results" / f"rtl_{name}_{S}x{S}.png")
        dut._log.info(msg)