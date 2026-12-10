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
from model.tiling import place, tile_jobs

VEC = ROOT / "tb" / "vectors"
PARAMS = ROOT / "model" / "int8_qat_params.npz"

T = int(os.environ.get("S", "32"))                  # hardware tile size, in low-res pixels
P1 = int(os.environ.get("P1", "16"))
P2 = int(os.environ.get("P2", "16"))
P3 = int(os.environ.get("P3", "4"))
IMAGE = os.environ.get("IMAGE", "butterfly")          # a Set5 image, by name
IMAGE_PATH = os.environ.get("IMAGE_PATH")             # or any image file of your own
MODE = os.environ.get("MODE", "lr" if IMAGE_PATH else "hr")
REGION = int(os.environ.get("REGION", "0" if IMAGE_PATH else "64"))   # 0 = the whole image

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


async def run_tile(dut, tile):
    """Send one T x T low-res tile through the hardware; return the 2T x 2T result and the cycle count."""
    dut.in_we.value = 1
    for y in range(T):
        for x in range(T):
            dut.in_y.value = y
            dut.in_x.value = x
            dut.in_data.value = int(tile[y, x])
            await RisingEdge(dut.clk)
    dut.in_we.value = 0

    got = np.full((2 * T, 2 * T), -1, dtype=np.int64)
    count = np.zeros((2 * T, 2 * T), dtype=np.int64)
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    limit = T * T * ((16 // P1) * 25 + (16 // P2) * 144 + (4 // P3) * 144) + 5000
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
    assert np.all(count == 1), "every tile pixel must be written exactly once"
    return got, cycles

def pick_input():
    """Return (name, low-res brightness plane, high-res ground truth or None)."""
    if IMAGE_PATH:
        path = Path(IMAGE_PATH).expanduser()
        if not path.is_absolute():
            path = ROOT / path                    # relative paths start at the project folder
    else:
        path = ROOT / "data" / "set5" / f"{IMAGE}.png"
    y = load_y(path)

    if MODE == "hr":                              # the picture is a high-res original: shrink it first
        hr_full = crop_to_even(y)
        lr_full = downscale(hr_full)
    else:                                         # the picture itself is the low-res input
        hr_full, lr_full = None, y

    h, w = lr_full.shape
    if REGION > 0:
        hh, ww = min(REGION, h), min(REGION, w)
        top, left = h // 2 - hh // 2, w // 2 - ww // 2
    else:
        hh, ww, top, left = h, w, 0, 0
    lr = lr_full[top:top + hh, left:left + ww]
    hr = None if hr_full is None else hr_full[2 * top:2 * (top + hh), 2 * left:2 * (left + ww)]
    assert min(lr.shape) >= T, f"the image is {lr.shape[1]}x{lr.shape[0]} but the tile is {T}x{T}; use a larger image"
    return path.stem, lr, hr

@cocotb.test()
async def tiled_image_matches_whole_image_golden(dut):
    await start(dut)
    for layer in (1, 2, 3):
        await load_layer(dut, layer)
    params = load_params(PARAMS)

    name, lr, hr = pick_input()
    h, w = lr.shape
    want = upscale_int(params, lr).astype(np.int64)         # the whole image in a single pass

    out = np.full(want.shape, -1, dtype=np.int64)
    count = np.zeros(want.shape, dtype=np.int64)
    jobs = list(tile_jobs(h, w, T))
    dut._log.info(f"{name}: low-res {w}x{h}, {len(jobs)} tiles, roughly {len(jobs) * 35 / 60:.0f} minutes")

    total = 0
    for n, job in enumerate(jobs, start=1):
        oy, ox = job[0], job[1]
        tile = lr[oy:oy + T, ox:ox + T]
        res, cycles = await run_tile(dut, tile)
        total += cycles
        assert np.array_equal(res, upscale_int(params, tile).astype(np.int64)), \
            f"tile {n} at ({oy},{ox}) differs from the golden model on that tile"
        place(out, count, res, job)
        dut._log.info(f"tile {n}/{len(jobs)} at ({oy},{ox}): bit-exact, {cycles} cycles")

    assert np.all(count >= 1), f"{np.sum(count == 0)} pixels were not covered by any tile"
    bad = np.argwhere(out != want)
    assert len(bad) == 0, (f"{len(bad)} pixels differ from the whole-image result; first at "
                           f"{tuple(bad[0])}: got {out[tuple(bad[0])]}, expected {want[tuple(bad[0])]}")

    hw = out.astype(np.uint8)
    bic = bicubic_upscale(lr)
    msg = f"{name}: stitched result is bit-exact; {len(jobs)} tiles, {total} cycles"
    if hr is not None:
        msg += f"; PSNR hardware {score(hr, hw)[0]:.2f} dB, bicubic {score(hr, bic)[0]:.2f} dB"
    dut._log.info(msg)

    res_dir = ROOT / "results"
    res_dir.mkdir(exist_ok=True)
    Image.fromarray(hw).save(res_dir / f"rtl_tiled_{name}_y.png")       # native size, for the color merge
    panels = [bic, hw] + ([hr] if hr is not None else [])
    strip = np.hstack(panels)
    zoom = 3 if strip.shape[0] <= 200 else 1
    Image.fromarray(strip).resize((strip.shape[1] * zoom, strip.shape[0] * zoom), Image.NEAREST).save(
        res_dir / f"rtl_tiled_{name}_compare.png")