import random
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model.export import read_hex

VEC = ROOT / "tb" / "vectors"


async def start(dut):
    random.seed(3)
    np.random.seed(3)
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for name in ("wr_en", "wr_y", "wr_x", "wr_c", "wr_data",
                 "y", "x", "ky", "kx", "c", "pad", "img_h", "img_w"):
        getattr(dut, name).value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)


async def write_frame(dut, frame):
    """Write a (C, H, W) frame into the memory, one value per clock."""
    C, H, W = frame.shape
    dut.wr_en.value = 1
    for y in range(H):
        for x in range(W):
            for c in range(C):
                dut.wr_y.value = y
                dut.wr_x.value = x
                dut.wr_c.value = c
                dut.wr_data.value = int(frame[c, y, x])
                await RisingEdge(dut.clk)
    dut.wr_en.value = 0


async def read_window(dut, y, x, C, K, pad, H, W):
    """Fetch the C*K*K taps around output pixel (y, x), one tap per clock."""
    out = np.zeros((C, K, K), dtype=np.int64)
    dut.pad.value = pad
    dut.img_h.value = H
    dut.img_w.value = W
    dut.y.value = y
    dut.x.value = x
    for c in range(C):
        for ky in range(K):
            for kx in range(K):
                dut.c.value = c
                dut.ky.value = ky
                dut.kx.value = kx
                await RisingEdge(dut.clk)        # the memory captures this tap here
                await Timer(1, unit="ns")        # let the registered output settle
                out[c, ky, kx] = int(dut.rd_data.value)
    return out


def reference_window(frame, y, x, K, pad):
    """The golden convention: zero-pad the frame, then take the K x K block at (y, x)."""
    padded = np.pad(frame, ((0, 0), (pad, pad), (pad, pad)))
    return padded[:, y : y + K, x : x + K]


@cocotb.test()
async def padding_matches_numpy(dut):
    await start(dut)
    for C, H, W, K in [(3, 10, 12, 5), (5, 9, 7, 3), (1, 6, 6, 5)]:
        pad = K // 2
        frame = np.random.randint(0, 256, (C, H, W))
        await write_frame(dut, frame)
        for y in range(H):
            for x in range(W):
                got = await read_window(dut, y, x, C, K, pad, H, W)
                want = reference_window(frame, y, x, K, pad)
                assert np.array_equal(got, want), f"C={C} H={H} W={W} K={K} pixel=({y},{x})"
        dut._log.info(f"C={C} H={H} W={W} K={K}: every window matches")


@cocotb.test()
async def rows_wrap_around(dut):
    await start(dut)
    C, H, W, K, pad = 2, 20, 6, 3, 1             # 20 rows into a 16-row memory
    frame = np.random.randint(0, 256, (C, H, W))
    await write_frame(dut, frame)                # rows 16..19 overwrite rows 0..3
    for y in range(5, H):                        # these windows only need rows 4..19
        for x in range(W):
            got = await read_window(dut, y, x, C, K, pad, H, W)
            want = reference_window(frame, y, x, K, pad)
            assert np.array_equal(got, want), f"pixel=({y},{x})"


@cocotb.test()
async def reproduces_golden_accumulators(dut):
    await start(dut)
    H = W = 16
    layers = [("in", 1, 5, 16), ("act1", 16, 3, 16), ("act2", 16, 3, 4)]   # (source, Cin, K, Cout)
    for i, (src, C, K, cout) in enumerate(layers, start=1):
        pad = K // 2
        frame = read_hex(VEC / f"natural_{src}.hex", 8, False).reshape(C, H, W)
        w = read_hex(VEC / f"w{i}.hex", 8, True).reshape(cout, C, K, K)
        b = read_hex(VEC / f"b{i}.hex", 24, True)
        want = read_hex(VEC / f"natural_acc{i}.hex", 24, True).reshape(cout, H, W)

        await write_frame(dut, frame)
        for y in range(H):
            for x in range(W):
                taps = await read_window(dut, y, x, C, K, pad, H, W)
                acc = b + np.einsum("ocij,cij->o", w, taps)
                assert np.array_equal(acc, want[:, y, x]), f"layer {i} pixel=({y},{x})"
        dut._log.info(f"layer {i}: every accumulator matches the golden model")