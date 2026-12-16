import random
import sys
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from model.export import read_hex
from model.golden import load_params

WIDTH, DEPTH, LANES = 32, 576, 4        # the defaults in wrom.v: layer 2 with 4 lanes


async def start(dut):
    random.seed(7)
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for name in ("we", "waddr", "wdata", "raddr"):
        getattr(dut, name).value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)


async def write_all(dut, words):
    dut.we.value = 1
    for addr, word in enumerate(words):
        dut.waddr.value = addr
        dut.wdata.value = int(word)
        await RisingEdge(dut.clk)
    dut.we.value = 0


async def read_word(dut, addr):
    dut.raddr.value = addr
    await RisingEdge(dut.clk)           # the memory captures the address here
    await Timer(1, unit="ns")           # let the registered output settle
    return int(dut.rdata.value)


@cocotb.test()
async def random_words_round_trip(dut):
    await start(dut)
    words = [random.getrandbits(WIDTH) for _ in range(DEPTH)]
    await write_all(dut, words)
    order = list(range(DEPTH))
    random.shuffle(order)
    for addr in order:
        assert await read_word(dut, addr) == words[addr], f"address {addr}"


@cocotb.test()
async def packed_layer2_matches_model(dut):
    await start(dut)
    words = [int(x) for x in read_hex(ROOT / "tb" / "vectors_c2" / "w2_p4.hex", WIDTH, False)]
    assert len(words) == DEPTH
    await write_all(dut, words)
    w = load_params(ROOT / "model" / "int8_qat_params.npz")["w2"].reshape(16, -1)
    taps = w.shape[1]
    for g in range(16 // LANES):
        for t in range(taps):
            word = await read_word(dut, g * taps + t)
            for lane in range(LANES):
                byte = (word >> (8 * lane)) & 0xFF
                value = byte - 256 if byte >= 128 else byte
                assert value == int(w[g * LANES + lane, t]), (g, t, lane)


@cocotb.test()
async def write_does_not_disturb_reads(dut):
    await start(dut)
    words = [random.getrandbits(WIDTH) for _ in range(DEPTH)]
    await write_all(dut, words)
    new_word = random.getrandbits(WIDTH)
    dut.we.value = 1
    dut.waddr.value = 100
    dut.wdata.value = new_word
    assert await read_word(dut, 5) == words[5]      # a read of another address during a write
    dut.we.value = 0
    assert await read_word(dut, 100) == new_word    # and the write did land