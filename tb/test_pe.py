import random
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

@cocotb.test()
async def pe_matches_python(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst.value, dut.en.value = 1, 0
    dut.a_in.value, dut.b_in.value = 0, 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst.value, dut.en.value = 0, 1

    expected = 0
    for _ in range(200):
        a = random.randint(-128, 127)
        b = random.randint(-128, 127)
        dut.a_in.value, dut.b_in.value = a, b
        await RisingEdge(dut.clk)
        expected += a * b

    await Timer(1, unit="ns")
    assert dut.acc.value.to_signed() == expected