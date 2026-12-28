# TinySR 16×16 over UART

Both projects use the supplied int8_qat_params.npz, 5×5 / 3×3 / 3×3 convolution layers, 16 / 16 / 4 channels, 20-bit accumulators, the supplied requantization constants and 2× PixelShuffle. No retraining. The PC loads all weights and biases over the serial port each time send.py starts. Keep the supplied model file and params.vh together.

## 1. Compile and configure

Extract the complete SR_UART folder to C:\FPGA. Open one project in Quartus II Web Edition 13.0 SP1 with Cyclone II support.

- Original.qpf wraps the unchanged sr_top, conv_layer, tapmem, mac and requant files using the original 16/16/4 lane settings. It is likely to exceed the EP2C5 resources, particularly the separate weight memories and arithmetic.
- Shared.qpf is the lower-resource alternative for the same trained model and same 16×16 tiles. It uses shared_core.v with a single MAC and requantizer, two feature maps in a single RAM and a common input/output buffer. The model and Python commands stay identical. Only Original uses sr_top. Keep each build's own QSF, especially the SHARED_CORE macro.

Check device EP2C5T144C8, top board_top, clock pin 17 at 50 MHz, and the pin map below against your actual PCB. Use Processing > Start Compilation. Inspect the Fitter and TimeQuest reports for successful placement, correct pin assignments and nonnegative setup/hold slack. Neither project has been fitted in Quartus or tested on a board. If both fail, save the first errors and Fitter resource report.

Program the corresponding out_Original/Original.sof or out_Shared/Shared.sof through Tools > Programmer > USB-Blaster > JTAG. Auto Detect EP2C5, Change File on the FPGA row, check Program/Configure and click Start. JTAG configuration disappears after power off. USB-TTL handles serial data after configuration. It cannot load this .sof.

## 2. Wiring

Disconnect power from both devices before connecting. Use 3.3 V TTL logic. Confirm actual TX signal levels from the adapter datasheet or measure the idle high voltage. Some jumpers only change the VCC output. For 5 V TX use a suitable level shifter. Never connect RS-232 directly. Use the board's own supply. Leave adapter VCC, 5V, 3V3, DTR, RTS and CTS disconnected.

| USB-TTL | Mini board P1 silkscreen | FPGA direction |
|---|---|---|
| TXD | 40 | RX input |
| RXD | 41 | TX output |
| GND | GND | common ground |

40 and 41 are the printed FPGA numbers on P1, not positions counted from one end. Check the exact revision. Board schematic https://www.haoyuelectronics.com/Attachment/EP2C5T144-Dev-Board/EP2C5T144E%26P2C8T144Sch.pdf

D2 (pin 3) blinks. D4 (pin 7) lights when the model packet has passed CRC. D5 (pin 9) lights during packet handling, computation and reply. The Python comparison determines correctness.

## 3. Windows PowerShell

Use Python 3.10 or later. Close other serial monitors. Replace COM5 with the converter's port.

    cd C:\FPGA\SR_UART
    py -m pip install -r requirements.txt
    py -m serial.tools.list_ports
    py send.py COM5
    py send.py COM5 "C:\Pictures\small.png" --verify
    py send.py COM5 "C:\Pictures\photo.jpg" --out output.png

The no-image test sends a deterministic random tile, compares all 1024 returned bytes to golden.py and writes selftest_32.png. Start with this test and then a small image. --verify compares all returned tiles in Python and takes extra time. The saved output always uses the returned data. If timeouts persist, check D2, COM port, logic levels, crossover and ground. Wait two seconds after interrupting a transfer before restarting. A model load failure leaves D4 off. If D4 is on and the PC sees no response, check the FPGA TX to converter RX connection.

Minimum input 16 pixels on both axes. Larger photos use the original tiling.py, step 8, with a 4-pixel margin on internal edges. Outer edges use the network's zero padding. Color photos use CNN brightness and bicubic Cb/Cr on the PC. The output defaults to a PNG beside the input. 1280×720 takes 14,151 transactions and yields 2560×1440. At 115200 8N1 the wire alone requires about 26.35 minutes (14151 × 1287 × 10 / 115200 seconds). Allow extra for the FPGA, USB latency and host processing. Elapsed time is end-to-end tile time, including optional verification.

## 4. Protocol and tests

115200 baud, 8N1, no flow control. One outstanding request. A5 hex, ASCII command M or T, payload, CRC-16/CCITT-FALSE (initial FFFF, polynomial 1021, high byte first, command plus payload). M contains 3280 signed weight bytes in layer order and C-contiguous OIHW order, then 36 signed 24-bit little-endian biases. T contains 256 row-major brightness bytes. Success is 06 hex. T success additionally returns 1024 row-major bytes then CRC over those bytes. NAK is 15 hex. A bad model must be reloaded. Partial requests time out in about 1.34 seconds.

With Icarus Verilog on PATH and Python dependencies installed, run simulate.bat. The byte timing test uses 50 MHz and 115200 baud. The two end-to-end testbenches use 8 clocks per bit for simulation speed and check model ACK, bad input CRC rejection, valid output and reply CRC. The hardware default is 434 clocks per bit.
