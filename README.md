# TinySR · 2× image super-resolution on FPGA

TinySR doubles an image’s width and height with a three-layer convolutional neural network. The **Cyclone II** implementation uses **INT8 weights** and shares four multiply–accumulate (MAC) units across all three layers. It fits in **1,736 logic elements** and runs from a **50 MHz** clock. A separate, parameterized Verilog core targets the **Xilinx Zynq-7000**.

[Architecture](#network-architecture) · [Run on Cyclone II](#run-on-cyclone-ii) · [Implementation results](#implementation-results) · [Image quality](#image-quality) · [Verification](#verification)

## Network architecture

![A 16 × 16 luminance tile passes through Conv1, ReLU, Conv2, ReLU and Conv3. PixelShuffle maps four channels to a 32 × 32 output.](docs/images/tinysr-architecture.png)

[Open the vector diagram](docs/images/tinysr-architecture.svg) · [PyTorch model](model/net.py) · [Integer reference](fpga/cyclone2/golden.py)

All three convolutions operate at the input resolution. **Conv3 predicts four values per location.** PixelShuffle places them in a 2 × 2 block, in the order top left, top right, bottom left and bottom right. For example, the diagram shows how channels 0–3 at row 7, column 6 become pixels in rows 14–15 and columns 12–13. Coordinates start at zero.

The diagram shows selected feature maps computed from a synthetic tile using the original INT8 weights. Colors identify the channels. For color images, the [Python host](fpga/cyclone2/send.py) sends the Y channel to the FPGA, resizes Cb and Cr with bicubic interpolation, then combines all three channels.

| Stage | Kernel | Channels | Output (H × W × C) | Weights + biases |
|---|---|---|---|---:|
| Conv1 + ReLU | 5 × 5 | 1 → 16 | 16 × 16 × 16 | 400 + 16 |
| Conv2 + ReLU | 3 × 3 | 16 → 16 | 16 × 16 × 16 | 2,304 + 16 |
| Conv3 | 3 × 3 | 16 → 4 | 16 × 16 × 4 | 576 + 4 |
| PixelShuffle ×2 | — | 4 → 1 | 32 × 32 × 1 | 0 |

The model has **3,316 trainable parameters** and performs **839,680 MACs per 16 × 16 tile**, counting padded taps. Each convolution uses stride 1 and zero padding.

The floating-point model applies ReLU after Conv1 and Conv2. Conv3 feeds PixelShuffle directly. On the FPGA, the [requantizer](fpga/cyclone2/rtl/requant.v) scales and rounds each signed 20-bit sum, then clips the result to 0–255. The lower bound implements ReLU in the hidden layers. The final clamp keeps the output within the 8-bit pixel range.

## Run on Cyclone II

### 1. Set up the host

Use Python 3 with pip. Run these commands in PowerShell and keep the terminal in the Cyclone II directory for the remaining examples.

```powershell
git clone https://github.com/MohammedAyaanFarooqui/sr-accelerator.git
Set-Location sr-accelerator\fpga\cyclone2
python -m pip install -r requirements.txt
```

The [original quantized weights](fpga/cyclone2/int8_qat_params.npz) ship with the project. The default profile uses them directly. The optional `Detail` and `Smooth` profiles each require their own `int8_qat_params.npz` inside a folder named after the profile.

### 2. Build and program the FPGA

1. Open [Shared.qpf](fpga/cyclone2/Shared.qpf) in **Quartus II 13.0 SP1** with Cyclone II support. The project targets `EP2C5T144C8` and uses `board_top` as its top-level module.
2. Check the [pin assignments](fpga/cyclone2/Shared.qsf) against your board. The [clock constraint](fpga/cyclone2/uart.sdc) specifies a 20 ns period.
3. Run **Processing → Start Compilation** and check the Fitter and TimeQuest summaries.
4. In **Tools → Programmer**, select USB-Blaster and JTAG. Load `out_Shared/Shared.sof`, select **Program/Configure** and start programming.

Use a 3.3 V logic-level USB–UART adapter for image transfers. Cross TX and RX and connect the grounds. The board supplies the clock.

| FPGA signal | Pin | Connection |
|---|---:|---|
| `clk50` | 17 | On-board 50 MHz oscillator |
| `uart_rx` | 40 | USB–UART TX |
| `uart_tx` | 41 | USB–UART RX |
| Ground | GND | USB–UART GND |

### 3. Check the serial link

Replace `COM5` with the port shown by the first command. The sender defaults to **1,500,000 baud, 8N1**. The [UART controller](fpga/cyclone2/rtl/board_top.v) uses 33 clock cycles per bit at 50 MHz.

```powershell
python -m serial.tools.list_ports
python send.py COM5
```

With no image argument, the sender generates a 32 × 32 test image. It checks nine overlapping tiles against the Python reference and compares the reconstructed 64 × 64 image with whole-image inference. A successful run includes this line.

```text
PASS: 8448 returned pixel values matched Python
```

### 4. Upscale an image

Use an input at least 16 pixels wide and high. The first command checks every returned tile. The second requests full replies for comparison. Choose unused output filenames.

```powershell
python send.py COM5 photo.png --verify --out compact.png
python send.py COM5 photo.png --full --verify --out full.png
```

For timing comparisons, omit `--verify` from both commands so the timed loop excludes Python reference inference.

## How the hardware works

The [shared core](fpga/cyclone2/rtl/shared_core.v) reads one activation and broadcasts it to four MAC lanes. Each lane reads a different signed INT8 weight from its own M4K memory bank. The four sums pass through one shared requantizer. The final layer uses the lane index to select the output row and column offsets, implementing PixelShuffle during the write.

The three kernels give each prediction a **9 × 9 receptive field**. Neighboring 16 × 16 input tiles normally start eight pixels apart. For each interior tile, only predictions for the central 8 × 8 input region are needed. The FPGA can therefore return just the central 16 × 16 output region. Edge tiles keep their full replies.

| UART command | Host payload | FPGA response on success |
|---|---|---|
| `M` · load model | 3,280 weight bytes and 108 bias bytes | ACK |
| `T` · full tile | 256 luminance bytes | ACK, 1,024 pixel bytes and CRC |
| `C` · compact tile | 256 luminance bytes | ACK, 256 pixel bytes and CRC |

Compact mode reduces the **returned pixel payload by 75% per interior tile**. The FPGA still computes the complete tile. Every request begins with `0xA5`, followed by a command, payload and CRC-16/CCITT-FALSE over the command and payload. The [sender](fpga/cyclone2/send.py) checks the response CRC and retries failed transfers up to twice.

## Implementation results

### Cyclone II · shared four-MAC core

The [Fitter summary](results/cyclone2/Shared.fit.summary) reports a successful fit on the EP2C5T144C8. Embedded memory has the highest utilization.

| Resource | Used | Available | Utilization |
|---|---:|---:|---:|
| Logic elements | 1,736 | 4,608 | 38% |
| Memory bits | 106,496 | 119,808 | 89% |
| 9-bit multiplier elements | 8 | 26 | 31% |
| I/O pins | 6 | 89 | 7% |

[TimeQuest](results/cyclone2/Shared.sta.summary) reports minimum setup slack of **+3.273 ns** and minimum hold slack of **+0.215 ns** across the reported models at 50 MHz.

[PowerPlay](results/cyclone2/Shared.pow.summary) estimates **53.12 mW** of total thermal power with **low confidence** due to insufficient switching activity data. This estimate predates the published fit. Reproducing the activity-based analysis requires the external `TinySR_Power/board_top.vcd` referenced by the project. The report does not measure power at the board supply.

### Zynq-7000 · parameterized RTL

![Vivado Device view with the placed logic highlighted in cyan on the FPGA floorplan.](docs/images/vivado-device.webp)

*Vivado Device view of the FPGA layout. The routed design uses the parameterized [`sr_top`](rtl/sr_top.v) core.*

| Vivado report | Result for XC7Z020-CLG400-1 |
|---|---|
| [Utilization](results/utilization.rpt) | 1,123 LUTs, 1,855 registers, 18.5 block RAM tiles and 39 DSPs |
| [Timing](results/timing.rpt) | 100 MHz constraint with +0.761 ns setup and +0.104 ns hold slack |
| [Power](results/power.rpt) | 0.213 W estimated on-chip power, medium confidence |

The Vivado and Quartus reports cover different devices, core configurations and clock constraints. A direct energy-efficiency comparison would require the same workload and measurement method.

## Image quality

The [floating-point evaluation](results/phase1_float_results.txt) compares the 2× CNN with bicubic interpolation. The means below describe the software model. Separate hardware example outputs are available for [Baby](results/cyclone2/images/baby_fpga_x2.png) and [Bird](results/cyclone2/images/bird_fpga_x2.png).

| Dataset | Bicubic PSNR | TinySR FP32 PSNR | Gain | Bicubic SSIM | TinySR FP32 SSIM |
|---|---:|---:|---:|---:|---:|
| Set5 | 32.33 dB | 33.88 dB | +1.55 dB | 0.9293 | 0.9425 |
| Set14 | 28.99 dB | 30.20 dB | +1.21 dB | 0.8707 | 0.8978 |

To benchmark the FPGA, put the Set5 reference images in `data/set5` at the repository root. The [Set5 script](fpga/cyclone2/bench_set5.py) uses full tile replies and defaults to 1 Mbps. Pass the board baud rate explicitly. Install scikit-image to include SSIM.

```powershell
python -m pip install scikit-image
python bench_set5.py COM5 --set5 ..\..\data\set5 --baud 1500000 --mode lr --verify --cpu
```

The benchmark writes comparison images and `benchmark.csv` to `data/set5/result`. Use `send.py` for compact-mode timing.

## Verification

| Check | How to run it | What it covers |
|---|---|---|
| UART simulation | Run [`.\simulate.bat`](fpga/cyclone2/simulate.bat) in `fpga/cyclone2` with Icarus Verilog and Python on PATH | Baud timing, model acknowledgement, corrupt tile rejection, full reply and CRC |
| Board self-test | Run `python send.py COM5` in `fpga/cyclone2` | One compact reply, eight full replies and pixel-exact reconstruction |
| Generic RTL | Run `make -f Makefile.top` in [`tb/`](tb/) with GNU Make, Icarus Verilog, cocotb and the model dependencies | Parameterized top-level inference against the integer reference |

## Source guide

| Area | Entry points |
|---|---|
| Data and training | [Dataset preparation](scripts/download_data.py) · [Training](model/train.py) · [Evaluation](model/evaluate.py) |
| Quantization | [Post-training quantization](model/quantize.py) · [Quantization-aware training](model/qat.py) · [Cyclone II export](model/export_c2.py) |
| Generic RTL | [Convolution](rtl/conv_layer.v) · [MAC](rtl/mac.v) · [Top level](rtl/sr_top.v) |
| Cyclone II | [Quartus project](fpga/cyclone2/Shared.qpf) · [Board controller](fpga/cyclone2/rtl/board_top.v) · [Host application](fpga/cyclone2/send.py) |
