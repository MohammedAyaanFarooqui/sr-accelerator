"""Benchmark the TinySR FPGA x2 upscaler on Set5.

Put this file next to send.py, golden.py, tiling.py and int8_qat_params.npz.

Examples (PowerShell):
    py bench_set5.py COM4 --set5 set5
    py bench_set5.py COM4 --set5 set5 --cpu --verify
    py bench_set5.py COM4 --set5 set5 --mode direct
"""
import argparse, csv, time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

import send                              # reuse model_bytes(), exchange(), process()
from golden import load_params, upscale_int
from tiling import tile_origins

ROOT = Path(__file__).resolve().parent
EXTS = {'.png', '.bmp', '.jpg', '.jpeg'}


# ---------------------------------------------------------------- metrics
def y_channel(img):
    """Luma (Y) of an image as float64. The network only upscales Y, so Y is
    what super-resolution papers measure PSNR/SSIM on."""
    return np.asarray(img.convert('YCbCr').split()[0], dtype=np.float64)


def shave(a, n):
    """Drop n border pixels on every side (standard practice for x2 SR,
    because borders are affected by padding in the conv layers)."""
    return a[n:-n, n:-n] if n else a


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return float('inf') if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def ssim(a, b):
    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        return None                      # pip install scikit-image to enable
    return float(structural_similarity(a, b, data_range=255))


# ---------------------------------------------------------------- serial helper
class CountingPort:
    """Wraps the serial port and counts write() calls, so we can tell how many
    packets were re-sent (retries) without touching send.py."""
    def __init__(self, port):
        self.port = port
        self.writes = 0

    def write(self, data):
        self.writes += 1
        return self.port.write(data)

    def __getattr__(self, name):         # read(), reset_input_buffer(), ...
        return getattr(self.port, name)


# ---------------------------------------------------------------- runners
def run_fpga(port, p, img, verify):
    """Upscale img on the FPGA. Returns (image, tiles, seconds, retries)."""
    tiles = len(tile_origins(img.width, 16)) * len(tile_origins(img.height, 16))
    port.writes = 0
    bad = [0]

    def transfer(tile):
        res = send.exchange(port, b'T', tile.tobytes())
        if verify:
            bad[0] += int(np.count_nonzero(res != upscale_int(p, tile)))
        return res

    t0 = time.perf_counter()
    out = send.process(img, transfer)
    secs = time.perf_counter() - t0
    if verify and bad[0]:
        raise RuntimeError(f'{bad[0]} pixels differ from the Python golden model')
    return out, tiles, secs, port.writes - tiles


def run_cpu(p, img):
    """Same tiling and same integer math, but computed by numpy on the PC."""
    t0 = time.perf_counter()
    out = send.process(img, lambda tile: upscale_int(p, tile))
    return out, time.perf_counter() - t0


# ---------------------------------------------------------------- comparison picture
def make_comparison(panels, path):
    """panels = [(label, PIL image), ...] all the same size, drawn side by side."""
    w, h = panels[0][1].size
    bar, gap = 26, 6
    canvas = Image.new('RGB', (len(panels) * w + (len(panels) - 1) * gap, h + bar), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (label, im) in enumerate(panels):
        x = i * (w + gap)
        canvas.paste(im.convert('RGB'), (x, bar))
        draw.text((x + 4, 6), label, fill='black')
    canvas.save(path, format='PNG')


# ---------------------------------------------------------------- main
def main():
    import serial
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('port', help='e.g. COM4')
    ap.add_argument('--set5', type=Path, default=ROOT / 'set5', help='folder with the Set5 images')
    ap.add_argument('--baud', type=int, default=1000000, help='must match N in board_top.v')
    ap.add_argument('--timeout', type=float, default=1.0, help='serial read timeout in seconds')
    ap.add_argument('--mode', choices=['lr', 'direct'], default='lr',
                    help='lr: shrink image x2 first, upscale it, compare with the original (real benchmark)\n'
                         'direct: upscale the image as-is (no ground truth, speed only)')
    ap.add_argument('--verify', action='store_true', help='check every FPGA tile against the Python golden model')
    ap.add_argument('--cpu', action='store_true', help='also run the golden model on the PC for timing and a bit-exact check')
    args = ap.parse_args()

    files = sorted(f for f in args.set5.iterdir() if f.suffix.lower() in EXTS and f.is_file())
    if not files:
        ap.error(f'no images found in {args.set5}')
    outdir = args.set5 / 'result'
    outdir.mkdir(exist_ok=True)

    p = load_params(ROOT / 'int8_qat_params.npz')
    rows = []

    with serial.Serial(args.port, args.baud, timeout=args.timeout, write_timeout=4) as raw:
        time.sleep(0.15)
        raw.reset_input_buffer()
        port = CountingPort(raw)
        send.exchange(port, b'M', send.model_bytes(p))      # weights are sent only once
        print('Model acknowledged.\n')

        for f in files:
            name = f.stem
            hr = ImageOps.exif_transpose(Image.open(f)).convert('RGB')

            if args.mode == 'lr':
                hr = hr.crop((0, 0, hr.width // 2 * 2, hr.height // 2 * 2))    # even size
                inp = hr.resize((hr.width // 2, hr.height // 2), Image.Resampling.BICUBIC)
            else:
                inp = hr
            if min(inp.size) < 16:
                print(f'{name}: skipped, input smaller than 16 px')
                continue

            print(f'=== {name}: input {inp.size}')
            try:
                sr, tiles, secs, retries = run_fpga(port, p, inp, args.verify)
            except Exception as e:
                print(f'{name}: FAILED ({e})\n')
                continue

            sr.save(outdir / f'result_{name}.png', format='PNG')
            bicubic = inp.resize(sr.size, Image.Resampling.BICUBIC)   # classic baseline

            row = dict(image=name, input=f'{inp.width}x{inp.height}', output=f'{sr.width}x{sr.height}',
                       tiles=tiles, retries=retries, seconds=round(secs, 2),
                       ms_per_tile=round(1000 * secs / tiles, 2), tiles_per_s=round(tiles / secs, 1),
                       psnr_bicubic='', psnr_fpga='', ssim_bicubic='', ssim_fpga='',
                       cpu_seconds='', cpu_match='')

            if args.mode == 'lr':
                ref, a, b = y_channel(hr), y_channel(bicubic), y_channel(sr)
                ref, a, b = shave(ref, 2), shave(a, 2), shave(b, 2)
                row['psnr_bicubic'], row['psnr_fpga'] = round(psnr(ref, a), 2), round(psnr(ref, b), 2)
                sa, sb = ssim(ref, a), ssim(ref, b)
                row['ssim_bicubic'] = '' if sa is None else round(sa, 4)
                row['ssim_fpga'] = '' if sb is None else round(sb, 4)
                panels = [(f'Bicubic x2  PSNR {row["psnr_bicubic"]} dB', bicubic),
                          (f'FPGA x2  PSNR {row["psnr_fpga"]} dB', sr),
                          ('Original (ground truth)', hr)]
            else:
                panels = [('Original, bicubic x2', bicubic), ('FPGA x2', sr)]
            make_comparison(panels, outdir / f'comparison_{name}.png')

            if args.cpu:
                cpu_sr, cpu_s = run_cpu(p, inp)
                row['cpu_seconds'] = round(cpu_s, 2)
                row['cpu_match'] = bool(np.array_equal(np.asarray(sr), np.asarray(cpu_sr)))

            rows.append(row)
            print(f'    {tiles} tiles, {secs:.1f} s, {row["ms_per_tile"]} ms/tile, {retries} retries'
                  + (f', PSNR bicubic {row["psnr_bicubic"]} -> FPGA {row["psnr_fpga"]} dB'
                     if args.mode == 'lr' else '') + '\n')

    if not rows:
        print('No images were processed.')
        return

    with open(outdir / 'benchmark.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print('Summary')
    print(f'{"image":<12}{"tiles":>7}{"sec":>8}{"ms/tile":>9}{"retry":>7}{"PSNR bic":>10}{"PSNR fpga":>11}{"SSIM fpga":>11}')
    for r in rows:
        print(f'{r["image"]:<12}{r["tiles"]:>7}{r["seconds"]:>8}{r["ms_per_tile"]:>9}{r["retries"]:>7}'
              f'{r["psnr_bicubic"]!s:>10}{r["psnr_fpga"]!s:>11}{r["ssim_fpga"]!s:>11}')
    if args.mode == 'lr':
        mb = np.mean([r['psnr_bicubic'] for r in rows])
        mf = np.mean([r['psnr_fpga'] for r in rows])
        print(f'{"average":<12}{"":>7}{"":>8}{"":>9}{"":>7}{mb:>10.2f}{mf:>11.2f}')
    if args.cpu:
        print('\nCPU golden model vs FPGA bit-exact:', all(r['cpu_match'] for r in rows))
        print('CPU seconds per image:', {r['image']: r['cpu_seconds'] for r in rows})
    print('\nSaved to', outdir)


if __name__ == '__main__':
    main()
