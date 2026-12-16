import sys
from pathlib import Path

import numpy as np
from PIL import Image

from model.data_utils import bicubic_upscale
from model.evaluate import score
from model.golden import load_params, upscale_int
from model.tiling import stitch

TILE = 32
PARAMS = "model/int8_qat_params.npz"


def upscale_y(params, y):
    """Run the integer model on a brightness plane, tile by tile like the hardware does."""
    if min(y.shape) < TILE:                       # too small to tile: do it in one piece
        return upscale_int(params, y)
    out, count = stitch(y, TILE, lambda t: upscale_int(params, t))
    assert np.all(count >= 1)
    return out.astype(np.uint8)


def upscale_color(params, img, y_override=None):
    """Upscale an RGB image 2x: brightness with the network, color with bicubic."""
    y, cb, cr = img.convert("YCbCr").split()
    y_up = y_override if y_override is not None else upscale_y(params, np.array(y, dtype=np.uint8))
    assert y_up.shape == (img.height * 2, img.width * 2), \
        f"brightness plane is {y_up.shape[::-1]} but the output should be {(img.width * 2, img.height * 2)}"
    size = (img.width * 2, img.height * 2)
    merged = Image.merge("YCbCr", (Image.fromarray(y_up),
                                   cb.resize(size, Image.BICUBIC),
                                   cr.resize(size, Image.BICUBIC)))
    return merged.convert("RGB"), y_up


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit("usage: python -m model.upscale_image <image> [--demo] [--y=<hardware brightness png>]")
    demo = "--demo" in sys.argv
    y_arg = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--y=")), None)

    path = Path(args[0]).expanduser()
    params_path = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--params=")), PARAMS)
    tag = "" if params_path == PARAMS else "_" + Path(params_path).parent.name
    params = load_params(params_path)
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    img = Image.open(path).convert("RGB")
    if demo:                                      # shrink first, so the original can be the answer key
        w, h = img.width // 2 * 2, img.height // 2 * 2
        original = img.crop((0, 0, w, h))
        lowres = original.resize((w // 2, h // 2), Image.BICUBIC)
        lowres.save(out_dir / f"{path.stem}_lowres.png")
    else:                                         # treat the picture itself as the low-res input
        lowres = img

    y_override = np.array(Image.open(y_arg).convert("L"), dtype=np.uint8) if y_arg else None
    sr, y_up = upscale_color(params, lowres, y_override)
    bic = lowres.resize((lowres.width * 2, lowres.height * 2), Image.BICUBIC)
    sr.save(out_dir / f"{path.stem}_x2_model{tag}.png")
    bic.save(out_dir / f"{path.stem}_x2_bicubic.png")
    print(f"{path.name}: {lowres.width}x{lowres.height} -> {sr.width}x{sr.height}")

    if demo:
        ref = np.array(original.convert("YCbCr").split()[0], dtype=np.uint8)
        y_low = np.array(lowres.convert("YCbCr").split()[0], dtype=np.uint8)
        print(f"brightness PSNR vs original: model {score(ref, y_up)[0]:.2f} dB, "
              f"bicubic {score(ref, bicubic_upscale(y_low))[0]:.2f} dB")


if __name__ == "__main__":
    main()