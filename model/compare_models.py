import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from model.data_utils import bicubic_upscale, crop_to_even, downscale, list_images, load_y
from model.evaluate import score
from model.golden import load_params, upscale_int


def degrade(lr, seed):
    """Mild real-world damage: noise (sigma 2 grey levels) then JPEG quality 80."""
    rng = np.random.default_rng(seed)
    noisy = np.clip(np.rint(lr.astype(np.float32) + rng.normal(0, 2, lr.shape)), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(noisy).save(buf, "JPEG", quality=80)
    buf.seek(0)
    return np.array(Image.open(buf), dtype=np.uint8)


def flat_test(infer):
    """One 12x12 square per grey level. After 2x upscaling, the centre 2x2 of each square
    should be a single grey level. Counts the squares where it is not (a repeating 2x2 pattern)."""
    image = np.arange(256, dtype=np.uint8).reshape(16, 16).repeat(12, 0).repeat(12, 1)
    out = infer(image)
    cells = out.reshape(16, 24, 16, 24).transpose(0, 2, 1, 3)[:, :, 12:14, 12:14].reshape(256, 4)
    spans = np.ptp(cells.astype(np.int16), axis=1)
    return int((spans != 0).sum()), float(spans.mean())


def main():
    paths = sys.argv[1:]
    if not paths:
        sys.exit("usage: python -m model.compare_models <params.npz> [<params.npz> ...]")
    models = {"bicubic": bicubic_upscale}
    for p in paths:
        params = load_params(p)
        models[Path(p).parent.name + "/" + Path(p).stem] = (lambda prm: (lambda lr: upscale_int(prm, lr)))(params)

    images = []
    for folder in ("set5", "set14"):
        for path in list_images(f"data/{folder}"):
            hr = crop_to_even(load_y(path))
            lr = downscale(hr)
            images.append((hr, lr, degrade(lr, seed=len(images))))

    print(f"{len(images)} images (Set5 + Set14)")
    print(f"{'model':<28}{'clean PSNR':>11}{'clean SSIM':>11}{'degraded PSNR':>14}{'uneven greys':>13}{'mean span':>10}")
    for name, infer in models.items():
        clean = np.mean([score(hr, infer(lr)) for hr, lr, _ in images], axis=0)
        dirty = np.mean([score(hr, infer(d))[0] for hr, _, d in images])
        uneven, span = flat_test(infer)
        print(f"{name:<28}{clean[0]:>11.3f}{clean[1]:>11.4f}{dirty:>14.3f}{uneven:>10}/256{span:>10.3f}")


if __name__ == "__main__":
    main()