import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from model.data_utils import bicubic_upscale, crop_to_even, downscale, list_images, load_y
from model.net import TinySR


@torch.no_grad()
def upscale_float(model, y_lr):
    """uint8 low-res image in, uint8 high-res image out."""
    x = torch.from_numpy(y_lr.astype(np.float32) / 255.0)[None, None]
    out = model(x)[0, 0].numpy()
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def score(ref, test, border=2):
    ref = ref[border:-border, border:-border]
    test = test[border:-border, border:-border]
    return psnr(ref, test, data_range=255), ssim(ref, test, data_range=255)


def evaluate_folder(model, folder, scale=2):
    model.eval()
    rows = []
    for path in list_images(folder):
        hr = crop_to_even(load_y(path), scale)
        lr = downscale(hr, scale)
        bic = bicubic_upscale(lr, scale)
        sr = upscale_float(model, lr)
        rows.append((path.name, *score(hr, bic), *score(hr, sr)))
    return rows


def print_table(rows):
    print(f"{'image':<20}{'bic PSNR':>10}{'bic SSIM':>10}{'sr PSNR':>10}{'sr SSIM':>10}")
    for r in rows:
        print(f"{r[0]:<20}{r[1]:>10.2f}{r[2]:>10.4f}{r[3]:>10.2f}{r[4]:>10.4f}")
    means = np.mean([r[1:] for r in rows], axis=0)
    print(f"{'MEAN':<20}{means[0]:>10.2f}{means[1]:>10.4f}{means[2]:>10.2f}{means[3]:>10.4f}")


def save_comparison(hr, bic, sr, path, crop=64, zoom=4):
    """Zoomed center crop: bicubic | model | original, side by side."""
    h, w = hr.shape
    top, left = h // 2 - crop // 2, w // 2 - crop // 2
    tiles = []
    for im in (bic, sr, hr):
        patch = im[top : top + crop, left : left + crop]
        big = Image.fromarray(patch).resize((crop * zoom, crop * zoom), Image.NEAREST)
        tiles.append(np.array(big))
    Image.fromarray(np.hstack(tiles)).save(path)


if __name__ == "__main__":
    model = TinySR()
    model.load_state_dict(torch.load("model/float_model.pt"))
    Path("results").mkdir(exist_ok=True)
    for name in ("set5", "set14"):
        print(f"\n== {name} ==")
        print_table(evaluate_folder(model, f"data/{name}"))
        for path in list_images(f"data/{name}"):
            hr = crop_to_even(load_y(path))
            lr = downscale(hr)
            save_comparison(hr, bicubic_upscale(lr), upscale_float(model, lr),
                            f"results/{name}_{path.stem}.png")