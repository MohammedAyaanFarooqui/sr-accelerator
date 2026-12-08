from pathlib import Path

import numpy as np

from model.data_utils import crop_to_even, downscale, list_images, load_y
from model.golden import conv2d_int, load_params, pixel_shuffle_int, requantize

OUT = Path("tb/vectors")
CROP = 16


def write_hex(path, values, width_bits):
    """One value per line, as hex of the given width (negatives become two's complement)."""
    digits = width_bits // 4
    mask = (1 << width_bits) - 1
    lines = [f"{int(v) & mask:0{digits}x}" for v in np.asarray(values).flatten()]
    path.write_text("\n".join(lines) + "\n")


def read_hex(path, width_bits, signed):
    vals = [int(tok, 16) for tok in path.read_text().split()]
    if signed:
        half = 1 << (width_bits - 1)
        vals = [v - (1 << width_bits) if v >= half else v for v in vals]
    return np.array(vals, dtype=np.int64)


def forward_stages(params, y_lr):
    """Same math as golden.upscale_int, but keeps every intermediate result."""
    stages = {}
    x = y_lr.astype(np.int64)[None]
    for i in (1, 2, 3):
        acc = conv2d_int(x, params[f"w{i}"], params[f"b{i}"])
        x = requantize(acc, int(params[f"m0_{i}"]), int(params[f"shift_{i}"]))
        stages[f"acc{i}"] = acc
        stages[f"act{i}"] = x
    stages["out"] = pixel_shuffle_int(x)
    return stages


def make_inputs():
    lr_full = downscale(crop_to_even(load_y(list_images("data/set5")[0])))
    h, w = lr_full.shape
    top, left = h // 2 - CROP // 2, w // 2 - CROP // 2
    rng = np.random.default_rng(0)
    return {
        "natural": lr_full[top : top + CROP, left : left + CROP],
        "noise": rng.integers(0, 256, (CROP, CROP), dtype=np.uint8),
        "white": np.full((CROP, CROP), 255, dtype=np.uint8),
    }


def main():
    params = load_params("model/int8_qat_params.npz")
    OUT.mkdir(parents=True, exist_ok=True)

    for i in (1, 2, 3):
        w, b = params[f"w{i}"], params[f"b{i}"].astype(np.int64)
        write_hex(OUT / f"w{i}.hex", w, 8)
        write_hex(OUT / f"b{i}.hex", b, 24)
        assert np.array_equal(read_hex(OUT / f"w{i}.hex", 8, True), w.flatten())
        assert np.array_equal(read_hex(OUT / f"b{i}.hex", 24, True), b)
        print(f"layer {i}: weights {w.shape} -> w{i}.hex, {len(b)} biases -> b{i}.hex")

    lines = []
    for i in (1, 2, 3):
        lines.append(f"localparam integer M0_{i} = {int(params[f'm0_{i}'])};")
        lines.append(f"localparam integer SHIFT_{i} = {int(params[f'shift_{i}'])};")
    Path("rtl/params.vh").write_text("\n".join(lines) + "\n")

    for name, img in make_inputs().items():
        stages = forward_stages(params, img)
        write_hex(OUT / f"{name}_in.hex", img, 8)
        for i in (1, 2, 3):
            write_hex(OUT / f"{name}_acc{i}.hex", stages[f"acc{i}"], 24)
            write_hex(OUT / f"{name}_act{i}.hex", stages[f"act{i}"], 8)
        write_hex(OUT / f"{name}_out.hex", stages["out"], 8)
        print(f"{name}: wrote input, per-layer accumulators and activations, final output")


if __name__ == "__main__":
    main()