import numpy as np


def load_params(path="model/int8_params.npz"):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def conv2d_int(x, w, b):
    """Integer convolution with zero padding.
    x: (Cin, H, W) ints, w: (Cout, Cin, K, K) ints, b: (Cout,) ints.
    Returns the raw int accumulator, shape (Cout, H, W)."""
    cin, h, wd = x.shape
    cout, _, k, _ = w.shape
    pad = k // 2
    xp = np.pad(x.astype(np.int64), ((0, 0), (pad, pad), (pad, pad)))
    acc = np.zeros((cout, h, wd), dtype=np.int64)
    for ky in range(k):
        for kx in range(k):
            patch = xp[:, ky : ky + h, kx : kx + wd]                      # (Cin, H, W)
            acc += np.einsum("oc,chw->ohw", w[:, :, ky, kx].astype(np.int64), patch)
    acc += b.astype(np.int64)[:, None, None]
    return acc


def requantize(acc, m0, shift):
    """acc * m0 / 2**shift, rounded half up, clamped to 0..255 (the clamp is the ReLU)."""
    out = (acc * m0 + (1 << (shift - 1))) >> shift
    return np.clip(out, 0, 255)


def pixel_shuffle_int(x, r=2):
    """(r*r, H, W) -> (H*r, W*r), matching PyTorch's PixelShuffle."""
    _, h, w = x.shape
    out = np.zeros((h * r, w * r), dtype=x.dtype)
    for i in range(r):
        for j in range(r):
            out[i::r, j::r] = x[i * r + j]
    return out


def upscale_int(params, y_lr, stats=None):
    """uint8 low-res image in, uint8 high-res image out, integers only."""
    x = y_lr.astype(np.int64)[None]                       # (1, H, W)
    for i in (1, 2, 3):
        acc = conv2d_int(x, params[f"w{i}"], params[f"b{i}"])
        if stats is not None:
            stats[i] = max(stats.get(i, 0), int(np.abs(acc).max()))
        x = requantize(acc, int(params[f"m0_{i}"]), int(params[f"shift_{i}"]))
    return pixel_shuffle_int(x).astype(np.uint8)