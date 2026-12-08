import math
import sys

import numpy as np
import torch

from model.data_utils import crop_to_even, downscale, list_images, load_y
from model.net import TinySR

N_CALIB = 20          # how many training images to calibrate on
CROP = 256            # use a 256x256 piece of each low-res image
PERCENTILE = 100    # ignore the rarest extreme activations


def quantize_weights(w, b, s_in):
    """Symmetric INT8 weights; bias expressed in the accumulator's scale."""
    s_w = np.abs(w).max() / 127.0
    w_q = np.clip(np.round(w / s_w), -127, 127).astype(np.int8)
    b_q = np.round(b / (s_in * s_w)).astype(np.int64)
    return w_q, b_q, s_w


def to_fixed_point(m):
    """Write a real multiplier m as m0 / 2**shift with m0 in [2**14, 2**15]."""
    frac, exp = math.frexp(m)              # m = frac * 2**exp, 0.5 <= frac < 1
    m0 = int(round(frac * (1 << 15)))
    shift = 15 - exp
    if m0 == (1 << 15):                    # rounding pushed us up to 2**15
        m0 >>= 1
        shift -= 1
    return m0, shift


@torch.no_grad()
def calibrate(model):
    """Find the activation scales after layer 1 and layer 2 using the float model."""
    a1_vals, a2_vals = [], []
    for path in list_images("data/train")[:N_CALIB]:
        lr = downscale(crop_to_even(load_y(path)))
        h, w = lr.shape
        top, left = max(0, (h - CROP) // 2), max(0, (w - CROP) // 2)
        lr = lr[top : top + CROP, left : left + CROP]

        x = torch.from_numpy(lr.astype(np.float32) / 255.0)[None, None]
        a1 = torch.relu(model.conv1(x))
        a2 = torch.relu(model.conv2(a1))
        a1_vals.append(a1.flatten().numpy())
        a2_vals.append(a2.flatten().numpy())

    c1 = np.percentile(np.concatenate(a1_vals), PERCENTILE)
    c2 = np.percentile(np.concatenate(a2_vals), PERCENTILE)
    return c1 / 255.0, c2 / 255.0


def main():
    weights = sys.argv[1] if len(sys.argv) > 1 else "model/float_model.pt"
    out = sys.argv[2] if len(sys.argv) > 2 else "model/int8_params.npz"

    float_model = TinySR()
    float_model.load_state_dict(torch.load("model/float_model.pt"))
    float_model.eval()

    model = TinySR()
    model.load_state_dict(torch.load(weights))
    model.eval()

    s_x0, s_out = 1.0 / 255.0, 1.0 / 255.0
    s_x1, s_x2 = calibrate(float_model)
    layers = [(model.conv1, s_x0, s_x1), (model.conv2, s_x1, s_x2), (model.conv3, s_x2, s_out)]

    params = {}
    for i, (conv, s_in, s_o) in enumerate(layers, start=1):
        w = conv.weight.detach().numpy()
        b = conv.bias.detach().numpy()
        w_q, b_q, s_w = quantize_weights(w, b, s_in)

        m = s_in * s_w / s_o
        m0, shift = to_fixed_point(m)
        assert shift > 0, "shift must be positive"
        assert np.abs(b_q).max() < 2**31, "bias does not fit in int32"

        params[f"w{i}"] = w_q
        params[f"b{i}"] = b_q.astype(np.int32)
        params[f"m0_{i}"] = np.int64(m0)
        params[f"shift_{i}"] = np.int64(shift)
        print(f"layer {i}: s_w={s_w:.5f}  multiplier={m:.6f}  m0={m0}  shift={shift}  "
              f"|w_q| max={np.abs(w_q).max()}  |bias| max={np.abs(b_q).max()}")

    np.savez(out, **params)
    print(f"saved{out}")


if __name__ == "__main__":
    main()