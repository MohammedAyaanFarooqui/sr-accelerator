import numpy as np
import torch
import torch.nn.functional as F

from model.data_utils import crop_to_even, downscale, list_images, load_y
from model.evaluate import score
from model.net import TinySR
from model.quantize import calibrate


def fake_quant_weight(w, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        s = w.abs().amax(dim=(1, 2, 3), keepdim=True) / qmax   # one scale per output channel
    else:
        s = w.abs().max() / qmax                                 # one scale for the whole tensor
    return torch.clamp(torch.round(w / s), -qmax, qmax) * s


def fake_quant_act(x, value_range, bits):
    scale = value_range / (2 ** bits - 1)
    return torch.clamp(torch.round(x / scale), 0, 2 ** bits - 1) * scale


@torch.no_grad()
def run(model, y_lr, w_bits, a_bits, per_channel, ranges):
    convs = [model.conv1, model.conv2, model.conv3]
    x = torch.from_numpy(y_lr.astype(np.float32) / 255.0)[None, None]
    for i, conv in enumerate(convs):
        w = conv.weight
        if w_bits is not None:
            w = fake_quant_weight(w, w_bits, per_channel)
        x = F.conv2d(x, w, conv.bias, padding=conv.padding)
        if i < 2:
            x = torch.relu(x)
            if a_bits is not None:
                x = fake_quant_act(x, ranges[i], a_bits)
    out = model.shuffle(x)[0, 0].numpy()
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


CONFIGS = [
    ("float",          None, None, False),
    ("W8 tensor",      8,    None, False),
    ("W8 channel",     8,    None, True),
    ("A8 only",        None, 8,    False),
    ("A10 only",       None, 10,   False),
    ("W8 A8 tensor",   8,    8,    False),
    ("W8 A8 channel",  8,    8,    True),
    ("W8 A10 channel", 8,    10,   True),
]


def main():
    model = TinySR()
    model.load_state_dict(torch.load("model/float_model.pt"))
    model.eval()
    s1, s2 = calibrate(model)
    ranges = [s1 * 255.0, s2 * 255.0]          # undo the /255 to get the value range back

    images = {}
    for name in ("set5", "set14"):
        images[name] = []
        for p in list_images(f"data/{name}"):
            hr = crop_to_even(load_y(p))
            images[name].append((hr, downscale(hr)))

    print(f"{'config':<16}{'set5':>8}{'d5':>8}{'set14':>8}{'d14':>8}")
    base = {}
    for label, wb, ab, pc in CONFIGS:
        row = {}
        for name, items in images.items():
            row[name] = np.mean([score(hr, run(model, lr, wb, ab, pc, ranges))[0] for hr, lr in items])
        if label == "float":
            base = dict(row)
        print(f"{label:<16}{row['set5']:>8.2f}{row['set5'] - base['set5']:>8.2f}"
              f"{row['set14']:>8.2f}{row['set14'] - base['set14']:>8.2f}")


if __name__ == "__main__":
    main()