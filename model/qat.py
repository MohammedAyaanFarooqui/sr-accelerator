import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model.data_utils import crop_to_even, downscale, list_images, load_y
from model.dataset import SRPatchDataset
from model.evaluate import score
from model.net import TinySR
from model.quantize import calibrate

EPOCHS = 30
BATCH = 32
LR = 1e-4


def ste_round(x):
    # Forward: round(x). Backward: gradient of x (identity), because the
    # (round(x) - x) part is detached from the gradient computation.
    return x + (torch.round(x) - x).detach()


def fq_weight(w, bits=8):
    """Fake-quantize weights: snap to the INT grid, then scale back to float."""
    qmax = 2 ** (bits - 1) - 1
    s = w.detach().abs().max() / qmax          # per-tensor scale, treated as a constant
    return torch.clamp(ste_round(w / s), -qmax, qmax) * s


def fq_act(x, value_range, bits=8):
    """Fake-quantize non-negative activations onto 2**bits levels."""
    levels = 2 ** bits - 1
    s = value_range / levels
    return torch.clamp(ste_round(x / s), 0, levels) * s


def qforward(model, x, ranges):
    convs = [model.conv1, model.conv2, model.conv3]
    for i, conv in enumerate(convs):
        x = F.conv2d(x, fq_weight(conv.weight), conv.bias, padding=conv.padding)
        if i < 2:
            x = fq_act(torch.relu(x), ranges[i])
    return model.shuffle(x)


@torch.no_grad()
def val_psnr(model, ranges, val_set):
    vals = []
    for hr, lr in val_set:
        x = torch.from_numpy(lr.astype(np.float32) / 255.0)[None, None]
        out = qforward(model, x, ranges)[0, 0].numpy()
        sr = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
        vals.append(score(hr, sr)[0])
    return float(np.mean(vals))


def main():
    torch.manual_seed(0)
    model = TinySR()
    model.load_state_dict(torch.load("model/float_model.pt"))

    s1, s2 = calibrate(model)
    ranges = [float(s1 * 255.0), float(s2 * 255.0)]

    val_set = []
    for p in list_images("data/val"):
        hr = crop_to_even(load_y(p))
        val_set.append((hr, downscale(hr)))

    model.eval()
    best = val_psnr(model, ranges, val_set)
    print(f"before QAT: val PSNR with fake quantization = {best:.2f}")
    torch.save(model.state_dict(), "model/qat_model.pt")

    loader = DataLoader(SRPatchDataset("data/train"), batch_size=BATCH, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for lr_img, hr_img in loader:
            opt.zero_grad()
            loss = F.mse_loss(qforward(model, lr_img, ranges), hr_img)
            loss.backward()
            opt.step()
            total += loss.item() * lr_img.size(0)
        sched.step()

        if epoch % 3 == 0:
            model.eval()
            p = val_psnr(model, ranges, val_set)
            print(f"epoch {epoch:2d}  loss {total / len(loader.dataset):.6f}  val PSNR {p:.2f}")
            if p > best:
                best = p
                torch.save(model.state_dict(), "model/qat_model.pt")

    print(f"best val PSNR (fake-quantized): {best:.2f}")


if __name__ == "__main__":
    main()