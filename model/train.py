import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model.dataset import SRPatchDataset
from model.evaluate import evaluate_folder
from model.net import TinySR

EPOCHS = 60
BATCH = 32
LR = 1e-3


def main():
    torch.manual_seed(0)
    train_ds = SRPatchDataset("data/train", hr_patch=64, scale=2, samples_per_epoch=4000)
    loader = DataLoader(train_ds, batch_size=BATCH, num_workers=0)

    model = TinySR()
    loss_fn = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.5)

    best = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for lr_img, hr_img in loader:
            opt.zero_grad()
            loss = loss_fn(model(lr_img), hr_img)
            loss.backward()
            opt.step()
            total += loss.item() * lr_img.size(0)
        sched.step()

        if epoch % 5 == 0 or epoch == 1:
            rows = evaluate_folder(model, "data/val")
            val_psnr = sum(r[3] for r in rows) / len(rows)
            bic_psnr = sum(r[1] for r in rows) / len(rows)
            print(f"epoch {epoch:3d}  loss {total / len(train_ds):.6f}  "
                  f"val PSNR {val_psnr:.2f} (bicubic {bic_psnr:.2f})")
            if val_psnr > best:
                best = val_psnr
                torch.save(model.state_dict(), "model/float_model.pt")

    print(f"best val PSNR: {best:.2f}")


if __name__ == "__main__":
    main()