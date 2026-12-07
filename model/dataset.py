import random

import numpy as np
import torch
from torch.utils.data import Dataset

from model.data_utils import crop_to_even, downscale, list_images, load_y


class SRPatchDataset(Dataset):
    def __init__(self, folder, hr_patch=64, scale=2, samples_per_epoch=4000):
        self.scale = scale
        self.hr_patch = hr_patch
        self.lr_patch = hr_patch // scale
        self.samples = samples_per_epoch

        # Prepare every HR/LR pair once, up front, so each sample is just a crop.
        self.pairs = []
        for path in list_images(folder):
            hr = crop_to_even(load_y(path), scale)
            if min(hr.shape) >= hr_patch:
                self.pairs.append((hr, downscale(hr, scale)))

    def __len__(self):
        return self.samples

    def __getitem__(self, idx):
        hr, lr = random.choice(self.pairs)
        lh, lw = lr.shape
        top = random.randint(0, lh - self.lr_patch)
        left = random.randint(0, lw - self.lr_patch)

        # Crop in LR coordinates, and the matching region (x scale) in HR.
        lr_p = lr[top : top + self.lr_patch, left : left + self.lr_patch]
        hr_p = hr[
            top * self.scale : (top + self.lr_patch) * self.scale,
            left * self.scale : (left + self.lr_patch) * self.scale,
        ]

        # Random flips / rotation, applied identically to both patches.
        if random.random() < 0.5:
            lr_p, hr_p = np.fliplr(lr_p), np.fliplr(hr_p)
        if random.random() < 0.5:
            lr_p, hr_p = np.flipud(lr_p), np.flipud(hr_p)
        k = random.randint(0, 3)
        lr_p, hr_p = np.rot90(lr_p, k), np.rot90(hr_p, k)

        to_tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32) / 255.0)[None]
        return to_tensor(lr_p), to_tensor(hr_p)