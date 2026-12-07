import torch.nn as nn


class TinySR(nn.Module):
    def __init__(self, channels=16, scale=2):
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(channels, scale * scale, kernel_size=3, padding=1)
        self.act = nn.ReLU()
        self.shuffle = nn.PixelShuffle(scale)

    def forward(self, x):
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = self.conv3(x)          # no ReLU on the last conv: outputs can be any value
        return self.shuffle(x)     # (B, 4, H, W) -> (B, 1, 2H, 2W)