"""unet.py — vanilla U-Net (Ronneberger et al., MICCAI 2015) for 2-D segmentation.

Encoder 64-128-256-512-1024 channels, each stage two 3x3 conv + BatchNorm + ReLU,
2x2 max-pool down, 2x2 transposed conv up, skip connections by concatenation,
1x1 conv head. Padding keeps the output the same size as the input (input side
must be a multiple of 16). No attention, no pretrained encoder.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def double_conv(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 1, base: int = 64, depth: int = 4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]          # 64 128 256 512 1024
        self.down = nn.ModuleList([double_conv(in_channels, ch[0])] +
                                  [double_conv(ch[i], ch[i + 1]) for i in range(depth)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2)
                                 for i in reversed(range(depth))])
        self.dec = nn.ModuleList([double_conv(ch[i] * 2, ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else self.pool(x))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([skips.pop(), up(x)], dim=1))
        return self.head(x)


if __name__ == "__main__":
    m = UNet()
    print(sum(p.numel() for p in m.parameters()) / 1e6, "M params",
          m(torch.zeros(2, 1, 256, 256)).shape)
