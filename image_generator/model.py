"""
The model: a noisy picture goes in, and the direction from the clean picture to the noise comes out.

The shape is called a U-Net. The picture gets smaller on the way down (what is it?)
and bigger on the way up (where exactly?). Each step up also receives the picture from
the same step down, so small details are not lost.

    32x32 ---------------------------> 32x32
        16x16 -----------------> 16x16
             8x8 -> middle -> 8x8

It is also told two things: how much noise there is, and what the picture should be (car, cat, ...).
"""

import math

import torch
from torch import nn

from data import CLASSES

NO_CLASS = len(CLASSES)   # an extra "class" that means: not told what it is


class Block(nn.Module):
    def __init__(self, inp, out, info):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(8, inp), nn.SiLU(), nn.Conv2d(inp, out, 3, padding=1))
        self.info = nn.Linear(info, out)
        self.second = nn.Sequential(nn.GroupNorm(8, out), nn.SiLU(), nn.Dropout(0.1), nn.Conv2d(out, out, 3, padding=1))
        self.skip = nn.Conv2d(inp, out, 1) if inp != out else nn.Identity()

    def forward(self, x, info):
        h = self.first(x) + self.info(info)[:, :, None, None]
        return self.skip(x) + self.second(h)


class Attention(nn.Module):
    """Every spot looks at every other spot, so the two ears of a cat can agree with each other."""

    def __init__(self, size):
        super().__init__()
        self.norm = nn.GroupNorm(8, size)
        self.look = nn.MultiheadAttention(size, 4, batch_first=True)

    def forward(self, x):
        spots = self.norm(x).flatten(2).transpose(1, 2)   # 8x8 picture -> 64 spots in a row
        return x + self.look(spots, spots, spots, need_weights=False)[0].transpose(1, 2).reshape(x.shape)


class UNet(nn.Module):
    def __init__(self, a=64, b=128, c=256, info=256):
        super().__init__()
        self.a = a
        self.noise_level = nn.Sequential(nn.Linear(a, info), nn.SiLU(), nn.Linear(info, info))
        self.class_vectors = nn.Embedding(len(CLASSES) + 1, info)

        self.start = nn.Conv2d(3, a, 3, padding=1)
        self.down1 = nn.ModuleList([Block(a, a, info), Block(a, a, info)])
        self.shrink1 = nn.Conv2d(a, b, 3, stride=2, padding=1)      # 32 -> 16
        self.down2 = nn.ModuleList([Block(b, b, info), Block(b, b, info)])
        self.shrink2 = nn.Conv2d(b, c, 3, stride=2, padding=1)      # 16 -> 8
        self.middle1, self.attention1 = Block(c, c, info), Attention(c)
        self.middle2, self.attention2 = Block(c, c, info), Attention(c)
        self.grow2 = nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(c, b, 3, padding=1))   # 8 -> 16
        self.up2 = nn.ModuleList([Block(b + b, b, info), Block(b, b, info)])
        self.grow1 = nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(b, a, 3, padding=1))   # 16 -> 32
        self.up1 = nn.ModuleList([Block(a + a, a, info), Block(a, a, info)])
        self.end = nn.Sequential(nn.GroupNorm(8, a), nn.SiLU(), nn.Conv2d(a, 3, 3, padding=1))

    def forward(self, x, noise_amount, label):
        # Turn the noise amount into waves of different speeds: easier to read than one number.
        speeds = torch.exp(-math.log(10000) * torch.arange(self.a // 2, device=x.device) / (self.a // 2))
        waves = 1000 * noise_amount[:, None] * speeds[None]
        info = self.noise_level(torch.cat([waves.sin(), waves.cos()], 1)) + self.class_vectors(label)

        x = self.start(x)
        for block in self.down1:
            x = block(x, info)
        keep1 = x
        x = self.shrink1(x)
        for block in self.down2:
            x = block(x, info)
        keep2 = x
        x = self.shrink2(x)
        x = self.attention1(self.middle1(x, info))
        x = self.attention2(self.middle2(x, info))
        x = torch.cat([self.grow2(x), keep2], 1)
        for block in self.up2:
            x = block(x, info)
        x = torch.cat([self.grow1(x), keep1], 1)
        for block in self.up1:
            x = block(x, info)
        return self.end(x)
