"""The building model: several satellite images of one place in, building share and height on a grid four times finer out."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def mix(a, b):
    """1x1 layer."""
    return nn.Sequential(nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class Block(nn.Module):
    """5x5 filter per channel, then two 1x1 layers. Cheap enough to run without a graphics card."""

    def __init__(self, n):
        super().__init__()
        self.dw = nn.Conv2d(n, n, 5, padding=2, groups=n, bias=False)
        self.n1 = nn.BatchNorm2d(n)
        self.p1 = nn.Conv2d(n, 2 * n, 1)
        self.p2 = nn.Conv2d(2 * n, n, 1, bias=False)
        self.n2 = nn.BatchNorm2d(n)
        nn.init.constant_(self.n2.weight, 0.2)

    def forward(self, x):
        return x + self.n2(self.p2(F.relu(self.p1(self.n1(self.dw(x))), inplace=True)))


def blocks(n, many):
    return nn.Sequential(*[Block(n) for _ in range(many)])


class Net(nn.Module):
    """Every image is read alone first. The mean and the largest value over time then go through a U-shaped network, so the
    number and the order of the images do not matter."""

    def __init__(self, width=(80, 160, 288, 416), first=32):
        super().__init__()
        a, b, c, d = width
        self.f0 = nn.Sequential(nn.Conv2d(8, first, 3, padding=1, bias=False), nn.BatchNorm2d(first), nn.ReLU(inplace=True))
        self.f1 = Block(first)
        self.i0, self.s0 = mix(2 * first, a), blocks(a, 2)
        self.i1, self.s1 = mix(a, b), blocks(b, 3)
        self.i2, self.s2 = mix(b, c), blocks(c, 4)
        self.i3, self.s3 = mix(c, d), blocks(d, 4)
        self.j2, self.u2 = mix(d + c, c), blocks(c, 2)
        self.j1, self.u1 = mix(c + b, b), blocks(b, 2)
        self.j0, self.u0 = mix(b + a, a), blocks(a, 3)
        self.h1, self.v = mix(a, 128), blocks(32, 2)
        self.h2 = nn.Conv2d(32, 8, 3, padding=1)
        nn.init.zeros_(self.h2.bias)
        self.h2.bias.data[:4], self.h2.bias.data[4:] = -1.4, 1.9          # start from few and low buildings

    def forward(self, x, usable):
        """`x`: (place, time, 8, row, column); `usable`: (place, time, 1, row, column), 0 or 1.

        Returns the building share (before the sigmoid) and log(1 + height in metres).
        """
        n, t, c, h, w = x.shape
        f = self.f1(self.f0(x.reshape(n * t, c, h, w))).reshape(n, t, -1, h, w)
        mean = (f * usable).sum(1) / usable.sum(1).clamp(min=1)
        top = torch.where(usable > 0, f, torch.full_like(f, -1e4)).amax(1)
        top = torch.where(usable.amax(1) > 0, top, torch.zeros_like(top))
        a = self.s0(self.i0(torch.cat([mean, top], 1)))
        b = self.s1(self.i1(F.max_pool2d(a, 2)))
        c = self.s2(self.i2(F.max_pool2d(b, 2)))
        d = self.s3(self.i3(F.max_pool2d(c, 2)))
        y = self.u2(self.j2(torch.cat([larger(d), c], 1)))
        y = self.u1(self.j1(torch.cat([larger(y), b], 1)))
        y = self.u0(self.j0(torch.cat([larger(y), a], 1)))
        y = F.pixel_shuffle(self.h2(self.v(F.pixel_shuffle(self.h1(y), 2))), 2)
        return y[:, 0], y[:, 1]


def larger(x):
    return F.interpolate(x, scale_factor=2, mode='nearest')
