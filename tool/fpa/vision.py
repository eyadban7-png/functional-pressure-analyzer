"""Finds buildings and their heights in the newest satellite images with the tool's own small AI model.

The model was trained for this tool (see docs/METHOD.md). It runs with NumPy and SciPy, which ArcGIS Pro has, so nothing has to be installed and no
graphics card is needed.
"""
import ctypes
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage

FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'buildings.npz')
FINE = 4                    # output cells per image pixel, each way: 2.5 m
PIECE = 1 << 16             # values handled at once by one thread: small enough to stay in the processor's own memory


class one_thread(object):
    """The matrix library works with one thread while the tool runs its own threads."""

    def __enter__(self):
        self.lib = None
        for name in ('mkl_rt.dll', 'mkl_rt.1.dll', 'mkl_rt.2.dll'):
            try:
                self.lib = ctypes.CDLL(name)
                self.old = self.lib.MKL_Get_Max_Threads()
                self.lib.MKL_Set_Num_Threads(1)
                break
            except (OSError, AttributeError):
                self.lib = None

    def __exit__(self, *_):
        if self.lib:
            self.lib.MKL_Set_Num_Threads(self.old)


class Model(object):
    """The network, written with array operations only. Layer names follow the training program."""

    def __init__(self, path=FILE, threads=None):
        with np.load(path) as f:
            self.w = {k: f[k].astype(np.float32) for k in f.files}
        self.pool = ThreadPoolExecutor(threads or max((os.cpu_count() or 4) - 2, 2))

    def close(self):
        self.pool.shutdown(wait=False)

    def _each(self, work, n, step):
        list(self.pool.map(work, range(0, n, max(step, 1))))

    def mix(self, x, name, relu=False):
        """1x1 layer."""
        w, b = self.w[name + '.w'], self.w[name + '.b'][:, None]
        c, h, k = x.shape
        flat, out, step = x.reshape(c, -1), np.empty((len(w), h * k), np.float32), max(4 * PIECE // c, 512)

        def part(a):
            y = np.dot(w, flat[:, a:a + step])
            y += b
            if relu:
                np.maximum(y, 0, out=y)
            out[:, a:a + step] = y
        self._each(part, h * k, step)
        return out.reshape(len(w), h, k)

    def conv(self, x, name, relu=False):
        """3x3 layer."""
        w, b = self.w[name + '.w'], self.w[name + '.b'][:, None, None]
        c, h, k = x.shape
        p = np.zeros((c, h + 2, k + 2), np.float32)
        p[:, 1:-1, 1:-1] = x
        flat, out, rows = w.reshape(len(w), -1), np.empty((len(w), h, k), np.float32), max(PIECE // (2 * c * k), 1)

        def part(r):
            e = min(rows, h - r)
            piece = np.empty((c, 9, e, k), np.float32)
            for i in range(9):
                piece[:, i] = p[:, r + i // 3:r + i // 3 + e, i % 3:i % 3 + k]
            y = np.dot(flat, piece.reshape(9 * c, -1)).reshape(-1, e, k)
            y += b
            if relu:
                np.maximum(y, 0, out=y)
            out[:, r:r + e] = y
        self._each(part, h, rows)
        return out

    def block(self, x, name):
        """5x5 filter per channel, then two 1x1 layers, added to the input."""
        d, a, u, v = (self.w['%s.%s' % (name, k)] for k in 'dauv')
        e, z = self.w[name + '.e'][:, None], self.w[name + '.z'][:, None]
        c, h, k = x.shape
        y, some = np.empty_like(x), max(PIECE // (h * k), 1)

        def spread(i):
            for j in range(i, min(i + some, c)):
                ndimage.correlate(x[j], d[j], output=y[j], mode='constant')
            y[i:i + some] += a[i:i + some, None, None]
        self._each(spread, c, some)
        flat, old, out, step = y.reshape(c, -1), x.reshape(c, -1), np.empty((c, h * k), np.float32), max(4 * PIECE // c, 512)

        def part(i):
            q = np.dot(u, flat[:, i:i + step])
            q += e
            np.maximum(q, 0, out=q)
            q = np.dot(v, q)
            q += z
            np.add(old[:, i:i + step], q, out=out[:, i:i + step])
        self._each(part, h * k, step)
        return out.reshape(x.shape)

    def blocks(self, x, name):
        i = 0
        while '%s.%d.d' % (name, i) in self.w:
            x = self.block(x, '%s.%d' % (name, i))
            i += 1
        return x

    def run(self, images, usable, groups=None):
        """Building share and height, once for every group of images (all of them together when no groups are given).

        `images`: (time, channel, row, column); `usable`: (time, row, column); `groups`: lists of positions in time.
        """
        seen = [self.block(self.conv(x, 'f0', True), 'f1') for x in images]
        out = [self._together([seen[i] for i in g], usable[list(g)]) for g in groups or [range(len(images))]]
        return out if groups else out[0]

    def _together(self, seen, usable):
        """The answer from what was seen in several images of one place."""
        total = np.maximum(usable.sum(axis=0), 1).astype(np.float32)
        mean, top = np.zeros_like(seen[0]), np.full_like(seen[0], -1e4)

        def gather(i):
            for f, ok in zip(seen, usable):
                mean[i] += f[i] * ok
                np.maximum(top[i], np.where(ok, f[i], -1e4), out=top[i])
        self._each(gather, len(mean), 1)
        mean /= total
        top[:, ~usable.any(axis=0)] = 0
        a = self.blocks(self.mix(np.concatenate([mean, top]), 'i0', True), 's0')
        b = self.blocks(self.mix(self.half(a), 'i1', True), 's1')
        c = self.blocks(self.mix(self.half(b), 'i2', True), 's2')
        d = self.blocks(self.mix(self.half(c), 'i3', True), 's3')
        y = self.blocks(self.mix(self.join(d, c), 'j2', True), 'u2')
        y = self.blocks(self.mix(self.join(y, b), 'j1', True), 'u1')
        y = self.blocks(self.mix(self.join(y, a), 'j0', True), 'u0')
        y = self.blocks(self.finer(self.mix(y, 'h1', True)), 'v')
        o = self.finer(self.conv(y, 'h2'))
        return 1 / (1 + np.exp(-np.clip(o[0], -30, 30))), np.expm1(np.clip(o[1], 0, 7))

    def half(self, x):
        """The largest of every four values."""
        out = np.empty((len(x), x.shape[1] // 2, x.shape[2] // 2), np.float32)

        def one(i):
            t = np.maximum(x[i, ::2], x[i, 1::2])
            np.maximum(t[:, ::2], t[:, 1::2], out=out[i])
        self._each(one, len(x), 1)
        return out

    def join(self, small, large):
        """Channels of the smaller map, every value four times, then those of the larger map."""
        n = len(small)
        out = np.empty((n + len(large),) + large.shape[1:], np.float32)

        def one(i):
            if i >= n:
                out[i] = large[i - n]
            else:
                wide = small[i].repeat(2, axis=1)
                out[i, ::2] = wide
                out[i, 1::2] = wide
        self._each(one, len(out), 1)
        return out

    def finer(self, x):
        """Every four channels become one channel on a grid twice as fine."""
        out = np.empty((len(x) // 4, 2 * x.shape[1], 2 * x.shape[2]), np.float32)

        def one(i):
            out[i // 4, i % 4 // 2::2, i % 2::2] = x[i]
        self._each(one, len(x), 1)
        return out


def shadow(scene):
    """Where a shadow falls: metres east and north for every metre of height."""
    e, a = np.radians(max(float(scene.sun_height), 8.0)), np.radians(float(scene.sun_direction))
    return -np.sin(a) / np.tan(e), -np.cos(a) / np.tan(e)


def prepare(bands, usable, sun):
    """Reflectance and sun position on the scale the model learned."""
    x = (np.sqrt(np.clip(bands.astype(np.float32) / 10000, 0, 1)) - 0.42) * 4 * usable
    n = x.shape[-2:]
    return np.concatenate([x, np.full((1,) + n, sun[0] / 1.5, np.float32), np.full((1,) + n, sun[1] / 1.5, np.float32)])
