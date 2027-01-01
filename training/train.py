"""Trains the building model.

    python train.py <data folder> <hours> <out.pt> [start.pt]

The version in the tool was trained for 5.5 hours on one graphics card with 8 GB of memory.
"""
import csv
import json
import math
import os
import queue
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from network import Net

HERE = os.path.dirname(os.path.abspath(__file__))
SIDE, FINE = 1024, 4
PATCH, BATCH, WORKERS = 128, 10, 8
MANY = 8                        # most images of one place
SHIFT, SQUARE = 3, 256          # cells: the building map may lie so far beside the images, one move for every square
STAY = 4e-4                     # what a move costs, so that the buildings do not wander
RATE = 2e-3
TALL = int(40 ** 0.5 * 12)      # recorded height of 40 m as it is stored; some places are chosen for their towers
IN_MEMORY = 70                  # cities held at once; one is exchanged every few seconds
KEYS = ('images', 'usable', 'height', 'sun')


# ---------------------------------------------------------------- data

def load(path, test=False):
    """One city. `known` tells for every image pixel what the map is good for: 0 it may miss buildings, 1 it is complete, 2 the
    place changed since the map was made, so nothing is learned there."""
    with np.load(path) as f:
        city = {k: f[k] for k in KEYS + (('centre', 'area', 'recorded', 'wsf3d', 'microsoft') if test else ())}
    beside = lambda kind: os.path.join(os.path.dirname(path), kind, os.path.basename(path))
    with np.load(beside('second')) as f:
        city['share'] = f['share']
        city['known'] = f['complete'].repeat(32, axis=0).repeat(32, axis=1).astype(np.uint8)
    with np.load(beside('change')) as f:
        gone = f['gone'].repeat(FINE, axis=0).repeat(FINE, axis=1)
        city['known'][f['doubtful']] = 2
    city['share'][gone], city['height'][gone] = 0, 0
    city['towers'] = np.argwhere(city['height'].reshape(64, 64, 64, 64).max(axis=(1, 3)) >= TALL) * 16 + 8
    return city


class Cities(object):
    def __init__(self, folder):
        with open(os.path.join(HERE, 'cities.csv'), encoding='utf-8') as f:
            use = {r['city']: r['used_for'] for r in csv.DictReader(f)}
        files = {n[:-4]: os.path.join(folder, n) for n in sorted(os.listdir(folder)) if n.endswith('.npz') and '.part' not in n}
        self.test = {n: load(p, True) for n, p in files.items() if use.get(n) == 'test'}
        self.paths = [p for n, p in files.items() if use.get(n) == 'training']
        self.rng = np.random.default_rng(3)
        self.held = {p: load(p) for p in self.paths[:IN_MEMORY]}
        if len(self.paths) > IN_MEMORY:
            threading.Thread(target=self._exchange, daemon=True).start()

    def _exchange(self):
        while True:
            time.sleep(8)
            new = self.rng.choice([p for p in self.paths if p not in self.held])
            fresh, held = load(new), dict(self.held)
            held.pop(self.rng.choice(list(held)))
            held[new] = fresh
            self.held = held

    def batches(self):
        """Random places, turned and mirrored, made by helper threads."""
        ready = queue.Queue(24)

        def work(seed):
            rng = np.random.default_rng(seed)
            while True:
                held = list(self.held.values())
                patches = [patch(held[rng.integers(len(held))], rng) for _ in range(BATCH)]
                ready.put([np.stack(p) for p in zip(*patches)])
        for i in range(WORKERS):
            threading.Thread(target=work, args=(int(time.time()) + i,), daemon=True).start()
        while True:
            yield ready.get()


def patch(city, rng):
    """One place with two to eight of its images, in random order."""
    towers = city['towers'] if rng.random() < 0.15 else []
    for _ in range(12):                                 # mostly places with buildings
        r, c = rng.integers(0, SIDE - PATCH + 1, 2)
        if len(towers):
            r, c = np.clip(towers[rng.integers(len(towers))] - rng.integers(16, PATCH - 16, 2), 0, SIDE - PATCH)
        fine = slice(r * FINE, (r + PATCH) * FINE), slice(c * FINE, (c + PATCH) * FINE)
        if city['share'][fine][::8, ::8].mean() > 8 or rng.random() < 0.06:
            break
    at = slice(r, r + PATCH), slice(c, c + PATCH)
    many = len(city['images'])
    use = rng.permutation(many)[:rng.integers(2, many + 1)]
    x = city['images'][(slice(None), slice(None)) + at][use]
    usable = city['usable'][(slice(None),) + at][use]
    share, height = city['share'][fine], city['height'][fine]
    known = city['known'][at]
    sun = city['sun'][use].copy()
    if rng.random() < 0.5:                              # mirror: east becomes west
        x, usable, share, height, known = (a[..., ::-1] for a in (x, usable, share, height, known))
        sun[:, 0] *= -1
    turns = rng.integers(0, 4)                          # quarter turns to the left: east becomes north
    x, usable, share, height, known = (np.rot90(a, turns, (-2, -1)) for a in (x, usable, share, height, known))
    for _ in range(turns):
        sun = np.stack([-sun[:, 1], sun[:, 0]], axis=1)

    def fill(a):                                        # empty images up to eight, marked as not usable
        return np.concatenate([a, np.zeros((MANY - len(a),) + a.shape[1:], a.dtype)])
    return (fill(x), fill(usable), fill(sun)) + tuple(np.ascontiguousarray(a) for a in (share, height, known))


def prepare(x, usable, sun, device):
    """The same scale as fpa.vision.prepare."""
    x = (torch.from_numpy(x).to(device).float() / 255 - 0.42) * 4
    usable = torch.from_numpy(usable).to(device).float().unsqueeze(2)
    sun = (torch.from_numpy(sun).to(device) / 1.5)[..., None, None].expand(-1, -1, -1, *x.shape[-2:])
    return torch.cat([x * usable, sun], 2), usable


# ---------------------------------------------------------------- learning

@torch.no_grad()
def aligned(share, *truth):
    """The mapped values moved to where the images show the buildings. The map and the images can lie some metres apart, so every
    square is moved by up to three cells each way to where it agrees best with the model."""
    (n, h, w), most = share.shape, 2 * SHIFT + 1
    wide = [F.pad(v[:, None].float(), (SHIFT,) * 4, 'replicate')[:, 0] for v in truth]
    squares = lambda v, size: torch.fft.rfft2(v.unfold(1, size, SQUARE).unfold(2, size, SQUARE), s=(SQUARE + 14,) * 2)
    fit = torch.fft.irfft2(squares(share.clamp(-4, 4), SQUARE).conj() * squares(wide[0] / 252, SQUARE + 2 * SHIFT),
                           s=(SQUARE + 14,) * 2)[..., :most, :most] / SQUARE ** 2
    move = torch.arange(most, device=share.device)
    far = (move - SHIFT) ** 2
    best = (fit - STAY * (far[:, None] + far)).flatten(-2).argmax(-1)                       # (n, rows, columns)
    best = torch.stack([best // most, best % most], -1)
    best = best.repeat_interleave(SQUARE, 1).repeat_interleave(SQUARE, 2)
    at = torch.arange(n, device=share.device)[:, None, None]
    row = torch.arange(h, device=share.device)[None, :, None] + best[..., 0]
    column = torch.arange(w, device=share.device)[None, None] + best[..., 1]
    return [v[at, row, column] for v in wide]


def losses(share, height, true_share, true_height, known, doubt):
    """Building share, overlap, and height where it is recorded. Empty land counts only where the map is complete, and
    counts less, by `doubt`, where the model is sure of a building: the map may miss it."""
    t = true_share.float() / 252
    known = F.interpolate(known[:, None].float(), scale_factor=FINE)[:, 0]
    w = ((known == 1) | (known == 0) & (t > 0)).float() * (1 - doubt * ((t == 0) & (share.detach() > 1.4)))
    cell = (F.binary_cross_entropy_with_logits(share, t, reduction='none') * w).sum() / w.sum().clamp(min=1)
    p, q = torch.sigmoid(share) * w, t * w
    overlap = 1 - (2 * (p * q).sum((1, 2)) + 30) / (p.sum((1, 2)) + q.sum((1, 2)) + 30)
    metres = (true_height.float() / 12) ** 2
    w = (1 + metres / 10).clamp(max=10) * ((true_height > 0) & (t > 0.5) & (known < 2))     # high buildings count more
    high = (F.smooth_l1_loss(height, torch.log1p(metres), reduction='none', beta=0.3) * w).sum() / w.sum().clamp(min=1)
    return cell, overlap.mean(), high


@torch.no_grad()
def predict(net, city, device, size=256, edge=32):
    """Share and height of a whole city, square by square."""
    net.eval()
    out, inner = np.zeros((2, SIDE * FINE, SIDE * FINE), np.float32), size - 2 * edge
    for r in range(0, SIDE, inner):
        for c in range(0, SIDE, inner):
            r0, c0 = (min(max(v - edge, 0), SIDE - size) for v in (r, c))
            at = slice(r0, r0 + size), slice(c0, c0 + size)
            x = prepare(city['images'][(slice(None), slice(None)) + at][None], city['usable'][(slice(None),) + at][None],
                        city['sun'][None], device)
            with torch.autocast(device, dtype=torch.float16):
                share, height = net(*x)
            y = torch.stack([torch.sigmoid(share.float()), torch.expm1(height.float())])[:, 0].cpu().numpy()
            h, w = min(inner, SIDE - r), min(inner, SIDE - c)
            out[:, r * FINE:(r + h) * FINE, c * FINE:(c + w) * FINE] = \
                y[:, (r - r0) * FINE:(r - r0 + h) * FINE, (c - c0) * FINE:(c - c0 + w) * FINE]
    net.train()
    return out


def score(net, cities, device):
    """How well the model does in cities it never learned from, beside two world data sets of heights."""
    out = {}
    for name, city in cities.items():
        share, height = predict(net, city, device)
        true, known = city['share'] / 252.0, (city['known'] == 1).repeat(FINE, axis=0).repeat(FINE, axis=1)
        a, b = (true > 0.5) & known, (share > 0.5) & known
        blocks = [(v * known).reshape(128, 32, 128, 32).mean(axis=(1, 3)).ravel() for v in (true, share)]
        moved = aligned(torch.logit(torch.from_numpy(share).to(device).clamp(1e-3, 1 - 1e-3))[None],
                        torch.from_numpy(city['share']).to(device)[None])[0][0].cpu().numpy()
        c = (moved > 126) & known
        r = dict(overlap=(a & b).sum() / max((a | b).sum(), 1), moved=(c & b).sum() / max((c | b).sum(), 1),
                 right=(c & b).sum() / max(b.sum(), 1), found=(c & b).sum() / max(c.sum(), 1),
                 area=blocks[1].sum() / max(blocks[0].sum(), 1e-6), blocks=np.corrcoef(*blocks)[0, 1])
        at = city['centre']
        ok = (at >= 2).all(axis=1) & (at < SIDE * FINE - 2).all(axis=1) & np.isfinite(city['recorded']) & (city['area'] > 80)
        if ok.sum() > 300:
            i, j = at[ok, 1].astype(int), at[ok, 0].astype(int)
            seen = ndimage.uniform_filter(height * share, 5)[i, j] / np.maximum(ndimage.uniform_filter(share, 5)[i, j], 0.05)
            real, area = city['recorded'][ok], city['area'][ok]
            high = real > 40
            if high.sum() > 20:
                r['towers'] = [np.median(seen[high] / real[high]), int(high.sum())]
            for key, v in (('height', seen), ('wsf3d', city['wsf3d'][ok]), ('microsoft', city['microsoft'][ok])):
                g = np.isfinite(v)
                r[key] = [np.median(abs(v[g] - real[g])), (v[g] * area[g]).sum() / (real[g] * area[g]).sum(),
                          np.corrcoef(v[g], real[g])[0, 1], np.average(abs(v[g] - real[g]) / real[g], weights=area[g])]
        out[name] = {k: np.round(np.asarray(v, float), 3).tolist() for k, v in r.items()}
    return out


def main(folder, hours, target, start=None):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.benchmark = False
    cities, net, mean = Cities(folder), Net().to(device), Net().to(device)          # `mean`: running mean of the weights
    if start:
        net.load_state_dict(torch.load(start, map_location=device)['ema'])
    mean.load_state_dict(net.state_dict())
    step = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=0.02, fused=device == 'cuda')
    means, weights = ([v for v in m.state_dict().values() if v.dtype.is_floating_point] for m in (mean, net))
    scaler = torch.amp.GradScaler(device)
    begin, n, seen, last = time.time(), 0, np.zeros(3), time.time()
    print('%d cities to learn from, %d for the test' % (len(cities.paths), len(cities.test)), flush=True)
    for x, usable, sun, share, height, known in cities.batches():
        done = (time.time() - begin) / (float(hours) * 3600)
        if done >= 1:
            break
        for g in step.param_groups:
            g['lr'] = RATE * min(1, n / 500) * (0.5 + 0.5 * math.cos(math.pi * done)) + 1e-6
        x, usable = prepare(x, usable, sun, device)
        x[:, :, :6] *= 1 + 0.04 * torch.randn(x.shape[:2] + (1, 1, 1), device=device)           # no two images are equally bright
        with torch.autocast(device, dtype=torch.float16):
            a, b = net(x, usable)
        a, b, share, height, known = (a.float(), b.float()) + tuple(torch.from_numpy(v).to(device) for v in (share, height, known))
        if start or done > 0.04:                        # the model must know buildings before it can place them
            share, height = aligned(a.detach(), share, height)
        parts = losses(a, b, share, height, known, 0.6 if start or done > 0.15 else 0.0)
        step.zero_grad(set_to_none=True)
        scaler.scale(parts[0] + 0.5 * parts[1] + 0.5 * parts[2]).backward()
        scaler.unscale_(step)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        scaler.step(step)
        scaler.update()
        n += 1
        seen += [p.item() for p in parts]
        with torch.no_grad():
            torch._foreach_lerp_(means, weights, 1 - min(0.999, (n + 1) / (n + 50)))
        if n % 500 == 0:
            print('step %d: cells %.3f, overlap %.3f, height %.3f' % ((n,) + tuple(seen / 500)), flush=True)
            seen[:] = 0
        if time.time() - last > 2400:
            last = time.time()
            torch.save({'ema': mean.state_dict(), 'it': n}, target)
            print(json.dumps(score(mean, cities.test, device)), flush=True)
    torch.save({'ema': mean.state_dict(), 'it': n}, target)
    print('Done after %d steps.' % n, json.dumps(score(mean, cities.test, device)), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
