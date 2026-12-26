"""Trains the building model.

    python train.py <data folder> <hours> <out.pt> [start.pt]

The version in the tool was trained for 3.6 hours on one graphics card with 8 GB of memory.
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
RATE = 2e-3
IN_MEMORY = 70                  # cities held at once; one is exchanged every few seconds
KEYS = ('images', 'usable', 'share', 'height', 'complete', 'sun')


# ---------------------------------------------------------------- data

def load(path, test=False):
    with np.load(path) as f:
        return {k: f[k] for k in KEYS + (('centre', 'area', 'recorded', 'wsf3d', 'microsoft') if test else ())}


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
    """One place with two to six of its images, in random order."""
    for _ in range(12):                                 # mostly places with buildings
        r, c = rng.integers(0, SIDE - PATCH + 1, 2)
        fine = slice(r * FINE, (r + PATCH) * FINE), slice(c * FINE, (c + PATCH) * FINE)
        if city['share'][fine][::8, ::8].mean() > 8 or rng.random() < 0.06:
            break
    at = slice(r, r + PATCH), slice(c, c + PATCH)
    many = len(city['images'])
    use = rng.permutation(many)[:rng.integers(2, many + 1)]
    x = city['images'][(slice(None), slice(None)) + at][use]
    usable = city['usable'][(slice(None),) + at][use]
    share, height = city['share'][fine], city['height'][fine]
    known = city['complete'].repeat(32, axis=0).repeat(32, axis=1)[at]
    sun = city['sun'][use].copy()
    if rng.random() < 0.5:                              # mirror: east becomes west
        x, usable, share, height, known = (a[..., ::-1] for a in (x, usable, share, height, known))
        sun[:, 0] *= -1
    turns = rng.integers(0, 4)                          # quarter turns to the left: east becomes north
    x, usable, share, height, known = (np.rot90(a, turns, (-2, -1)) for a in (x, usable, share, height, known))
    for _ in range(turns):
        sun = np.stack([-sun[:, 1], sun[:, 0]], axis=1)

    def fill(a):                                        # empty images up to six, marked as not usable
        return np.concatenate([a, np.zeros((6 - len(a),) + a.shape[1:], a.dtype)])
    return (fill(x), fill(usable), fill(sun)) + tuple(np.ascontiguousarray(a) for a in (share, height, known))


def prepare(x, usable, sun, device):
    """The same scale as fpa.vision.prepare."""
    x = (torch.from_numpy(x).to(device).float() / 255 - 0.42) * 4
    usable = torch.from_numpy(usable).to(device).float().unsqueeze(2)
    sun = (torch.from_numpy(sun).to(device) / 1.5)[..., None, None].expand(-1, -1, -1, *x.shape[-2:])
    return torch.cat([x * usable, sun], 2), usable


# ---------------------------------------------------------------- learning

def losses(share, height, true_share, true_height, known):
    """Building share, overlap, and height where it is recorded. Empty land counts only where the map is complete."""
    t = true_share.float() / 252
    known = F.interpolate(known[:, None].float(), scale_factor=FINE)[:, 0]
    w = known + (1 - known) * (t > 0)
    cell = (F.binary_cross_entropy_with_logits(share, t, reduction='none') * w).sum() / w.sum().clamp(min=1)
    p, q = torch.sigmoid(share) * w, t * w
    overlap = 1 - (2 * (p * q).sum((1, 2)) + 30) / (p.sum((1, 2)) + q.sum((1, 2)) + 30)
    metres = (true_height.float() / 12) ** 2
    w = (1 + metres / 12).clamp(max=6) * ((true_height > 0) & (t > 0.5))            # high buildings count more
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
        true, known = city['share'] / 252.0, city['complete'].repeat(128, axis=0).repeat(128, axis=1)
        a, b = (true > 0.5) & known, (share > 0.5) & known
        blocks = [(v * known).reshape(128, 32, 128, 32).mean(axis=(1, 3)).ravel() for v in (true, share)]
        r = dict(overlap=(a & b).sum() / max((a | b).sum(), 1), area=blocks[1].sum() / max(blocks[0].sum(), 1e-6),
                 blocks=np.corrcoef(*blocks)[0, 1])
        at = city['centre']
        ok = (at >= 2).all(axis=1) & (at < SIDE * FINE - 2).all(axis=1) & np.isfinite(city['recorded']) & (city['area'] > 80)
        if ok.sum() > 300:
            i, j = at[ok, 1].astype(int), at[ok, 0].astype(int)
            seen = ndimage.uniform_filter(height * share, 5)[i, j] / np.maximum(ndimage.uniform_filter(share, 5)[i, j], 0.05)
            real, area = city['recorded'][ok], city['area'][ok]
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
    step = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=0.02)
    scaler = torch.amp.GradScaler(device)
    begin, n, seen, last = time.time(), 0, np.zeros(3), time.time()
    print('%d cities to learn from, %d for the test' % (len(cities.paths), len(cities.test)), flush=True)
    for x, usable, sun, share, height, known in cities.batches():
        done = (time.time() - begin) / (float(hours) * 3600)
        if done >= 1:
            break
        for g in step.param_groups:
            g['lr'] = RATE * min(1, n / 500) * (0.5 + 0.5 * math.cos(math.pi * done)) + 1e-6
        with torch.autocast(device, dtype=torch.float16):
            a, b = net(*prepare(x, usable, sun, device))
        parts = losses(a.float(), b.float(), *(torch.from_numpy(v).to(device) for v in (share, height, known)))
        step.zero_grad(set_to_none=True)
        scaler.scale(parts[0] + 0.5 * parts[1] + 0.5 * parts[2]).backward()
        scaler.unscale_(step)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        scaler.step(step)
        scaler.update()
        n += 1
        seen += [p.item() for p in parts]
        with torch.no_grad():
            keep = min(0.999, (n + 1) / (n + 50))
            for p, q in zip(mean.state_dict().values(), net.state_dict().values()):
                p.lerp_(q, 1 - keep) if p.dtype.is_floating_point else p.copy_(q)
        if n % 500 == 0:
            print('step %d: cells %.3f, overlap %.3f, height %.3f' % ((n,) + tuple(seen / 500)), flush=True)
            seen[:] = 0
        if time.time() - last > 900:
            last = time.time()
            torch.save({'ema': mean.state_dict(), 'it': n}, target)
            print(json.dumps(score(mean, cities.test, device)), flush=True)
    torch.save({'ema': mean.state_dict(), 'it': n}, target)
    print('Done after %d steps.' % n, json.dumps(score(mean, cities.test, device)), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
