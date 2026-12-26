"""Makes the training data: six satellite images of an area of 10 x 10 km in every city, with the mapped buildings.

    python make_data.py <data folder> [city ...]

Every city becomes one .npz file:
    images    (time, band, row, column)  square root of the reflectance, 0 to 255
    usable    (time, row, column)        False under clouds and their shadows
    sun       (time, 2)                  where a shadow falls: metres east and north for every metre of height
    share     (4 x row, 4 x column)      part of the 2.5 m cell covered by buildings, 0 to 252
    height    (4 x row, 4 x column)      square root of the height in metres, times 12; 0 where it is not known
    complete  (32, 32)                   False where the building map seems to miss many buildings
and the buildings themselves for the test: place, area and recorded height, and the heights of two world data sets.
"""
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'tool'))

from fpa import geo, overture, scan, sentinel, vision  # noqa: E402

import heights  # noqa: E402
import microsoft  # noqa: E402

SIDE = 1024             # image pixels of 10 m
FINE = vision.FINE
STOREY = 3.3            # metres, used where only the number of floors is recorded


def choose(scenes, many=6):
    """Clear images spread over the year, so that the sun stands at different heights."""
    seasons = {}
    for s in sorted(scenes, key=lambda s: s.cloud):
        seasons.setdefault(int(s.day[5:7]) // 2 % 6, []).append(s)
    out = []
    while len(out) < many and any(seasons.values()):
        for k in sorted(seasons):
            if seasons[k] and len(out) < many:
                out.append(seasons[k].pop(0))
    return out


def place(lon, lat):
    """The images to use and the first pixel of the square of the image tile that holds the point."""
    found = sentinel.search((lon, lat), days=370, cloud=12)
    if len(found) < 5:
        found = sentinel.search((lon, lat), days=560, cloud=35)
    tiles = {}
    for s in found:
        tiles.setdefault((s.tile, s.epsg, s.west, s.north), []).append(s)

    def at(key):
        x, y = geo.lonlat_to_utm(np.array([lon]), np.array([lat]), key[1])
        x, y = float(x[0]) - key[2], key[3] - float(y[0])
        return min(x, y, 109800 - x, 109800 - y), x, y
    enough = min(5, max(map(len, tiles.values())))
    key = max((k for k in tiles if len(tiles[k]) >= enough), key=lambda k: at(k)[0])
    _, x, y = at(key)
    return key, choose(tiles[key]), min(int(y / 10 / SIDE), 9) * SIDE, min(int(x / 10 / SIDE), 9) * SIDE


def draw(b, epsg, west, north):
    """Building share and height on the fine grid, with centre and area of every building."""
    x, y = geo.lonlat_to_utm(b.lon, b.lat, epsg)
    half = 5.0 / FINE                                   # drawn twice as fine as needed, then averaged
    xy = np.column_stack([(x - west) / half, (north - y) / half])
    recorded = np.where(np.isfinite(b.height) & (b.height > 1.5), b.height,
                        np.where(np.isfinite(b.floors) & (b.floors > 0), (b.floors + 0.3) * STOREY, np.nan))
    n = SIDE * FINE
    covered, tall = np.zeros((2 * n, 2 * n), np.uint8), np.zeros((n, n), np.uint16)
    first = np.searchsorted(b.ring_owner, np.arange(len(b) + 1))
    area, centre = np.zeros(len(b)), np.zeros((len(b), 2))
    for i in range(len(b)):
        rings = [xy[b.ring_start[r]:b.ring_start[r + 1]] for r in range(first[i], first[i + 1])]
        p = rings[0]
        centre[i] = p.mean(axis=0)
        area[i] = abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))) / 2 * half ** 2
        if p.max(axis=0).min() < 0 or p.min(axis=0).max() > 2 * n:
            continue
        cv2.fillPoly(covered, [np.round((r - .5) * 16).astype(np.int32) for r in rings], 1, shift=4)
        if np.isfinite(recorded[i]):
            cv2.fillPoly(tall, [np.round((r / 2 - .5) * 16).astype(np.int32) for r in rings],
                         int(min(recorded[i], 600) * 10), shift=4)
    share = (covered.reshape(n, 2, n, 2).sum(axis=(1, 3)) * 63).astype(np.uint8)
    height = np.clip(np.round(np.sqrt(tall / 10.0) * 12), 0, 255).astype(np.uint8)
    return share, height, centre / 2, area, recorded


def complete(share, box, epsg, west, north):
    """Squares of 320 m where the map has at least half of the buildings that Microsoft sees from space."""
    step = np.arange(32) * 320 + 160.0
    x, y = np.meshgrid(west + step, north - step)
    world, seen = microsoft.fetch(box), np.zeros((32, 32))
    for i in np.linspace(-120, 120, 5):
        for j in np.linspace(-120, 120, 5):
            lon, lat = geo.utm_to_lonlat(x.ravel() + i, y.ravel() + j, epsg)
            seen += np.nan_to_num(world.sample(lon, lat)[0]).reshape(32, 32) / 25
    mapped = share.reshape(32, 128, 32, 128).mean(axis=(1, 3)) / 252.0
    return ~((seen > 0.08) & (mapped < 0.55 * seen))


def leave_out_demolished(share, height, cube, usable):
    """Take buildings out where every image shows flat bare ground: they are gone, but the map still has them."""
    most, seen = np.zeros((SIDE, SIDE), np.float32), np.zeros((SIDE, SIDE), bool)
    for bands, ok in zip(cube, usable):
        most = np.where(ok, np.maximum(most, scan.contrast(bands)), most)
        seen |= ok
    flat = (ndimage.maximum_filter(most, 9) < scan.FLAT) & seen
    built = share.reshape(SIDE, FINE, SIDE, FINE).mean(axis=(1, 3)) / 252.0
    gone = flat & (ndimage.uniform_filter(built, 11) < 0.9) & (built > 0)
    fine = gone.repeat(FINE, axis=0).repeat(FINE, axis=1)
    share[fine], height[fine] = 0, 0
    return float(built[gone].sum() / max(built.sum(), 1e-6))


def make(folder, city, lon, lat):
    target = os.path.join(folder, city + '.npz')
    if os.path.exists(target):
        return city + ' is there already'
    start = time.time()
    (_, epsg, west, north), scenes, r0, c0 = place(lon, lat)
    west, north = west + 10 * c0, north - 10 * r0
    jobs = [(s, name, step) for s in scenes for name, step in sentinel.BANDS + (('scl', 2),)]
    with ThreadPoolExecutor(12) as pool:
        got = list(pool.map(lambda j: sentinel.read_band(j[0], j[1], j[2], r0, r0 + SIDE, c0, c0 + SIDE), jobs))
    k = len(sentinel.BANDS) + 1
    cube, usable = [], []
    for i, s in enumerate(scenes):
        bands, sky = np.stack(got[i * k:i * k + k - 1]), got[i * k + k - 1]
        ok = ~np.isin(sky, sentinel.CLOUDY) & (bands[2] > 0)
        cube.append(sentinel.without_offset(s, bands, ok))
        usable.append(ok)
    corner = np.array([0.0, SIDE * 10])
    lon, lat = geo.utm_to_lonlat(np.tile(west + corner, 2), np.repeat(north - corner, 2), epsg)
    box = lon.min(), lat.min(), lon.max(), lat.max()
    b = overture.fetch(np.array([box]))
    share, height, centre, area, recorded = draw(b, epsg, west, north)
    known = complete(share, box, epsg, west, north)
    gone = leave_out_demolished(share, height, cube, usable)
    lon, lat = geo.utm_to_lonlat(centre[:, 0] * 10 / FINE + west, north - centre[:, 1] * 10 / FINE, epsg)
    np.savez(target + '.part.npz',
             images=np.stack([np.round(np.sqrt(np.clip(c / 10000.0, 0, 1)) * 255).astype(np.uint8) for c in cube]),
             usable=np.stack(usable), sun=np.array([vision.shadow(s) for s in scenes], np.float32), share=share,
             height=height, complete=known, days=[s.day for s in scenes], centre=centre, area=area, recorded=recorded,
             wsf3d=heights.fetch(box).sample(lon, lat), microsoft=microsoft.fetch(box).sample(lon, lat)[1])
    os.replace(target + '.part.npz', target)
    return '%s: %d images, %d buildings, map complete on %.0f%%, demolished %.2f%%, %.0f s' % (
        city, len(scenes), len(b), 100 * known.mean(), 100 * gone, time.time() - start)


def main(folder, *names):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(HERE, 'cities.csv'), encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if not names or r['city'] in names]

    def one(row):
        for _ in range(3):
            try:
                return make(folder, row['city'], float(row['longitude']), float(row['latitude']))
            except Exception as e:                      # a server that did not answer: try again
                error = e
                time.sleep(3)
        return '%s failed: %r' % (row['city'], error)
    with ThreadPoolExecutor(5) as pool:
        for text in pool.map(one, rows):
            print(text, flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
