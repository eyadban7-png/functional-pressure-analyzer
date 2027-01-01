"""Makes the training data: up to eight satellite images of an area of 10 x 10 km in every city, with the mapped buildings.

    python make_data.py <data folder> [city ...]

Every city becomes one .npz file:
    images    (time, band, row, column)  square root of the reflectance, 0 to 255
    usable    (time, row, column)        False under clouds and their shadows
    sun       (time, 2)                  where a shadow falls: metres east and north for every metre of height
    share     (4 x row, 4 x column)      part of the 2.5 m cell covered by buildings, 0 to 252
    height    (4 x row, 4 x column)      square root of the height in metres, times 12; 0 where it is not known
    complete  (32, 32)                   False where the building map seems to miss many buildings
and the buildings themselves for the test: place, area and recorded height, and the heights of two world data sets.

Two more files improve what the maps say. second/<city>.npz adds the outlines of a second map where the first one shows nothing:
    share     (4 x row, 4 x column)      building share of both maps
    complete  (32, 32)                   False where both together seem to miss many buildings
and change/<city>.npz compares two of the newest images with others from six years before. The maps are often older than
the images, and in some cities whole districts were taken down or built since then:
    gone      (row, column)              the place lost its edges and shadows: what the map shows there does not stand any more
    doubtful  (row, column)              the place changed in another way, so the map may be wrong and is not used there
"""
import csv
import datetime
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'tool'))

from fpa import geo, more, overture, scan, sentinel, vision  # noqa: E402
from fpa.model import Grid  # noqa: E402

import heights  # noqa: E402
import microsoft  # noqa: E402

SIDE = 1024             # image pixels of 10 m
FINE = vision.FINE
STOREY = 3.3            # metres, used where only the number of floors is recorded
PAST = 6                # years between the images that are compared


def choose(scenes, many=8):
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


def degrees(epsg, west, north):
    """The square of a city as west, south, east, north in degrees."""
    corner = np.array([0.0, SIDE * 10])
    lon, lat = geo.utm_to_lonlat(np.tile(west + corner, 2), np.repeat(north - corner, 2), epsg)
    return lon.min(), lat.min(), lon.max(), lat.max()


def draw(shapes, recorded, epsg, west, north):
    """Building share and height on the fine grid, with centre and area of every building. `recorded`: heights in metres."""
    x, y = geo.lonlat_to_utm(shapes.xy[:, 0], shapes.xy[:, 1], epsg)
    half = 5.0 / FINE                                   # drawn twice as fine as needed, then averaged
    xy = np.column_stack([(x - west) / half, (north - y) / half])
    n = SIDE * FINE
    covered, tall = np.zeros((2 * n, 2 * n), np.uint8), np.zeros((n, n), np.uint16)
    first = np.searchsorted(shapes.owner, np.arange(shapes.n + 1))
    area, centre = np.zeros(shapes.n), np.full((shapes.n, 2), np.nan)
    for i in range(shapes.n):
        rings = [xy[shapes.ring_start[r]:shapes.ring_start[r + 1]] for r in range(first[i], first[i + 1])]
        if not rings:
            continue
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
    return share, height, centre / 2, area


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
    box = degrees(epsg, west, north)
    b = overture.fetch(np.array([box]))
    recorded = np.where(b.height > 1.5, b.height, np.where(b.floors > 0, (b.floors + 0.3) * STOREY, np.nan))
    share, height, centre, area = draw(b.shapes, recorded, epsg, west, north)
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


def add_second(folder, city, lon, lat):
    """The outlines of the second map where the first one shows nothing."""
    target = os.path.join(folder, 'second', city + '.npz')
    if os.path.exists(target):
        return city + ' has the second map already'
    with np.load(os.path.join(folder, city + '.npz')) as f:
        share, known = f['share'], f['complete']
    (_, epsg, west, north), _, r0, c0 = place(lon, lat)
    west, north = west + 10 * c0, north - 10 * r0
    box = degrees(epsg, west, north)
    shapes = more.fetch(np.array([box])).shapes
    n, new = SIDE * FINE, 0.0
    if shapes.n:
        x, y = geo.lonlat_to_utm(shapes.xy[:, 0], shapes.xy[:, 1], epsg)
        who, at = Grid(west, north, 10.0 / FINE, n, n).cells(np.column_stack([x, y]), shapes.ring_start, shapes.owner)
        cells = np.bincount(who, minlength=shapes.n)
        there = np.bincount(who, weights=share.ravel()[at] / 252.0, minlength=shapes.n) / np.maximum(cells, 1)
        extra = draw(shapes.only((cells > 0) & (there < more.UNDER)), np.full(shapes.n, np.nan), epsg, west, north)[0]
        new = float((extra > share).sum()) / max((share > 126).sum(), 1)
        share = np.maximum(share, extra)
    now_known = complete(share, box, epsg, west, north)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    np.savez_compressed(target + '.part.npz', share=share, complete=now_known)
    os.replace(target + '.part.npz', target)
    return '%s: the second map adds %.1f%%, complete on %.0f%% (before %.0f%%)' % (
        city, 100 * new, 100 * now_known.mean(), 100 * known.mean())


def earlier(pool, key, day, r0, c0):
    """The clearest image of the square from the same season some years before."""
    day = datetime.datetime.strptime(day, '%Y-%m-%d') - datetime.timedelta(days=365 * PAST)
    corner = np.array([500.0, SIDE * 10 - 500])
    lon, lat = geo.utm_to_lonlat(key[2] + c0 * 10 + corner, key[3] - r0 * 10 - corner, key[1])
    found = sentinel.search((lon.min(), lat.min(), lon.max(), lat.max()), days=150, cloud=30,
                            until=day + datetime.timedelta(days=75))
    away = lambda s: abs((datetime.datetime.strptime(s.day, '%Y-%m-%d') - day).days)
    found = sorted((s for s in found if s.tile == key[0]), key=away)[:18]
    best = 0.0, None
    for i in range(0, len(found), 6):
        for s, sky in zip(found[i:i + 6], sentinel.skies(pool, found[i:i + 6], r0, r0 + SIDE, c0, c0 + SIDE)):
            best = max(best, (float(sky.mean()), s), key=lambda b: b[0])
        if best[0] > 0.97:
            break
    return best


def pairs(folder, city, lon, lat, skip=()):
    """Two of the newest images, some weeks apart, each with one of the same season six years before: what both have in common.

    One day can be hazy or white with snow, so one image is not enough. `skip`: days that were compared before.
    """
    key, _, r0, c0 = place(lon, lat)
    with np.load(os.path.join(folder, city + '.npz')) as f, ThreadPoolExecutor(8) as pool:
        days, images, usable = f['days'].tolist(), f['images'], f['usable']
        found, used = [], list(skip)
        far = lambda a, b: abs((datetime.date.fromisoformat(a) - datetime.date.fromisoformat(b)).days)
        for least in (0.97, 0.8, 0.5):                      # newest first, and as clear as possible
            for k in np.argsort(days)[::-1][:6]:
                if len(used) < 2 and all(far(days[k], d) >= 20 for d in used):
                    clear, scene = earlier(pool, key, days[k], r0, c0)
                    if clear > least:
                        got = list(pool.map(lambda j: sentinel.read_band(scene, j[0], j[1], r0, r0 + SIDE, c0, c0 + SIDE),
                                            sentinel.BANDS[:4] + (('scl', 2),)))
                        ok = ~np.isin(got[4], sentinel.CLOUDY) & (got[2] > 0)
                        then = sentinel.without_offset(scene, np.stack(got[:4]), ok)
                        now = (images[k][:4].astype(np.float32) / 255) ** 2 * 10000
                        found.append((days[k], scene.day, ok & usable[k]) + scan.change(now, then) + (scan.contrast(now),))
                        used.append(days[k])
    return found


def changed(share, found):
    """What was taken down (True where the map is wrong now) and where the map may be wrong for another reason."""
    built = ndimage.maximum_filter(share.reshape(SIDE, FINE, SIDE, FINE).mean(axis=(1, 3)), 3) > 12
    town = ndimage.uniform_filter(built.astype(np.float32), 61) > 0.03
    lost = [np.where(ok, scan.lost(alike, kept), np.nan) for _, _, ok, alike, kept, _ in found]
    part = [float((v[built & np.isfinite(v)] > 0).mean()) for v in lost]
    good = [k for k, v in enumerate(part) if v <= max(3 * min(part), 0.15)]     # a whole town that seems gone was a hazy day
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        stack = lambda n: np.stack([np.where(found[k][2], found[k][n], np.nan) for k in good])
        least, most = np.nanmin([lost[k] for k in good], axis=0), np.nanmax([lost[k] for k in good], axis=0)
        alike, kept, edges = np.nanmax(stack(3), axis=0), stack(4), np.nanmin(stack(5), axis=0)
        gone = (least > 0.8) & (np.nanmax(kept, axis=0) < 0.6) & town
        # Built land has edges, fields have hardly any.
        new = town & (alike < 0.5) & (np.nanmin(kept, axis=0) > 1.15) & (edges > 0.12)
        doubtful = ~gone & np.where(built, ((least > 0) | (most > 1.2)) & (np.nanmin(kept, axis=0) < 1), new)
    return gone, doubtful, built, [found[k][:2] for k in good]


def compare(folder, city, lon, lat):
    target = os.path.join(folder, 'change', city + '.npz')
    if os.path.exists(target):
        return city + ' is compared already'
    with np.load(os.path.join(folder, 'second', city + '.npz')) as f:
        share = f['share']
    gone, doubtful, built, days = changed(share, pairs(folder, city, lon, lat))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    np.savez_compressed(target + '.part.npz', gone=gone, doubtful=doubtful, days=np.array(days))
    os.replace(target + '.part.npz', target)
    part = lambda v, of: 100 * (v & of).sum() / max(of.sum(), 1)
    return '%s: %s, gone %.1f%% of the mapped buildings, doubtful %.1f%% of them and %.1f%% of the rest' % (
        city, ' and '.join('%s with %s' % d for d in days), part(gone, built), part(doubtful, built), part(doubtful, ~built))


def main(folder, *names):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(HERE, 'cities.csv'), encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if not names or r['city'] in names]

    def one(job):
        work, row = job
        for _ in range(3):
            try:
                return work(folder, row['city'], float(row['longitude']), float(row['latitude']))
            except Exception as e:                      # a server that did not answer: try again
                error = e
                time.sleep(3)
        return '%s failed: %r' % (row['city'], error)
    with ThreadPoolExecutor(10) as pool:
        for text in pool.map(one, [(work, row) for work in (make, add_second, compare) for row in rows]):
            print(text, flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
