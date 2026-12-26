"""Looks at the study area in the newest satellite images: which buildings stand there now, and how high they are."""
import datetime
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import geo, model, sentinel, vision
from .net import SourceUnavailable

BLOCK = 1024                # image pixels read at once, as the files are stored
CORE, EDGE = 256, 32        # pixels the model answers for at once, and the extra pixels it sees around them
CELL = 10.0 / vision.FINE   # metres
NEWEST = 3                  # newest images used for every place: they show what stands there now
SEASON = 91                 # days: one image from each of the three seasons before is used as well
CLEAR = 0.92                # part of the job land an image must show to be taken before older ones
LOW_SUN = 10                # degrees: with a lower sun the shadows hide the buildings, so such an image is not used
DIM = 20                    # with a lower sun than this some buildings are still hidden, so those seen in other seasons stay
SEEN = 0.5                  # building share from which a cell counts as built
FLAT = 0.06                 # ground with less contrast than this within 40 m is bare: no building stands there
TONE = 0.09                 # ground beside it is bare too when its colours differ less than this
HARDLY = 0.06               # a mapped building with a smaller share than this in the newest images may be gone
BEFORE = 0.35               # it is gone when it had at least this share in older images; some kinds are never recognised
ALIKE = 0.5                 # the place did not change when the old and the new image go together more than this
CHANGED = 0.28              # nor when its own brightness changed less than this part of the brightness around it
NOTHING = 0.02              # with a smaller share than this over the whole year, no image of the year shows a building
SHADE = 600                 # near infrared (0-10000) below which a place lies in deep shadow, so nothing can be told of it
BIG = 300.0                 # m2, smallest building that is compared with older images
PAST = 6                    # years between the old and the newest image
WINDOW, WINDOWS = 64, 250   # pixels of the squares looked at in older images, and the most squares
SMALLEST = 200.0            # m2, smallest building drawn from an image
DRAWN = 0.75, 0.70          # mean share now and over the year that a group of cells needs to be drawn as a building
ALONE = 0.50, 0.50          # the same when there is no building map, so that all buildings come from the images
GREEN = 0.12                # a place with a higher vegetation index than this in any season is no new building
DARK = 1000                 # nor is one with less light than this (0-10000) in most images
GREW = 1.6, 6.0             # a recorded height is out of date when the image shows more than this times it plus these metres
TALL, AROUND = 600.0, 80.0  # m2, smallest building checked for that, and metres around it where nothing may be as tall


class Result(object):
    """What the images show. Arrays follow the order of the mapped buildings."""

    def __init__(self, n):
        self.share, self.sure, self.height, self.cells, self.land, self.flat = (np.zeros(n) for _ in range(6))
        self.gone, self.grown = np.zeros((2, n), dtype=bool)
        self.shapes, self.tall, self.days, self.places = [], [], set(), 0

    def finish(self):
        with np.errstate(divide='ignore', invalid='ignore'):
            self.height = np.where(self.sure > 0.02 * self.cells, self.height / self.sure, np.nan)
            self.share = np.where(self.cells > 0, self.share / self.cells, np.nan)
            self.land = np.where(self.cells > 0, self.land / self.cells, 0)
            self.flat = np.where(self.cells > 0, self.flat / self.cells, 0)
        return self

    @property
    def newest(self):
        return max(self.days) if self.days else None


def choose(pool, scenes, cores, look_at=6, most=60):
    """The newest images that are clear where the jobs are, and one clear image from each of the three seasons before.

    Heights are read from shadows. The sun stands higher or lower in other seasons, so older images make heights much
    more accurate, while the newest ones decide what stands there now. `scenes` come newest first, and `cores` holds the
    first pixel of every square to look at.
    """
    cores = np.array(cores)
    (r0, c0), (r1, c1) = cores.min(axis=0), cores.max(axis=0) + CORE
    at = np.arange(8, CORE // 2, 16)
    rows, cols = ((cores[:, None, k] - first) // 2 + at for k, first in ((0, r0), (1, c0)))
    seen = {}

    def clear(part):
        new = [s for s in part if s not in seen]
        for s, sky in zip(new, pool.map(lambda s: sentinel.clear(s, r0, r1, c0, c1), new)):
            seen[s] = float(sky[rows[:, :, None], cols[:, None, :]].mean())
        return [s for s in part if seen[s] >= CLEAR]

    now = []
    for i in range(0, min(len(scenes), most), look_at):
        now += clear(scenes[i:i + look_at])
        if len(now) >= NEWEST:
            break
    now = now[:NEWEST]
    if len(now) < NEWEST:                               # a cloudy place: the clearest of the others help
        rest = sorted((s for s in seen if s not in now and seen[s] > 0.2), key=lambda s: -seen[s])
        now = sorted(now + rest[:NEWEST - len(now)], key=lambda s: s.day, reverse=True)
    before = []
    for k in range(1, 4) if now else ():
        far = lambda s: abs(_number(now[0].day) - k * SEASON - _number(s.day))
        near = sorted((s for s in scenes if s not in now + before and far(s) <= SEASON / 2.0), key=far)
        for i in range(0, len(near), look_at):
            good = clear(near[i:i + look_at])
            if good:
                before.append(good[0])
                break
        else:
            best = max(near, key=seen.get) if near else None
            if best and seen[best] > 0.5:
                before.append(best)
    return now, before


def _bright(scenes):
    """The images with the sun high enough. In the winter of the far north and south that means images from autumn."""
    return [s for s in scenes if s.sun_height is None or s.sun_height >= LOW_SUN] or scenes


def _number(day):
    return datetime.datetime.strptime(day, '%Y-%m-%d').toordinal()


def look(land, xy, ring_start, owner, n, epsg, progress):
    """Read the newest images over the job land and compare them with the `n` mapped buildings.

    `land` holds the parcels with jobs, `xy`, `ring_start` and `owner` the outlines of the mapped buildings, all in the
    working coordinate system. New buildings come back in the same system.
    """
    out = Result(n)
    lon, lat = geo.utm_to_lonlat(land.xy[:, 0], land.xy[:, 1], epsg)
    scenes = _bright(sentinel.search((lon.min(), lat.min(), lon.max(), lat.max()), days=400, cloud=60))
    if not scenes:
        raise SourceUnavailable('no clear satellite image was found')
    tiles, days = {}, set()
    for s in scenes:
        if (s.tile, s.day) not in days:                 # the archive holds some images twice
            days.add((s.tile, s.day))
            tiles.setdefault((s.tile, s.epsg, s.west, s.north), []).append(s)
    plan, left = [], np.ones(len(lon), dtype=bool)
    places = {}
    for key in tiles:
        x, y = geo.lonlat_to_utm(lon, lat, key[1])
        c, r = (x - key[2]) / 10, (key[3] - y) / 10
        places[key] = r, c, (np.minimum(r, c) > EDGE) & (np.maximum(r, c) < sentinel.SIDE - EDGE)
    while left.any():                                   # every parcel corner goes to the tile that holds most of the rest
        key = max(places, key=lambda k: (places[k][2] & left).sum())
        r, c, inside = places[key]
        mine = inside & left
        if not mine.any():
            break
        left &= ~mine
        cores = np.unique(np.column_stack([r[mine] // CORE, c[mine] // CORE]).astype(np.int64), axis=0)
        blocks = {}
        for a, b in cores.tolist():
            blocks.setdefault((a * CORE // BLOCK, b * CORE // BLOCK), []).append((a * CORE, b * CORE))
        plan += [(key, block, sorted(cores)) for block, cores in sorted(blocks.items())]
    total, done = 1.15 * sum(len(p[2]) for p in plan), 0          # the older images take the rest
    net, chosen, lost = vision.Model(), {}, None
    with vision.one_thread(), ThreadPoolExecutor(12) as pool, closing(
            _ahead(lambda item: _images(pool, tiles, plan, chosen, item), plan)) as blocks:
        for (key, block, cores), images in blocks:
            try:
                now, before, view, corner = images.result()
            except SourceUnavailable as e:
                lost = e
                done += len(cores)
                continue
            out.days |= {s.day for s in now}
            answer = _answer(net, view, now + before, len(now), cores, corner, block,
                             lambda k: progress((done + k) / total))
            flat = _bare(view[:len(now)], corner, block)
            _compare(out, answer, flat, key, block, epsg, land, xy, ring_start, owner, view, corner)
            done += len(cores)
            out.places += len(cores)
        if not out.places:
            raise lost or SourceUnavailable('no satellite image covers the area')
        out.finish()
        if n:
            _look_back(out, net, pool, {k: now for k, (now, _) in chosen.items() if now}, xy, ring_start, owner, epsg,
                       lambda k: progress((done + 0.15 * done * k) / total))
    return out


def _ahead(work, items):
    """Every item with its work, which is done in the background: the next item is read while the model looks at this one."""
    coming = deque()
    with ThreadPoolExecutor(1) as reader:
        try:
            for item in items:
                coming.append((item, reader.submit(work, item)))
                if len(coming) > 1:
                    yield coming.popleft()
            while coming:
                yield coming.popleft()
        finally:
            for _, waiting in coming:
                waiting.cancel()


def _images(pool, tiles, plan, chosen, item):
    """The images of one block: the newest ones, those of the seasons before, and what they show."""
    key, _, cores = item
    if key not in chosen:
        chosen[key] = choose(pool, tiles[key], [c for k, _, part in plan if k == key for c in part])
    now, before = chosen[key]
    return (now, before) + _read(pool, now + before, cores)


def _read(pool, scenes, cores, size=CORE, some=None):
    """Reflectance bands and the usable pixels around the squares to look at, for every image, and their first pixel."""
    cores = np.array(cores)
    r0, c0 = cores.min(axis=0) - EDGE
    r1, c1 = cores.max(axis=0) + size + EDGE
    wanted = sentinel.BANDS[:some] if some else sentinel.BANDS
    jobs = [(s, name, step) for s in scenes for name, step in wanted + (('scl', 2),)]
    got = list(pool.map(lambda j: sentinel.read_band(j[0], j[1], j[2], r0, r1, c0, c1), jobs))
    k = len(wanted) + 1
    out = []
    for i, s in enumerate(scenes):
        bands, sky = np.stack(got[i * k:i * k + k - 1]), got[i * k + k - 1]
        usable = ~np.isin(sky, sentinel.CLOUDY) & (bands[2] > 0)
        out.append((sentinel.without_offset(s, bands, usable), usable))
    return out, (r0, c0)


def _answer(net, view, scenes, newest, cores, corner, block, progress, size=CORE):
    """What the model sees on the fine grid of the block: building share now, share over the year, height, and a mask of
    the cells it has answered for. The first `newest` images tell what stands there now."""
    n = BLOCK * vision.FINE
    share, year, tall = (np.zeros((n, n), np.float32) for _ in range(3))
    known = np.zeros((n, n), dtype=bool)
    sun = [vision.shadow(s) for s in scenes]
    groups = [range(newest)] + ([range(len(scenes))] if len(scenes) > newest else [])
    f, e, m = vision.FINE, EDGE * vision.FINE, size * vision.FINE
    inner = slice(e, e + m), slice(e, e + m)
    for k, (r, c) in enumerate(cores):
        progress(k)
        a, b = r - EDGE - corner[0], c - EDGE - corner[1]
        part = slice(a, a + size + 2 * EDGE), slice(b, b + size + 2 * EDGE)
        usable = np.stack([u[part] for _, u in view])
        images = np.stack([vision.prepare(x[(slice(None),) + part], u[part], h) for (x, u), h in zip(view, sun)])
        got = net.run(images, usable, groups)
        (p, h), (q, g) = got[0], got[-1]
        a, b = (r - block[0] * BLOCK) * f, (c - block[1] * BLOCK) * f
        to = slice(a, a + m), slice(b, b + m)
        share[to], year[to] = p[inner], q[inner]
        tall[to] = np.where(q < 0.5 * p, h, g)[inner]          # a new building is not in the older images yet
        known[to] = usable[:newest].any(axis=0)[EDGE:EDGE + size, EDGE:EDGE + size].repeat(f, axis=0).repeat(f, axis=1)
    return share, year, tall, known


def contrast(bands):
    """How much the brightness of the ground changes within 50 m. Built land has edges and shadows, bare land has none."""
    light = bands[1:4].astype(np.float32).mean(axis=0)
    middle = ndimage.uniform_filter(light, 5)
    spread = np.sqrt(np.maximum(ndimage.uniform_filter(light * light, 5) - middle * middle, 0))
    return spread / np.maximum(middle, 1)


def bare(view):
    """Flat bare ground: no contrast in any of the newest images, and the ground of the same colours around it."""
    most, seen = 0, np.zeros(view[0][1].shape, dtype=bool)
    for bands, usable in view:
        most = np.maximum(most, np.where(usable, contrast(bands), 0))
        seen |= usable
    flat = (ndimage.maximum_filter(most, 9) < FLAT) & seen
    if not flat.any():
        return flat
    near = ndimage.uniform_filter(flat.astype(np.float32), 25)
    same = (near > 0.02) & seen
    for bands, usable in view:
        for v in bands[:4]:
            tone = ndimage.uniform_filter(np.where(flat, v, 0).astype(np.float32), 25) / np.maximum(near, 0.001)
            same &= (np.abs(v - tone) < TONE * tone) | ~usable
    return ndimage.binary_propagation(flat, mask=flat | same)


def _bare(view, corner, block):
    """Flat bare ground on the fine grid of the block."""
    flat = bare(view)
    out = np.zeros((BLOCK, BLOCK), dtype=bool)
    r, c = corner[0] - block[0] * BLOCK, corner[1] - block[1] * BLOCK
    a, b = max(r, 0), max(c, 0)
    part = flat[a - r:BLOCK - r, b - c:BLOCK - c]
    out[a:a + part.shape[0], b:b + part.shape[1]] = part
    return out.repeat(vision.FINE, axis=0).repeat(vision.FINE, axis=1)


def _measure(grid, points, ring_start, owner, known, layers):
    """Add up the cells of every building: `layers` holds pairs of a result for all buildings and values on the grid."""
    o, r, c0, c1 = grid.spans(points, ring_start, owner)
    for total, values in layers:
        line = np.pad(np.cumsum(np.where(known, values, 0), axis=1, dtype=np.float64), ((0, 0), (1, 0)), mode='constant')
        np.add.at(total, o, line[r, c1] - line[r, c0])
    change = np.zeros((grid.rows, grid.cols + 1), dtype=np.int32)
    np.add.at(change, (r, c0), 1)
    np.add.at(change, (r, c1), -1)
    return np.cumsum(change, axis=1)[:, :-1] > 0


def _moved(points, epsg, other):
    """Points in another UTM zone."""
    if other == epsg or not len(points):
        return points
    return np.column_stack(geo.lonlat_to_utm(*geo.utm_to_lonlat(points[:, 0], points[:, 1], epsg), other))


def _grid(key, block, shape):
    return model.Grid(key[2] + block[1] * BLOCK * 10, key[3] - block[0] * BLOCK * 10, CELL, *shape)


def _is_ground(view, r, c):
    """Lawns are green in one season at least, and gaps between towers are dark. `r`, `c`: the pixels of the place."""
    green, light = [], []
    for bands, usable in view:
        ok = usable[r, c]
        if ok.mean() > 0.5:
            blue, leaf, red, near = bands[:4, r[ok], c[ok]].mean(axis=1)
            green.append((near - red) / (near + red + 1))
            light.append((blue + leaf + red) / 3)
    return bool(green) and (max(green) > GREEN or np.median(light) < DARK)


def _compare(out, answer, flat, key, block, epsg, land, xy, ring_start, owner, view, corner):
    """Measure the mapped buildings on the block and draw the ones the map does not have."""
    share, year, tall, known = answer
    grid = _grid(key, block, share.shape)
    plots = grid.cover(_moved(land.xy, epsg, key[1]), land.ring_start, land.owner)
    built = np.zeros(share.shape, dtype=bool)
    if len(xy):
        # The image and the map can lie a few metres apart, so both are read with a small blur.
        weight = np.maximum(share, year)
        soft = lambda v: ndimage.uniform_filter(v, 3)
        built = _measure(grid, _moved(xy, epsg, key[1]), ring_start, owner, known, (
            (out.share, soft(share)), (out.sure, soft(weight)), (out.height, soft(weight * tall)), (out.land, plots),
            (out.flat, flat), (out.cells, np.ones_like(share))))
    new = (share > SEEN) & known & plots & ~flat & ~ndimage.binary_dilation(built, iterations=2)
    new = ndimage.binary_opening(new, iterations=1)
    label, count = ndimage.label(new)
    if not count:
        return
    now, over = DRAWN if len(xy) else ALONE
    for k, box in enumerate(ndimage.find_objects(label), 1):
        mine = label[box] == k
        w = share[box][mine]
        # Car parks, sports fields and streets between towers can look a little like buildings, so be strict.
        if len(w) * CELL ** 2 < SMALLEST or w.mean() < now or year[box][mine].mean() < over:
            continue
        if len(xy) and _is_ground(view, *((np.nonzero(mine)[i] + box[i].start) // vision.FINE + block[i] * BLOCK - corner[i]
                                          for i in (0, 1))):
            continue
        height = float((tall[box][mine] * w).sum() / w.sum())
        for polygon in outline(mine, model.Grid(grid.west + box[1].start * CELL, grid.north - box[0].start * CELL, CELL,
                                                *mine.shape)):
            out.shapes.append([_moved(ring, key[1], epsg) for ring in polygon])
            out.tall.append(height)


def _look_back(out, net, pool, keys, xy, ring_start, owner, epsg, progress):
    """Mark the mapped buildings that are gone.

    Nothing stands on flat bare ground. Elsewhere a building that the newest images hardly show is not always gone, since
    the model never recognises some, such as a shed on a pier. It is gone when the model does see it in older images, and
    the place has changed or no image of the whole year shows anything. A place in the deep shadow of a tower tells
    nothing, so a building there stays. So does one that is only missing in the long shadows of winter.
    """
    out.gone = (out.flat > 0.8) & ~(out.share > SEEN)
    left = ~out.gone & (out.share < HARDLY) & (out.land > 0.1) & (out.cells * CELL ** 2 > BIG)
    if not left.any():
        return
    n = len(left)
    empty = out.sure < NOTHING * out.cells
    area, centre = geo.ring_measures(xy, ring_start)
    total = np.bincount(owner, weights=area, minlength=n)
    total = np.where(total == 0, 1, total)
    middle = np.column_stack([np.bincount(owner, weights=area * centre[:, k], minlength=n) / total for k in (0, 1)])
    for k, key in enumerate(keys):
        place = _moved(middle, epsg, key[1])
        r, c = ((key[3] - place[:, 1]) / 10).astype(np.int64), ((place[:, 0] - key[2]) / 10).astype(np.int64)
        mine = left & (np.minimum(r, c) > EDGE) & (np.maximum(r, c) < sentinel.SIDE - EDGE - WINDOW)
        if not mine.any():
            continue
        left &= ~mine
        cores, which = np.unique(np.column_stack([r, c])[mine] // WINDOW, axis=0, return_inverse=True)
        built = np.bincount(np.ravel(which), weights=out.cells[mine])
        cores = cores[np.argsort(-built)[:WINDOWS]] * WINDOW
        try:
            was, cells, alike = _then(net, pool, key, cores, keys[key][0], xy, ring_start, owner, np.flatnonzero(mine),
                                      empty, r, c, epsg, lambda v: progress((k + v) / len(keys)))
        except SourceUnavailable:
            continue
        changed = alike < ALIKE
        if min(90 if s.sun_height is None else s.sun_height for s in keys[key]) < DIM:
            changed &= out.sure < BEFORE * out.cells
        out.gone |= mine & (cells > 0.5 * out.cells) & (
            changed & (was >= BEFORE * cells) | empty & (was >= SEEN * cells))


def _then(net, pool, key, cores, now, xy, ring_start, owner, mine, empty, r, c, epsg, progress):
    """What clear images of some years ago show of the buildings `mine` in the squares `cores`.

    Returns the seen cells and all cells of every building, and how alike its place was in the old and the newest image.
    A building in deep shadow gets no cells.
    """
    day = datetime.datetime.strptime(now.day, '%Y-%m-%d') - datetime.timedelta(days=365 * PAST)
    west, north = key[2] + cores[:, 1] * 10.0, key[3] - cores[:, 0] * 10.0
    lon, lat = geo.utm_to_lonlat(np.r_[west, west + WINDOW * 10], np.r_[north, north - WINDOW * 10], key[1])
    scenes = [s for s in _bright(sentinel.search((lon.min(), lat.min(), lon.max(), lat.max()), days=150, cloud=20,
                                                 until=day + datetime.timedelta(days=75))) if s.tile == key[0]]
    scenes.sort(key=lambda s: abs(_number(s.day) - day.toordinal()))        # the same season has the same shadows
    (r0, c0), (r1, c1) = cores.min(axis=0), cores.max(axis=0) + WINDOW
    good = []
    for i in range(0, min(len(scenes), 18), 6):
        part = scenes[i:i + 6]
        for s, sky in zip(part, pool.map(lambda s: sentinel.clear(s, r0, r1, c0, c1), part)):
            good.append((np.mean([sky[(a - r0) // 2:(a - r0 + WINDOW) // 2, (b - c0) // 2:(b - c0 + WINDOW) // 2].mean()
                                  for a, b in cores]), s))
        if sum(share > 0.97 for share, _ in good) >= 2:
            break
    old = [s for share, s in sorted(good, key=lambda g: -g[0])[:2] if share > 0.5]
    if not old:
        raise SourceUnavailable('no older image')
    was, cells, alike, dark = np.zeros(len(r)), np.zeros(len(r)), np.ones(len(r)), np.zeros(len(r), dtype=bool)
    blocks = {}
    for a, b in cores.tolist():
        blocks.setdefault((a // BLOCK, b // BLOCK), []).append((a, b))
    points = _moved(xy, epsg, key[1])
    for k, (block, part) in enumerate(sorted(blocks.items())):
        progress(k / len(blocks))
        inside = mine[(r[mine] // BLOCK == block[0]) & (c[mine] // BLOCK == block[1])]
        two, corner = _read(pool, [now, old[0]], part, WINDOW, 4)
        a, b = r[inside] - corner[0], c[inside] - corner[1]
        ok = (a >= 0) & (b >= 0) & (a < two[0][1].shape[0]) & (b < two[0][1].shape[1])
        alike[inside[ok]] = _alike(two[0][0][:3], two[1][0][:3])[a[ok], b[ok]]
        dark[inside[ok]] = ndimage.uniform_filter(two[0][0][3].astype(np.float32), 3)[a[ok], b[ok]] < SHADE
        for i, u, v in zip(inside[ok], a[ok], b[ok]):               # a new roof next door is no change of the place itself
            if alike[i] < ALIKE and _own_change(two[0][0], two[1][0], u, v) < CHANGED:
                alike[i] = 1
        doubt = inside[((alike[inside] < ALIKE) | empty[inside]) & ~dark[inside]]
        doubt = set(map(tuple, (np.column_stack([r, c])[doubt] // WINDOW * WINDOW).tolist()))
        part = [p for p in part if p in doubt]
        if not part:
            continue
        view, corner = _read(pool, old, part, WINDOW)
        share, _, _, known = _answer(net, view, old, len(old), part, corner, block, lambda _: None, WINDOW)
        _measure(_grid(key, block, share.shape), points, ring_start, owner, known, (
            (was, ndimage.uniform_filter(share, 3)), (cells, np.ones_like(share))))
    cells[dark] = 0
    return was, cells, alike


def _alike(one, two, size=11):
    """Correlation of two images around every pixel."""
    mean = lambda v: ndimage.uniform_filter(v, size)
    both = first = second = 0
    for p, q in zip(one.astype(np.float64), two.astype(np.float64)):
        a, b = mean(p), mean(q)
        both, first, second = both + mean(p * q) - a * b, first + mean(p * p) - a * a, second + mean(q * q) - b * b
    return both / np.sqrt(np.maximum(first * second, 1))


def _own_change(new, old, r, c, half=30):
    """How much the 3 x 3 pixels at `r`, `c` changed between two images, as a part of the brightness within 300 m."""
    rows, cols = slice(max(r - half, 0), r + half + 1), slice(max(c - half, 0), c + half + 1)
    r, c, most = r - rows.start, c - cols.start, 0.0
    for p, q in zip(new, old):
        p, q = (ndimage.uniform_filter(v[rows, cols].astype(np.float64), 3) for v in (p, q))
        around = np.ones(p.shape, dtype=bool)
        around[max(r - 3, 0):r + 4, max(c - 3, 0):c + 4] = False
        use = around
        for _ in range(4):                              # fit a line between old and new values, without what changed
            x, y = q[use], p[use]
            slope = ((x - x.mean()) * (y - y.mean())).mean() / (x.var() + 1)
            off = p - y.mean() - slope * (q - x.mean())
            use = around & (np.abs(off) < 3.7 * np.median(np.abs(off[around])) + 1)
        most = max(most, np.abs(off[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]).mean() / (y.mean() + 1))
    return most


def grown(area, x, y, record, seen):
    """Buildings that stand much taller in the newest images than on the map: they grew or were replaced.

    A pixel of 10 m mixes a building with its neighbours, so only the tallest building of a place counts. Tested with the
    laser survey of San Francisco of 2023 (docs/VALIDATION.md).
    """
    out = np.zeros(len(area), dtype=bool)
    with np.errstate(invalid='ignore'):
        maybe = np.flatnonzero((area >= TALL) & (seen.share >= SEEN) & (seen.height > GREW[0] * record + GREW[1]))
    if not len(maybe):
        return out
    height = np.where(np.isfinite(record), record, seen.height)         # what stands around, by record or by image
    height = np.where(seen.gone | ~np.isfinite(height), 0, height)
    centre = np.array([np.asarray(s[0]).mean(axis=0) for s in seen.shapes]).reshape(-1, 2)
    at, height = np.r_[np.column_stack([x, y]), centre], np.r_[height, seen.tall]
    ok = np.flatnonzero(np.isfinite(at).all(axis=1))
    near = cKDTree(at[ok]).query_ball_point(at[maybe], AROUND)
    for k, others in zip(maybe.tolist(), near):
        around = ok[others]
        out[k] = seen.height[k] > height[around[around != k]].max(initial=0)
    return out


def outline(mask, grid):
    """Outline of a building seen as cells: a rectangle where that fits, otherwise its simplified edge."""
    r, c = np.nonzero(mask)
    p = np.column_stack([grid.west + (c + 0.5) * grid.cell, grid.north - (r + 0.5) * grid.cell])
    area = len(p) * grid.cell ** 2
    best = None
    for angle in np.radians(np.arange(0, 90, 3)):
        turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        q = p.dot(turn)
        lo, hi = q.min(axis=0) - grid.cell / 2, q.max(axis=0) + grid.cell / 2
        size = np.prod(hi - lo)
        if best is None or size < best[0]:
            best = size, lo, hi, turn
    size, lo, hi, turn = best
    if area >= 0.68 * size:
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * np.sqrt(area / size)
        corner = mid + half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        return [[corner.dot(turn.T)]]
    out = []
    for polygon in model.zone_outline(mask, grid, 1.0):
        rings = [simplify(ring, 2.5) for ring in polygon]
        if len(rings[0]) >= 3:
            out.append([rings[0]] + [x for x in rings[1:] if len(x) >= 3])
    return out


def simplify(ring, tolerance):
    """Fewer corners, none further than `tolerance` from the line (Douglas-Peucker)."""
    a = 0
    b = int(((ring - ring[0]) ** 2).sum(axis=1).argmax())
    closed, keep, todo = np.vstack([ring, ring[:1]]), {a, b}, [(a, b), (b, len(ring))]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        p, q = closed[a], closed[b]
        d = q - p
        v = closed[a + 1:b] - p
        far = np.abs(d[0] * v[:, 1] - d[1] * v[:, 0]) / max(np.hypot(*d), 1e-9)
        k = int(far.argmax())
        if far[k] > tolerance:
            keep.add(a + 1 + k)
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return ring[sorted(keep)]


def date_text(day):
    """2026-12-23 as 23 December 2026."""
    d = datetime.datetime.strptime(day, '%Y-%m-%d')
    return '%d %s' % (d.day, d.strftime('%B %Y'))
