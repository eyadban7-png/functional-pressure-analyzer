"""Many polygons at once, as flat arrays (numpy only)."""
import struct

import numpy as np

from . import geo

_ONE_RING = struct.pack('<BII', 1, 3, 1)
MANY = 4000000          # corners handled at once


class Polygons(object):
    """Polygons as flat arrays.

    xy           corners; rings are open
    ring_start   first corner of each ring, plus a final entry
    owner        polygon of each ring, in rising order
    Outlines run counter-clockwise and holes clockwise. A hole follows its outline.
    """

    def __init__(self, xy, ring_start, owner, n):
        self.xy, self.ring_start, self.owner, self.n = xy, ring_start, owner, n
        area, centre = geo.ring_measures(xy, ring_start)
        self.ring_area = area
        signed = np.bincount(owner, weights=area, minlength=n)
        self.area = np.abs(signed)
        with np.errstate(divide='ignore', invalid='ignore'):
            self.x, self.y = (np.bincount(owner, weights=area * centre[:, k], minlength=n) / signed for k in (0, 1))

    def __len__(self):
        return self.n

    @classmethod
    def empty(cls):
        return cls(np.zeros((0, 2)), np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int64), 0)

    @classmethod
    def from_rings(cls, xy, ring_start, owner, hole, n):
        """Rings that run either way round, with a flag for the holes. The rings are turned where needed."""
        area = geo.ring_measures(xy, ring_start)[0]
        wrong = (area < 0) != np.asarray(hole, dtype=bool)
        if wrong.any():
            size = np.diff(ring_start)
            ring = np.repeat(np.arange(len(size)), size)
            place = np.arange(len(xy))
            back = ring_start[ring] + ring_start[ring + 1] - 1 - place
            xy = xy[np.where(wrong[ring], back, place)]
        return cls(xy, ring_start, owner, n)

    @classmethod
    def from_wkb(cls, shapes):
        """Polygons and multipolygons. A shape that is None or empty has no rings."""
        coords, size, owner, hole = [], [], [], []
        for i, shape in enumerate(shapes):
            if shape is None:
                continue
            if shape[:9] == _ONE_RING:
                coords.append(shape[13:-16])
                size.append((len(shape) - 29) // 16)
                owner.append(i)
                hole.append(False)
                continue
            for ring, inner in rings(shape):
                coords.append(ring[:-16])
                size.append(len(ring) // 16 - 1)
                owner.append(i)
                hole.append(inner)
        size = np.array(size, dtype=np.int64)
        xy = np.frombuffer(b''.join(bytes(c) for c in coords), dtype='<f8').reshape(-1, 2)
        return cls.from_rings(xy, np.r_[0, np.cumsum(size)], np.array(owner, dtype=np.int64), np.array(hole, dtype=bool),
                              len(shapes))

    @classmethod
    def join(cls, parts):
        """Several sets one after the other."""
        parts = [p for p in parts if p is not None]
        if not parts:
            return cls.empty()
        corner = np.cumsum([0] + [len(p.xy) for p in parts])
        first = np.cumsum([0] + [p.n for p in parts])
        return cls(np.vstack([p.xy for p in parts]),
                   np.concatenate([[0]] + [p.ring_start[1:] + a for p, a in zip(parts, corner)]).astype(np.int64),
                   np.concatenate([p.owner + a for p, a in zip(parts, first)]).astype(np.int64), int(first[-1]))

    def to_wkb(self):
        """One WKB per polygon, None for a polygon without rings."""
        size = np.diff(self.ring_start)
        new = np.r_[0, np.cumsum(size + 1)]
        ring = np.repeat(np.arange(len(size)), size + 1)
        step = np.arange(new[-1]) - new[ring]
        raw = self.xy[self.ring_start[:-1][ring] + step % np.maximum(size, 1)[ring]].astype('<f8').tobytes()
        out, count = [None] * self.n, np.bincount(self.owner, minlength=self.n)
        pack = struct.Struct('<I').pack
        for r, (o, m, a, hole) in enumerate(zip(self.owner.tolist(), (size + 1).tolist(), new.tolist(),
                                                (self.ring_area < 0).tolist())):
            piece = pack(m) + raw[16 * a:16 * (a + m)]
            if count[o] == 1:
                out[o] = _ONE_RING + piece
                continue
            if out[o] is None:
                out[o] = []
            if hole and out[o]:
                out[o][-1].append(piece)
            else:
                out[o].append([piece])
        for o in np.flatnonzero(count > 1).tolist():
            body = [struct.pack('<BII', 1, 3, len(p)) + b''.join(p) for p in out[o]]
            out[o] = body[0] if len(body) == 1 else struct.pack('<BII', 1, 6, len(body)) + b''.join(body)
        return out

    def edge(self):
        """Length of the edges of every polygon, holes included."""
        return np.bincount(self.owner, weights=geo.ring_lengths(self.xy, self.ring_start), minlength=self.n)

    def boxes(self):
        """Bounding box of every polygon: xmin, ymin, xmax, ymax."""
        out = np.full((self.n, 4), np.nan)
        out[:, :2], out[:, 2:] = np.inf, -np.inf
        if len(self.owner):
            first = self.ring_start[:-1]
            lo, hi = np.minimum.reduceat(self.xy, first, axis=0), np.maximum.reduceat(self.xy, first, axis=0)
            for k in (0, 1):
                np.minimum.at(out[:, k], self.owner, lo[:, k])
                np.maximum.at(out[:, 2 + k], self.owner, hi[:, k])
        return out

    def select(self, keep):
        """The polygons flagged in `keep`, renumbered."""
        keep = np.asarray(keep, dtype=bool)
        ring = keep[self.owner]
        size = np.diff(self.ring_start)
        return Polygons(self.xy[np.repeat(ring, size)], np.r_[0, np.cumsum(size[ring])],
                        (np.cumsum(keep) - 1)[self.owner[ring]], int(keep.sum()))

    def select_many(self, which):
        """The polygons of these numbers, in this order. A number can come more than once."""
        which = np.asarray(which, dtype=np.int64)
        first, last = np.searchsorted(self.owner, which), np.searchsorted(self.owner, which, side='right')
        many = last - first
        ring = np.repeat(first - np.r_[0, np.cumsum(many)[:-1]], many) + np.arange(many.sum()) if len(which) else np.zeros(0, int)
        size = np.diff(self.ring_start)[ring]
        corner = np.repeat(self.ring_start[ring] - np.r_[0, np.cumsum(size)[:-1]], size) + np.arange(size.sum()) if len(ring) else ring
        return Polygons(self.xy[corner], np.r_[0, np.cumsum(size)].astype(np.int64), np.repeat(np.arange(len(which)), many), len(which))

    def only(self, keep):
        """The same numbers, but only the flagged polygons have rings."""
        return self._rings(keep[self.owner])

    def replaced(self, which, new):
        """The polygons with those of the numbers `which` changed for new ones, in the same order."""
        if not len(which):
            return self
        stay = np.ones(self.n, dtype=bool)
        stay[which] = False
        old = self.only(stay)
        owner = np.r_[old.owner, np.asarray(which)[new.owner]]
        order = np.argsort(owner, kind='stable')
        size = np.r_[np.diff(old.ring_start), np.diff(new.ring_start)][order]
        first = np.r_[old.ring_start[:-1], new.ring_start[:-1] + len(old.xy)][order]
        corner = np.repeat(first - np.r_[0, np.cumsum(size)[:-1]], size) + np.arange(size.sum())
        return Polygons(np.vstack([old.xy, new.xy])[corner], np.r_[0, np.cumsum(size)], owner[order], self.n)

    def without_small(self, least):
        """The polygons without parts of less than `least` square metres."""
        part = np.cumsum(self.ring_area >= 0) - 1
        size = np.bincount(np.maximum(part, 0), weights=self.ring_area)
        return self._rings(size[np.maximum(part, 0)] >= least)

    def without_double(self, least=0.02):
        """The polygons without corners closer than `least` metres to the next one. ArcGIS takes these for mistakes."""
        if not len(self.owner):
            return self
        end = np.arange(1, len(self.xy) + 1)
        end[self.ring_start[1:] - 1] = self.ring_start[:-1]
        keep = np.hypot(*(self.xy[end] - self.xy).T) >= least
        if keep.all():
            return self
        size = np.add.reduceat(keep.astype(np.int64), self.ring_start[:-1])
        good = size >= 3
        keep &= np.repeat(good, np.diff(self.ring_start))
        return Polygons(self.xy[keep], np.r_[0, np.cumsum(size[good])], self.owner[good], self.n)

    def _rings(self, ring):
        size = np.diff(self.ring_start)
        return Polygons(self.xy[np.repeat(ring, size)], np.r_[0, np.cumsum(size[ring])], self.owner[ring], self.n)

    def corners(self):
        """The polygon of every corner."""
        return np.repeat(self.owner, np.diff(self.ring_start))

    def moved(self, by):
        """Every polygon moved by its own distance, (n, 2) metres."""
        return Polygons(self.xy + by[self.corners()], self.ring_start, self.owner, self.n)

    def outer(self):
        """Corners of the outlines without the holes: corners, first corner of every polygon, and which polygons have any."""
        ring = self.ring_area >= 0
        size = np.diff(self.ring_start)
        many = np.bincount(self.owner[ring], weights=size[ring], minlength=self.n).astype(np.int64)
        return self.xy[np.repeat(ring, size)], np.r_[0, np.cumsum(many[many > 0])], many > 0


def inside(xy, which, polygons):
    """For every point, whether it lies in the polygon with the number `which`. Holes do not count as inside."""
    ring_of = np.repeat(np.arange(len(polygons.owner)), np.diff(polygons.ring_start))
    follow = np.arange(len(polygons.xy)) + 1
    last = polygons.ring_start[1:] - 1
    follow[last] = polygons.ring_start[:-1]
    count = np.bincount(polygons.owner[ring_of], minlength=polygons.n)
    start = np.r_[0, np.cumsum(count)]
    out = np.zeros(len(xy), dtype=bool)
    todo = np.cumsum(count[which])
    cuts = np.searchsorted(todo, np.arange(MANY, todo[-1] + MANY, MANY), side='left') + 1 if len(todo) else []
    a = 0
    for b in np.minimum(cuts, len(xy)).tolist():
        if b <= a:
            continue
        w = which[a:b]
        n = count[w]
        point = np.repeat(np.arange(b - a), n)
        corner = np.repeat(start[w] - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
        x, y = xy[a:b, 0][point], xy[a:b, 1][point]
        x0, y0 = polygons.xy[corner].T
        x1, y1 = polygons.xy[follow[corner]].T
        cross = (y0 > y) != (y1 > y)
        cross[cross] = x[cross] < x0[cross] + (y[cross] - y0[cross]) / (y1[cross] - y0[cross]) * (x1[cross] - x0[cross])
        out[a:b] = np.bincount(point[cross], minlength=b - a) % 2 == 1
        a = b
    return out


def near(xy, polygons, cell=40.0):
    """Pairs of a point and a polygon whose box holds the point."""
    box = polygons.boxes()
    real = np.flatnonzero(np.isfinite(box[:, 0]))
    if not len(real) or not len(xy):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    lo, hi = np.floor(box[real, :2] / cell).astype(np.int64), np.floor(box[real, 2:] / cell).astype(np.int64)
    wide = hi - lo + 1
    n = wide[:, 0] * wide[:, 1]
    who = np.repeat(np.arange(len(real)), n)
    step = np.arange(n.sum()) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)
    key = (lo[who, 0] + step % wide[who, 0]) * (1 << 32) + lo[who, 1] + step // wide[who, 0]
    order = np.argsort(key, kind='stable')
    key, who = key[order], real[who[order]]
    c = np.floor(xy / cell).astype(np.int64)
    want = c[:, 0] * (1 << 32) + c[:, 1]
    a, b = np.searchsorted(key, want), np.searchsorted(key, want, side='right')
    point = np.repeat(np.arange(len(xy)), b - a)
    poly = who[np.repeat(a - np.r_[0, np.cumsum(b - a)[:-1]], b - a) + np.arange((b - a).sum())]
    ok = (xy[point] >= box[poly, :2]).all(axis=1) & (xy[point] <= box[poly, 2:]).all(axis=1)
    return point[ok], poly[ok]


def covered(a, b, side=5):
    """About how much of every polygon of `a` lies under those of `b`, from 0 to 1. Tells it from up to 25 points in each."""
    out = np.zeros(a.n)
    for who, point, _ in _common(a, b, side):
        hit = np.zeros(len(who), dtype=bool)
        hit[point] = True
        out += np.bincount(who, weights=hit, minlength=a.n) / np.maximum(np.bincount(who, minlength=a.n), 1)
    return out


def shared(a, b, side=7):
    """Every two polygons that lie over each other: number in `a`, number in `b`, and about how much of the first is common."""
    out = [(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))]
    for who, point, poly in _common(a, b, side):
        pair, n = np.unique(who[point] * b.n + poly, return_counts=True)
        out.append((pair // b.n, pair % b.n, n / np.bincount(who, minlength=a.n)[pair // b.n]))
    return tuple(np.concatenate(v) for v in zip(*out))


def _common(a, b, side):
    """Points inside the polygons of `a`, as (polygon of each point, points under one of `b`, that polygon of `b`)."""
    if not a.n or not b.n or not len(b.owner):
        return
    box, step = a.boxes(), (np.arange(side) + 0.5) / side
    u, v = (g.ravel() for g in np.meshgrid(step, step))
    for i in range(0, a.n, 100000):
        who = np.arange(i, min(i + 100000, a.n))
        who = who[np.isfinite(box[who, 0])]
        size = box[who, 2:] - box[who, :2]
        xy = np.column_stack([(box[who, :1] + size[:, :1] * u).ravel(), (box[who, 1:2] + size[:, 1:] * v).ravel()])
        who = np.repeat(who, len(u))
        own = inside(xy, who, a)
        xy, who = xy[own], who[own]
        point, poly = near(xy, b)
        under = inside(xy[point], poly, b)
        yield who, point[under], poly[under]


def _far(point, a, b):
    """Distance of each point from its own edge a-b."""
    u, v = b - a, point - a
    t = np.clip((u * v).sum(axis=1) / np.maximum((u * u).sum(axis=1), 1e-12), 0, 1)
    return np.hypot(*(v - u * t[:, None]).T)


def crossing(polygons, touch=0.004):
    """Polygons with two edges that cross or touch each other. Some outlines of the maps do, and ArcGIS must mend them."""
    p = polygons
    out = np.zeros(p.n, dtype=bool)
    if not len(p.owner):
        return out
    end = np.arange(len(p.xy)) + 1
    end[p.ring_start[1:] - 1] = p.ring_start[:-1]
    owner = p.corners()
    # An edge that goes back along the one before it
    a, b = p.xy[end] - p.xy, p.xy[end[end]] - p.xy[end]
    long = np.hypot(*a.T) * np.hypot(*b.T)
    out[owner[(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) <= 1e-3 * long) & ((a * b).sum(axis=1) <= 0)]] = True
    many = np.bincount(owner, minlength=p.n)
    first = np.r_[0, np.cumsum(many)]
    todo = np.cumsum(many * many)
    cuts = np.unique(np.searchsorted(todo, np.arange(MANY, todo[-1] + MANY, MANY), side='left') + 1)
    start = 0
    for stop in np.minimum(cuts, p.n).tolist():                         # every pair of edges of one polygon
        n = many[start:stop]
        one = np.arange(first[start], first[stop])
        repeat = np.repeat(n, n)
        i = np.repeat(one, repeat)
        j = np.repeat(np.repeat(first[start:stop], n) - np.r_[0, np.cumsum(repeat)[:-1]], repeat) + np.arange(len(i))
        ok = (i < j) & (end[i] != j) & (end[j] != i)
        i, j = i[ok], j[ok]
        a, b, c, d = p.xy[i], p.xy[end[i]], p.xy[j], p.xy[end[j]]
        near = ((np.minimum(a, b) <= np.maximum(c, d) + touch) & (np.minimum(c, d) <= np.maximum(a, b) + touch)).all(axis=1)
        i, a, b, c, d = i[near], a[near], b[near], c[near], d[near]
        side = lambda u, v, w: (v[:, 0] - u[:, 0]) * (w[:, 1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (w[:, 0] - u[:, 0])
        hit = (side(a, b, c) * side(a, b, d) <= 0) & (side(c, d, a) * side(c, d, b) <= 0)
        for point, u, v in ((a, c, d), (b, c, d), (c, a, b), (d, a, b)):
            hit |= _far(point, u, v) < touch
        out[owner[i[hit]]] = True
        start = stop
    return out


def rings(wkb):
    """(coordinates as bytes, True for a hole) of every ring of a 2D polygon or multipolygon."""
    kind, count = struct.unpack_from('<II', wkb, 1)
    pos, parts = 9, 1
    if kind == 6:
        parts = count
    out = []
    for _ in range(parts):
        if kind == 6:
            count = struct.unpack_from('<I', wkb, pos + 5)[0]
            pos += 9
        for k in range(count):
            n = struct.unpack_from('<I', wkb, pos)[0]
            if n > 3:
                out.append((bytes(wkb[pos + 4:pos + 4 + 16 * n]), k > 0))
            pos += 4 + 16 * n
    return out


def rings_to_wkb(polygons):
    """WKB from [[outline, hole, ...], ...], each ring an open (n, 2) array."""
    body = []
    for polygon in polygons:
        part = struct.pack('<BII', 1, 3, len(polygon))
        for ring in polygon:
            closed = np.vstack([ring, ring[:1]]).astype('<f8')
            part += struct.pack('<I', len(closed)) + closed.tobytes()
        body.append(part)
    return body[0] if len(body) == 1 else struct.pack('<BII', 1, 6, len(body)) + b''.join(body)


def from_lists(shapes):
    """Polygons from [[[outline, hole, ...], ...], ...]: for every shape its parts, each an outline and its holes."""
    xy, size, owner, hole = [np.zeros((0, 2))], [], [], []
    for i, parts in enumerate(shapes):
        for part in parts:
            for k, ring in enumerate(part):
                xy.append(np.asarray(ring, dtype=np.float64))
                size.append(len(ring))
                owner.append(i)
                hole.append(k > 0)
    return Polygons.from_rings(np.vstack(xy), np.r_[0, np.cumsum(size)].astype(np.int64), np.array(owner, dtype=np.int64),
                               np.array(hole, dtype=bool), len(shapes))
