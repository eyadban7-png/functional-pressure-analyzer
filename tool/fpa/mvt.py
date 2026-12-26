"""Decode one polygon layer of a Mapbox Vector Tile into numpy arrays.

The heavy parts (numbers and geometry commands) are decoded with array operations, so a city of several hundred
thousand buildings is read in seconds with plain Python and numpy.
"""
import struct

import numpy as np


def _varint(buf, pos):
    value = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
        shift += 7


def _varints(raw):
    """Decode a run of varints. Returns the values and, for every byte, how many values ended before it."""
    b = np.frombuffer(raw, dtype=np.uint8)
    ends = np.flatnonzero(b < 128)
    starts = np.empty_like(ends)
    if len(ends):
        starts[0] = 0
        starts[1:] = ends[:-1] + 1
    size = ends - starts + 1
    out = np.zeros(len(ends), dtype=np.int64)
    for i in range(int(size.max()) if len(size) else 0):
        m = size > i
        out[m] |= (b[starts[m] + i] & 127).astype(np.int64) << (7 * i)
    before = np.zeros(len(b) + 1, dtype=np.int64)
    np.cumsum(b < 128, out=before[1:])
    return out, before


def _value(buf):
    pos, n = 0, len(buf)
    while pos < n:
        key, pos = _varint(buf, pos)
        field, wire = key >> 3, key & 7
        if wire == 2:
            size, pos = _varint(buf, pos)
            return bytes(buf[pos:pos + size]).decode('utf-8', 'replace')
        if wire == 1:
            return struct.unpack_from('<d', buf, pos)[0]
        if wire == 5:
            return struct.unpack_from('<f', buf, pos)[0]
        v, pos = _varint(buf, pos)
        if field == 6:
            return (v >> 1) ^ -(v & 1)
        if field == 7:
            return bool(v)
        return v - (1 << 64) if field == 4 and v >> 63 else v
    return None


class Layer(object):
    """Polygons of one tile layer in tile units.

    xy            (n, 2) vertices, rings not repeated at the end
    ring_start    first vertex of each ring, with a final entry equal to n
    ring_feature  feature index of each ring
    attr          {name: list of values, one per feature, None when absent}
    """

    def __init__(self, extent, n, xy, ring_start, ring_feature, attr):
        self.extent, self.n, self.xy = extent, n, xy
        self.ring_start, self.ring_feature, self.attr = ring_start, ring_feature, attr


def decode_layer(tile, name, fields):
    """Decode polygon layer `name`, keeping only the attributes listed in `fields`. None if the layer is absent."""
    buf = memoryview(tile)
    pos, n = 0, len(buf)
    while pos < n:
        key, pos = _varint(buf, pos)
        size, pos = _varint(buf, pos)
        body = buf[pos:pos + size]
        pos += size
        if key == 0x1A:
            layer = _layer(body, name, fields)
            if layer is not None:
                return layer
    return None


def _layer(buf, wanted, fields):
    pos, n = 0, len(buf)
    features, keys, values, extent, name = [], [], [], 4096, None
    while pos < n:
        key, pos = _varint(buf, pos)
        if key & 7 == 0:
            v, pos = _varint(buf, pos)
            if key >> 3 == 5:
                extent = v
            continue
        size, pos = _varint(buf, pos)
        part = buf[pos:pos + size]
        pos += size
        field = key >> 3
        if field == 1:
            name = bytes(part).decode('utf-8')
            if name != wanted:
                return None
        elif field == 2:
            features.append(part)
        elif field == 3:
            keys.append(bytes(part).decode('utf-8'))
        elif field == 4:
            values.append(part)
    if name != wanted:
        return None

    tags, geoms = [], []
    for f in features:
        pos, n = 0, len(f)
        tag = geom = b''
        kind = 0
        while pos < n:
            key = f[pos]
            pos += 1
            if key & 7 == 2:
                size = f[pos]
                pos += 1
                if size > 127:
                    size, pos = _varint(f, pos - 1)
                if key == 0x12:
                    tag = f[pos:pos + size]
                elif key == 0x22:
                    geom = f[pos:pos + size]
                pos += size
            else:
                v, pos = _varint(f, pos)
                if key == 0x18:
                    kind = v
        if kind == 3 and len(geom):
            tags.append(tag)
            geoms.append(geom)
    count = len(geoms)
    xy, ring_start, ring_feature = _rings(geoms)
    return Layer(extent, count, xy, ring_start, ring_feature, _attributes(tags, keys, values, fields))


def _offsets(parts):
    size = np.fromiter((len(p) for p in parts), dtype=np.int64, count=len(parts))
    off = np.zeros(len(parts) + 1, dtype=np.int64)
    np.cumsum(size, out=off[1:])
    return off


def _attributes(tags, keys, values, fields):
    count = len(tags)
    out = {f: [None] * count for f in fields}
    if not count:
        return out
    v, before = _varints(b''.join(tags))
    owner = np.repeat(np.arange(count), np.diff(before[_offsets(tags)]) // 2)
    k, val = v[0::2], v[1::2]
    cache = {}
    for f in fields:
        if f not in keys:
            continue
        m = np.flatnonzero(k == keys.index(f))
        column = out[f]
        for i, j in zip(owner[m].tolist(), val[m].tolist()):
            if j not in cache:
                cache[j] = _value(values[j])
            column[i] = cache[j]
    return out


def _rings(geoms):
    """Turn the command streams of all features into one vertex array.

    Every coordinate is a delta from the previous one within a feature, so the positions are a running sum. The
    commands are located feature by feature in parallel: each step reads one command of every unfinished feature.
    """
    empty = np.zeros((0, 2), dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if not geoms:
        return empty
    v, before = _varints(b''.join(geoms))
    bound = before[_offsets(geoms)]
    pos, end = bound[:-1].copy(), bound[1:]
    is_param = np.ones(len(v), dtype=bool)
    starts, owners = [], []
    active = np.flatnonzero(pos < end)
    while len(active):
        p = pos[active]
        command = v[p]
        is_param[p] = False
        op, n = command & 7, command >> 3
        move = op == 1
        starts.append(p[move] + 1)
        owners.append(active[move])
        pos[active] = p + 1 + np.where(op == 7, 0, 2 * n)
        active = active[pos[active] < end[active]]
    if not starts:
        return empty
    delta = v[is_param]
    delta = (delta >> 1) ^ -(delta & 1)
    delta = delta.reshape(-1, 2)
    index = np.cumsum(is_param) - 1          # position of each parameter among all parameters
    start = np.concatenate(starts)
    owner = np.concatenate(owners)
    order = np.argsort(start, kind='stable')
    ring_start = index[start[order]] // 2
    ring_feature = owner[order]
    xy = np.cumsum(delta, axis=0)
    # Restart the running sum at the first vertex of every feature.
    first = np.flatnonzero(np.r_[True, ring_feature[1:] != ring_feature[:-1]])
    head = ring_start[first]
    base = np.zeros((len(head), 2), dtype=np.int64)
    base[1:] = xy[head[1:] - 1]
    span = np.diff(np.r_[head, len(xy)])
    xy = xy - np.repeat(base, span, axis=0)
    return xy, np.r_[ring_start, len(xy)], ring_feature
