"""Read selected tiles from a remote PMTiles v3 archive.

Overture publishes its buildings both as GeoParquet and as PMTiles. The GeoParquet files are compressed with
ZSTD, which the Python that ships with ArcGIS Pro 3.0 cannot unpack. PMTiles uses gzip, so it opens in every
ArcGIS Pro version without installing anything.
"""
import bisect
import gzip
import struct

from .net import SourceUnavailable, get_range, get_ranges

HEADER_BYTES = 16384


def _varint(buf, pos):
    value = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
        shift += 7


def _directory(raw):
    buf = gzip.decompress(raw)
    n, pos = _varint(buf, 0)
    ids, runs, lengths, offsets = [], [], [], []
    tile = 0
    for _ in range(n):
        d, pos = _varint(buf, pos)
        tile += d
        ids.append(tile)
    for _ in range(n):
        d, pos = _varint(buf, pos)
        runs.append(d)
    for _ in range(n):
        d, pos = _varint(buf, pos)
        lengths.append(d)
    for i in range(n):
        d, pos = _varint(buf, pos)
        offsets.append(offsets[-1] + lengths[i - 1] if d == 0 and i else d - 1)
    return ids, runs, lengths, offsets


def tile_id(z, x, y):
    """Hilbert-curve tile number defined by the PMTiles v3 specification."""
    base = ((1 << (2 * z)) - 1) // 3
    d, s = 0, (1 << z) // 2
    while s > 0:
        rx = 1 if x & s else 0
        ry = 1 if y & s else 0
        d += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                x, y = s - 1 - (x & (s - 1)), s - 1 - (y & (s - 1))
            else:
                x, y = x & (s - 1), y & (s - 1)
            x, y = y, x
        else:
            x, y = x & (s - 1), y & (s - 1)
        s //= 2
    return base + d


class PMTiles(object):
    def __init__(self, url):
        self.url = url
        head = get_range(url, 0, HEADER_BYTES)
        if head[:7] != b'PMTiles' or head[7] != 3:
            raise SourceUnavailable('The building archive is not in the expected format (PMTiles v3).')
        f = struct.unpack('<11Q', head[8:96])
        self.leaf_offset, self.data_offset = f[4], f[6]
        if head[97] != 2 or head[98] != 2:
            raise SourceUnavailable('The building archive uses a compression this tool cannot read.')
        self.min_zoom, self.max_zoom = head[100], head[101]
        root = head[f[0]:f[0] + f[1]] if f[0] + f[1] <= len(head) else get_range(url, f[0], f[1])
        self.root = _directory(root)
        self._leaves = {}

    def _locate(self, ids):
        """Map tile ids to (offset, length); ids with no tile are left out."""
        found, level = {}, {None: list(ids)}
        for _ in range(4):
            missing = [k for k in level if k is not None and k not in self._leaves]
            if missing:
                raw = get_ranges(self.url, [(self.leaf_offset + a, n) for a, n in missing])
                self._leaves.update((k, _directory(r)) for k, r in zip(missing, raw))
            deeper = {}
            for key, wanted in level.items():
                d_ids, runs, lengths, offsets = self.root if key is None else self._leaves[key]
                for t in wanted:
                    i = bisect.bisect_right(d_ids, t) - 1
                    if i < 0:
                        continue
                    if runs[i]:
                        if t - d_ids[i] < runs[i]:
                            found[t] = (self.data_offset + offsets[i], lengths[i])
                    else:
                        deeper.setdefault((offsets[i], lengths[i]), []).append(t)
            if not deeper:
                break
            level = deeper
        return found

    def read(self, tiles, z, progress=None):
        """Return {(x, y): decompressed tile} for the tiles that exist."""
        ids = {tile_id(z, x, y): (x, y) for x, y in tiles}
        where = self._locate(ids)
        keys = sorted(where, key=lambda t: where[t][0])
        raw = get_ranges(self.url, [where[t] for t in keys], progress=progress)
        return {ids[t]: gzip.decompress(b) for t, b in zip(keys, raw)}
