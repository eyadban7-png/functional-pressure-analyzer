"""Building density and height from satellite images of late 2023 (Microsoft AI for Good Lab, CDLA-Permissive-2.0).

A world grid of about 75 m, cut into small files of 256 x 256 cells. Band 1 is the share of the ground covered by
buildings, band 2 the average building height divided by 100. Only the files that touch the study area are read.
"""
import math
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from fpa.net import SourceUnavailable, get_file

URL = 'https://opendata.aiforgood.ai/building-density/v1/2023q4/12-39-p3_ensemble_downsampled/L15-%04dE-%04dN.tif'
ATTRIBUTION = 'Building density and height 2023, Microsoft AI for Good Lab (CDLA-Permissive-2.0)'
QUADS = 2048            # files across the world
SIDE = 256              # cells across a file
MAX_FILES = 400


def _decode(data):
    """Two bands of 32-bit numbers from a small deflate TIFF written in strips."""
    if data[:4] != b'II*\x00':
        raise SourceUnavailable('The satellite building heights are not in the expected format.')
    at = struct.unpack_from('<I', data, 4)[0]
    size, code = {3: 2, 4: 4}, {3: 'H', 4: 'I'}
    tags = {}
    for i in range(struct.unpack_from('<H', data, at)[0]):
        tag, kind, count, value = struct.unpack_from('<HHII', data, at + 2 + 12 * i)
        if kind in size:
            where = at + 2 + 12 * i + 8 if size[kind] * count <= 4 else value
            tags[tag] = struct.unpack_from('<%d%s' % (count, code[kind]), data, where)
    if (tags.get(256), tags.get(257), tags.get(277), tags.get(258)) != ((SIDE,), (SIDE,), (2,), (32, 32)) \
            or tags.get(259, (0,))[0] not in (8, 32946) or 273 not in tags or tags.get(317, (1,))[0] not in (1, 2):
        raise SourceUnavailable('The satellite building heights use an encoding this tool cannot read.')
    raw = b''.join(zlib.decompress(data[o:o + n]) for o, n in zip(tags[273], tags[279]))
    cells = np.frombuffer(raw, dtype='<u4').reshape(SIDE, SIDE, 2)
    if tags.get(317, (1,))[0] == 2:
        cells = np.cumsum(cells, axis=1, dtype=np.uint32)
    return cells.view('<f4') if cells.flags['C_CONTIGUOUS'] else np.ascontiguousarray(cells).view('<f4')


class SatelliteGrid(object):
    """Share of ground covered by buildings, and their height in metres. NaN where the source says nothing."""

    def __init__(self, x0, y1, cover, height):
        self.x0, self.y1, self.cover, self.height = x0, y1, cover, height

    def _cell(self, lon, lat):
        """Position in cells (column, row), measured from the north-west corner."""
        x = (np.asarray(lon, dtype=np.float64) + 180) / 360 * QUADS * SIDE
        y = (1 + np.arcsinh(np.tan(np.radians(np.asarray(lat, dtype=np.float64)))) / math.pi) / 2 * QUADS * SIDE
        return x - self.x0 * SIDE, (self.y1 + 1) * SIDE - y

    def sample(self, lon, lat):
        """Cover and height at each position, between the four nearest cells."""
        c, r = self._cell(lon, lat)
        c, r = c - 0.5, r - 0.5
        h, w = self.cover.shape
        c0, r0 = np.floor(c).astype(np.int64), np.floor(r).astype(np.int64)
        total = np.zeros((2, len(c)))
        weight = np.zeros(len(c))
        for dr in (0, 1):
            for dc in (0, 1):
                rr, cc = r0 + dr, c0 + dc
                ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
                part = np.zeros(len(c))
                part[ok] = (np.abs(1 - dr - (r - r0)) * np.abs(1 - dc - (c - c0)))[ok]
                a, b = np.full(len(c), np.nan), np.full(len(c), np.nan)
                a[ok], b[ok] = self.cover[rr[ok], cc[ok]], self.height[rr[ok], cc[ok]]
                part[~np.isfinite(a)] = 0
                total[0] += np.where(part > 0, a, 0) * part
                total[1] += np.where(part > 0, b, 0) * part
                weight += part
        with np.errstate(invalid='ignore', divide='ignore'):
            return tuple(np.where(weight > 0, t / weight, np.nan) for t in total)


def fetch(bbox):
    """Read the grid for a (west, south, east, north) box in degrees."""
    x = [int((v + 180) / 360 * QUADS) for v in (bbox[0], bbox[2])]
    y = [int((1 + math.asinh(math.tan(math.radians(v))) / math.pi) / 2 * QUADS) for v in (bbox[1], bbox[3])]
    files = [(i, j) for j in range(y[0], y[1] + 1) for i in range(x[0], x[1] + 1)]
    if len(files) > MAX_FILES:
        raise SourceUnavailable('The study area is too large for the satellite building heights.')
    with ThreadPoolExecutor(8) as pool:
        data = list(pool.map(lambda f: get_file(URL % f), files))
    if not any(data):
        raise SourceUnavailable('There are no satellite building heights for this area.')
    shape = ((y[1] - y[0] + 1) * SIDE, (x[1] - x[0] + 1) * SIDE)
    cover, height = np.full(shape, np.nan, np.float32), np.full(shape, np.nan, np.float32)
    for (i, j), raw in zip(files, data):
        if raw:
            cells = _decode(raw)
            r, c = (y[1] - j) * SIDE, (i - x[0]) * SIDE
            cover[r:r + SIDE, c:c + SIDE], height[r:r + SIDE, c:c + SIDE] = cells[..., 0], cells[..., 1] * 100
    for band in (cover, height):
        band[band < 0] = np.nan
    return SatelliteGrid(x[0], y[1], cover, height)
