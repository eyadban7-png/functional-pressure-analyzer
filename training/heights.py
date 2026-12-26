"""Average building height from World Settlement Footprint 3D (DLR, CC BY 4.0), a global grid of about 90 m.

Used only for buildings whose own height is unknown. The global file is 2 GB, so only the 512 x 512 blocks that
cover the study area are read.
"""
import struct

import numpy as np

from fpa.net import SourceUnavailable, get_range, get_ranges

URL = 'https://download.geoservice.dlr.de/WSF3D/files/global/WSF3D_V02_BuildingHeight.tif'
ATTRIBUTION = 'World Settlement Footprint 3D, (c) DLR (CC BY 4.0)'
SCALE = 0.1          # stored as decimetres
_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 8: 2, 11: 4, 12: 8, 16: 8}
_CODE = {3: 'H', 4: 'I', 8: 'h', 11: 'f', 12: 'd', 16: 'Q'}


def _lzw(data):
    """Decode TIFF LZW (most significant bit first, early change)."""
    base = [bytes((i,)) for i in range(256)] + [b'', b'']
    table, out = list(base), []
    width, bits, held, prev = 9, 0, 0, None
    for byte in data:
        held = (held << 8) | byte
        bits += 8
        if bits < width:
            continue
        bits -= width
        code = held >> bits
        held &= (1 << bits) - 1
        if code == 256:
            table, width, prev = list(base), 9, None
            continue
        if code == 257:
            break
        if prev is None:
            entry = table[code]
        else:
            entry = table[code] if code < len(table) else prev + prev[:1]
            table.append(prev + entry[:1])
        out.append(entry)
        prev = entry
        size = len(table)
        if size >= 2047:
            width = 12
        elif size >= 1023:
            width = 11
        elif size >= 511:
            width = 10
    return b''.join(out)


class HeightGrid(object):
    """Heights in metres for a window; 0 where the source has no building height."""

    def __init__(self, west, north, step, values):
        self.west, self.north, self.step, self.values = west, north, step, values

    def sample(self, lon, lat):
        """Height at each position. Cells without a value take the mean of their neighbours (3 x 3, then 5 x 5)."""
        h, w = self.values.shape
        c = np.floor((np.asarray(lon) - self.west) / self.step).astype(np.int64)
        r = np.floor((self.north - np.asarray(lat)) / self.step).astype(np.int64)
        inside = (c >= 0) & (c < w) & (r >= 0) & (r < h)
        out = np.full(len(c), np.nan)
        if not inside.any():
            return out
        filled = self.values.astype(np.float64)
        for reach in (1, 2):
            gap = filled <= 0
            if not gap.any():
                break
            total, count = np.zeros_like(filled), np.zeros_like(filled)
            padded = np.pad(self.values, reach, mode='constant')
            for dy in range(2 * reach + 1):
                for dx in range(2 * reach + 1):
                    block = padded[dy:dy + h, dx:dx + w]
                    total += block
                    count += block > 0
            fill = gap & (count > 0)
            filled[fill] = total[fill] / count[fill]
        v = filled[r[inside], c[inside]]
        out[inside] = np.where(v > 0, v, np.nan)
        return out


def fetch(bbox, url=URL):
    """Read the height window for a (west, south, east, north) box in degrees."""
    head = get_range(url, 0, 8192)
    if head[:4] != b'II+\x00':
        raise SourceUnavailable('The building height grid is not in the expected format (BigTIFF).')
    ifd = struct.unpack_from('<Q', head, 8)[0]
    if ifd + 8 + 40 * 20 > len(head):
        head = head + get_range(url, len(head), 65536)
    tags = {}
    for i in range(struct.unpack_from('<Q', head, ifd)[0]):
        tag, kind, count, value = struct.unpack_from('<HHQQ', head, ifd + 8 + 20 * i)
        inline = ifd + 8 + 20 * i + 12
        tags[tag] = (kind, count, inline if _SIZE.get(kind, 1) * count <= 8 else value)

    def read(tag):
        kind, count, at = tags[tag]
        size = _SIZE[kind] * count
        raw = head[at:at + size] if at + size <= len(head) else get_range(url, at, size)
        return struct.unpack('<%d%s' % (count, _CODE[kind]), raw)

    width, height = read(256)[0], read(257)[0]
    if read(259)[0] != 5 or read(258)[0] != 16 or (317 in tags and read(317)[0] != 1):
        raise SourceUnavailable('The building height grid uses an encoding this tool cannot read.')
    tw, th = read(322)[0], read(323)[0]
    step = read(33550)[0]
    tie = read(33922)
    west, north = tie[3], tie[4]
    margin = 3
    c0 = max(int((bbox[0] - west) / step) - margin, 0)
    c1 = min(int((bbox[2] - west) / step) + margin, width - 1)
    r0 = max(int((north - bbox[3]) / step) - margin, 0)
    r1 = min(int((north - bbox[1]) / step) + margin, height - 1)
    if c0 > c1 or r0 > r1:
        raise SourceUnavailable('The study area lies outside the building height grid.')
    across = (width + tw - 1) // tw
    blocks = [(r, c) for r in range(r0 // th, r1 // th + 1) for c in range(c0 // tw, c1 // tw + 1)]
    (ok, _, oat), (sk, _, sat) = tags[324], tags[325]
    so, ss = _SIZE[ok], _SIZE[sk]
    n = [r * across + c for r, c in blocks]
    raw = get_ranges(url, [(oat + so * i, so) for i in n] + [(sat + ss * i, ss) for i in n], gap=4096)
    offset = [struct.unpack('<' + _CODE[ok], b)[0] for b in raw[:len(n)]]
    size = [struct.unpack('<' + _CODE[sk], b)[0] for b in raw[len(n):]]
    values = np.zeros((r1 - r0 + 1, c1 - c0 + 1), dtype=np.float32)
    present = [i for i in range(len(n)) if size[i]]
    data = get_ranges(url, [(offset[i], size[i]) for i in present])
    for i, block in zip(present, data):
        r, c = blocks[i]
        tile = np.frombuffer(_lzw(block), dtype='<i2').reshape(th, tw)
        a, b = max(r0, r * th), min(r1 + 1, (r + 1) * th)
        d, e = max(c0, c * tw), min(c1 + 1, (c + 1) * tw)
        values[a - r0:b - r0, d - c0:e - c0] = tile[a - r * th:b - r * th, d - c * tw:e - c * tw]
    np.clip(values, 0, None, out=values)
    return HeightGrid(west + c0 * step, north - r0 * step, step, values * SCALE)
