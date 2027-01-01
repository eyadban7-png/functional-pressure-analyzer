"""The newest clear Sentinel-2 satellite images: 10 m, the whole world, a new one about every 5 days, no account.

The images are read straight from the public archive on Amazon Web Services. When that does not answer, or has no recent
image, the public archive of Microsoft is asked. Only the blocks that cover the study area are downloaded.
"""
import datetime
import re
import struct
import threading
import zlib
from collections import OrderedDict

import numpy as np

from .net import SourceUnavailable, get_json, get_range, get_ranges

SEARCH = (('https://earth-search.aws.element84.com/v1/search', 'properties.datetime'),          # address, field to sort by
          ('https://planetarycomputer.microsoft.com/api/stac/v1/search', 'datetime'))
KEY = 'https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a'      # opens the files of the second archive
COLLECTION = 'sentinel-2-l2a'
LATE = 30               # days without an image after which the second archive is asked too
BANDS = (('blue', 1), ('green', 1), ('red', 1), ('nir', 1), ('swir16', 2), ('swir22', 2))      # 2: pixels of 20 m
OTHER = {'blue': 'B02', 'green': 'B03', 'red': 'B04', 'nir': 'B08', 'swir16': 'B11', 'swir22': 'B12', 'scl': 'SCL'}
SIDE = 10980            # pixels of 10 m across one image
ATTRIBUTION = 'Contains modified Copernicus Sentinel data'
CLOUDY = (0, 1, 3, 8, 9, 10, 11)  # no data, broken pixel, cloud shadow, cloud, dense cloud, thin cloud, snow


_HELD, _LOCK = OrderedDict(), threading.Lock()       # blocks read last, still compressed: neighbouring windows share them
HOLD = 300e6                                          # bytes


def _blocks(url, wanted):
    """Compressed blocks of one file: {number: bytes}. `wanted` holds (number, position, size)."""
    with _LOCK:
        out = {n: _HELD[url, n] for n, _, _ in wanted if (url, n) in _HELD}
    new = [w for w in wanted if w[0] not in out]
    for (n, _, _), raw in zip(new, get_ranges(_address(url), [w[1:] for w in new], workers=4) if new else ()):
        out[n] = raw
    with _LOCK:
        for n in out:
            _HELD[url, n] = out[n]
            _HELD.move_to_end((url, n))
        while sum(map(len, _HELD.values())) > HOLD:
            _HELD.popitem(last=False)
    return out


class Scene(object):
    """One image: where it lies, when it was taken, where the sun stood and where its files are."""

    def __init__(self, item):
        p, a = item['properties'], item['assets']
        self.id, self.day = item['id'], p['datetime'][:10]
        self.cloud = float(p.get('eo:cloud_cover') or 0)
        self.missing = float(p.get('s2:nodata_pixel_percentage') or 0)
        code = p.get('proj:epsg') or str(p.get('proj:code', '')).split(':')[-1]
        self.epsg = int(code)
        first = 'red' in a
        self.files = {k: a[k if first else OTHER[k]]['href'] for k in OTHER}
        if not all(f.startswith('http') for f in self.files.values()):
            raise ValueError('its files cannot be read')        # a few old images are only kept in another form
        t = a['red' if first else OTHER['red']]['proj:transform']
        self.west, self.north = float(t[2]), float(t[5])
        self.sun_height, self.sun_direction = p.get('view:sun_elevation'), p.get('view:sun_azimuth')
        if self.sun_height is None and p.get('s2:mean_solar_zenith') is not None:
            self.sun_height, self.sun_direction = 90 - p['s2:mean_solar_zenith'], p.get('s2:mean_solar_azimuth')
        if first:
            self.tile = '%s%s%s' % (p.get('mgrs:utm_zone'), p.get('mgrs:latitude_band'), p.get('mgrs:grid_square'))
            self.offset, self.sure = 0 if p.get('earthsearch:boa_offset_applied', True) else 1000, False
        else:
            self.tile = re.search(r'_T(\d\d[A-Z]{3})_', self.id).group(1).lstrip('0')
            self.offset, self.sure = 1000 if self.day >= '2022-01-25' else 0, True


_KEY = {}


def _address(url):
    """The address to read a file from. The second archive asks for a key that is free, needs no account and runs out."""
    if '.blob.core.windows.net/' not in url:
        return url
    now = datetime.datetime.utcnow()
    with _LOCK:
        if not _KEY or _KEY['until'] < now:
            got = get_json(KEY)
            _KEY.update(key=got['token'], until=min(
                datetime.datetime.strptime(got['msft:expiry'][:19], '%Y-%m-%dT%H:%M:%S') - datetime.timedelta(minutes=8),
                now + datetime.timedelta(minutes=30)))
        return '%s?%s' % (url, _KEY['key'])


def search(area, days=365, cloud=20, until=None, limit=250):
    """Images of an area, newest first. The area is a box in degrees or a (lon, lat) point."""
    end = until or datetime.datetime.utcnow()
    best, lost = [], None
    for address, field in SEARCH:
        body = {'collections': [COLLECTION], 'limit': limit, 'query': {'eo:cloud_cover': {'lt': cloud}},
                'datetime': '%sZ/%sZ' % ((end - datetime.timedelta(days=days)).strftime('%Y-%m-%dT00:00:00'),
                                         end.strftime('%Y-%m-%dT%H:%M:%S')),
                'sortby': [{'field': field, 'direction': 'desc'}]}
        if len(area) == 2:
            body['intersects'] = {'type': 'Point', 'coordinates': [float(v) for v in area]}
        else:
            body['bbox'] = [float(v) for v in area]
        found = []
        try:
            for item in get_json(address, body).get('features', []):
                try:
                    found.append(Scene(item))
                except (KeyError, TypeError, ValueError, AttributeError):
                    continue                           # an entry without the usual files or position
        except SourceUnavailable as e:
            lost = lost or e
        if found and (not best or found[0].day > best[0].day):
            best = found
        if best and best[0].day >= (end - datetime.timedelta(days=min(LATE, days / 2))).strftime('%Y-%m-%d'):
            break
    if not best and lost:
        raise lost
    return best


class Picture(object):
    """One band of one image, read in blocks."""

    def __init__(self, url):
        self.url = url
        head = get_range(_address(url), 0, 16384)
        if head[:4] != b'II*\x00':
            raise SourceUnavailable('The satellite images are not in the expected format.')
        at = struct.unpack_from('<I', head, 4)[0]
        size, code = {1: 1, 3: 2, 4: 4}, {1: 'B', 3: 'H', 4: 'I'}
        tags = {}
        for i in range(struct.unpack_from('<H', head, at)[0]):
            tag, kind, count, value = struct.unpack_from('<HHII', head, at + 2 + 12 * i)
            if kind in size:
                n = size[kind] * count
                where = at + 2 + 12 * i + 8 if n <= 4 else value
                raw = head[where:where + n] if where + n <= len(head) else get_range(_address(url), where, n)
                tags[tag] = struct.unpack('<%d%s' % (count, code[kind]), raw)
        one = lambda k, d=None: tags.get(k, (d,))[0]
        self.width, self.height, self.tw, self.th = one(256), one(257), one(322), one(323)
        self.bits, self.predictor = one(258), one(317, 1)
        if (one(259) not in (8, 32946) or not 8 <= self.bits <= 16 or self.predictor not in (1, 2) or not self.tw
                or self.predictor == 2 and self.bits % 8):
            raise SourceUnavailable('The satellite images use an encoding this tool cannot read.')
        self.offsets, self.sizes = tags[324], tags[325]

    def read(self, r0, r1, c0, c1):
        """Pixels of a window. The part outside the image is 0."""
        out = np.zeros((r1 - r0, c1 - c0), dtype=np.uint16)
        a, b, c, d = max(r0, 0), min(r1, self.height), max(c0, 0), min(c1, self.width)
        if a >= b or c >= d:
            return out
        across = (self.width + self.tw - 1) // self.tw
        blocks = [(r, k) for r in range(a // self.th, (b - 1) // self.th + 1)
                  for k in range(c // self.tw, (d - 1) // self.tw + 1)]
        blocks = [(r, k) for r, k in blocks if self.sizes[r * across + k]]
        data = _blocks(self.url, [(r * across + k, self.offsets[r * across + k], self.sizes[r * across + k])
                                  for r, k in blocks])
        for r, k in blocks:
            cells = self._cells(zlib.decompress(data[r * across + k]))
            if self.predictor == 2:
                cells = np.cumsum(cells, axis=1, dtype=cells.dtype)
            y0, y1 = max(a, r * self.th), min(b, (r + 1) * self.th)
            x0, x1 = max(c, k * self.tw), min(d, (k + 1) * self.tw)
            out[y0 - r0:y1 - r0, x0 - c0:x1 - c0] = cells[y0 - r * self.th:y1 - r * self.th,
                                                          x0 - k * self.tw:x1 - k * self.tw]
        return out

    def _cells(self, raw):
        """The pixels of one block. The second archive packs them into 15 bits."""
        if self.bits in (8, 16):
            return np.frombuffer(raw, dtype='<u%d' % (self.bits // 8)).reshape(self.th, self.tw)
        lines = np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).reshape(self.th, -1)[:, :self.tw * self.bits]
        bits = np.zeros((self.th, self.tw, 16), dtype=np.uint8)
        bits[:, :, 16 - self.bits:] = lines.reshape(self.th, self.tw, self.bits)
        return np.packbits(bits, axis=2).view('>u2')[:, :, 0].astype(np.uint16)


_OPEN = {}


def forget():
    """Give back the memory of a run."""
    with _LOCK:
        _HELD.clear()
    _OPEN.clear()


def _picture(url):
    if url not in _OPEN:
        _OPEN[url] = Picture(url)
    return _OPEN[url]


def skies(pool, scenes, r0, r1, c0, c1):
    """`clear` for many images. One that cannot be read shows nothing. An error only when none of them can be read."""
    def one(scene):
        try:
            return clear(scene, r0, r1, c0, c1)
        except SourceUnavailable as e:
            return e
    out = list(pool.map(one, scenes))
    lost = [v for v in out if isinstance(v, SourceUnavailable)]
    if lost and len(lost) == len(out):
        raise lost[0]
    return [np.zeros((r1 // 2 - r0 // 2, c1 // 2 - c0 // 2), dtype=bool) if isinstance(v, SourceUnavailable) else v for v in out]


def clear(scene, r0, r1, c0, c1):
    """Where the image shows the ground, on the 20 m grid, for a window given in 10 m pixels."""
    return ~np.isin(_picture(scene.files['scl']).read(r0 // 2, r1 // 2, c0 // 2, c1 // 2), CLOUDY)


def read_band(scene, name, step, r0, r1, c0, c1):
    """One band on the 10 m grid. The window must start and end on even pixels."""
    values = _picture(scene.files[name]).read(r0 // step, r1 // step, c0 // step, c1 // step)
    return values.repeat(step, axis=0).repeat(step, axis=1) if step > 1 else values


def without_offset(scene, bands, usable):
    """Reflectance values without the 1000 that some files have added to them.

    The archive marks files that may have it, but most of those do not: then the darkest pixels lie well below 1000.
    """
    if not scene.offset or not usable.any() or not scene.sure and np.percentile(bands[0][usable], 1) < scene.offset:
        return bands
    return np.maximum(bands.astype(np.int32) - scene.offset, 0)
