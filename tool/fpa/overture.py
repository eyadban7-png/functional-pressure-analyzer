"""Building footprints from Overture Maps (ODbL). Finds the newest release by itself; no account or key."""
import math
import re

import numpy as np

from . import geo
from .mvt import decode_layer
from .net import SourceUnavailable, TooLarge, get_json, get_text
from .pmtiles import PMTiles

CATALOG = 'https://stac.overturemaps.org/catalog.json'
ARCHIVE = 'https://tiles.overturemaps.org/%s/buildings.pmtiles'
STORE = 'https://overturemaps-extras-us-west-2.s3.us-west-2.amazonaws.com/'          # the same files, read when the site fails
FIELDS = ('id', 'height', 'num_floors', 'class', 'subtype', 'is_underground')
MAX_TILES = 3000        # about 13,000 km2 near 25 degrees latitude
ATTRIBUTION = 'Overture Maps Foundation, OpenStreetMap contributors (ODbL 1.0)'


class Buildings(object):
    """Footprints as flat arrays.

    lon, lat      vertices; rings are open
    ring_start    first vertex of each ring, plus a final entry
    ring_owner    building index of each ring
    id, height, floors, kind   one value per building (NaN / '' when unknown)
    """

    def __init__(self, lon, lat, ring_start, ring_owner, ids, height, floors, kind, release):
        self.lon, self.lat = lon, lat
        self.ring_start, self.ring_owner = ring_start, ring_owner
        self.id, self.height, self.floors, self.kind = ids, height, floors, kind
        self.release = release

    def __len__(self):
        return len(self.id)


def latest_release():
    """The newest release and the addresses of its building archive, the best one first."""
    try:
        release = get_json(CATALOG).get('latest')
    except SourceUnavailable:
        release = None
    if not release:
        found = re.findall(r'tiles/(\d{4}-\d\d-\d\d\.\d+)/', get_text(STORE + '?list-type=2&prefix=tiles/&delimiter=/'))
        if not found:
            raise SourceUnavailable('The Overture catalogue does not name a current release.')
        release = max(found)
    urls = []
    try:
        links = get_json(CATALOG.replace('catalog.json', '%s/buildings/catalog.json' % release)).get('links', [])
        urls = [l['href'] for l in links if l.get('rel') == 'pmtiles']
    except SourceUnavailable:
        pass
    urls += [ARCHIVE % release, '%stiles/%s/buildings.pmtiles' % (STORE, release)]
    return release, sorted(set(urls), key=urls.index)


def open_archive():
    """The newest building archive that answers."""
    release, urls = latest_release()
    for url in urls:
        try:
            return release, PMTiles(url)
        except SourceUnavailable as e:
            lost = e
    raise lost


def _number(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def tiles_for(boxes, z):
    """Tiles touched by any of the (west, south, east, north) boxes, in degrees."""
    boxes = np.atleast_2d(np.asarray(boxes, dtype=np.float64))
    n = 1 << z
    x0, x1 = ((boxes[:, k] + 180) / 360 * n for k in (0, 2))
    y0, y1 = ((1 - np.arcsinh(np.tan(np.radians(boxes[:, k]))) / math.pi) / 2 * n for k in (3, 1))
    lo = np.clip(np.floor(np.column_stack([x0, y0])).astype(np.int64), 0, n - 1)
    hi = np.clip(np.floor(np.column_stack([x1, y1])).astype(np.int64), 0, n - 1)
    single = (lo == hi).all(axis=1)
    out = set(map(tuple, np.unique(lo[single], axis=0).tolist()))
    for (a, b), (c, d) in zip(lo[~single].tolist(), hi[~single].tolist()):
        out.update((x, y) for x in range(a, c + 1) for y in range(b, d + 1))
    return sorted(out)


def fetch(boxes, progress=None):
    """All buildings in the tiles that touch one box, or any box of a list, in degrees."""
    release, archive = open_archive()
    z = archive.max_zoom
    wanted = tiles_for(boxes, z)
    if len(wanted) > MAX_TILES:
        raise TooLarge('The study area is too large for one run (%d map tiles, limit %d). Run it city by city.' % (
            len(wanted), MAX_TILES))
    tiles = archive.read(wanted, z, progress)
    parts = [p for p in (_tile(raw, x, y) for (x, y), raw in sorted(tiles.items())) if p is not None]
    if not parts:
        return Buildings(np.zeros(0), np.zeros(0), np.zeros(1, np.int64), np.zeros(0, np.int64), [], np.zeros(0),
                         np.zeros(0), [], release)
    return _join(parts, z, release)


def _tile(raw, tx, ty):
    """Rings of one tile, cut to the tile so that a building on a tile edge is not counted twice."""
    layer = decode_layer(raw, 'building', FIELDS)
    if layer is None or not layer.n:
        return None
    ext = layer.extent
    first = layer.ring_start[:-1]
    lo = np.minimum.reduceat(layer.xy, first, axis=0)
    hi = np.maximum.reduceat(layer.xy, first, axis=0)
    crosses = ((lo < 0) | (hi > ext)).any(axis=1)
    cut = np.zeros(layer.n, dtype=bool)
    cut[layer.ring_feature[crosses]] = True
    keep_ring = ~cut[layer.ring_feature]
    size = np.diff(layer.ring_start)
    xy = [layer.xy[np.repeat(keep_ring, size)].astype(np.float64)]
    sizes, owners = [size[keep_ring]], [layer.ring_feature[keep_ring]]
    for r in np.flatnonzero(~keep_ring):
        a, b = layer.ring_start[r], layer.ring_start[r + 1]
        ring = geo.clip_ring([tuple(p) for p in layer.xy[a:b].tolist()], 0, 0, ext, ext)
        if ring:
            xy.append(np.array(ring, dtype=np.float64))
            sizes.append(np.array([len(ring)]))
            owners.append(layer.ring_feature[r:r + 1])
    xy = np.vstack(xy)
    if not len(xy):
        return None
    xy = (xy + (tx * ext, ty * ext)) / ext
    return xy, np.concatenate(sizes), np.concatenate(owners), layer.attr, cut, layer.n


def _join(parts, z, release):
    """Merge tiles; pieces of one building found in several tiles share one building record."""
    index, ids, height, floors, kind, hidden = {}, [], [], [], [], []
    all_xy, all_size, all_owner = [], [], []
    for xy, size, owner, attr, cut, n in parts:
        number = np.empty(n, dtype=np.int64)
        for i in range(n):
            key = attr['id'][i]
            known = index.get(key) if key is not None and cut[i] else None
            if known is None:
                known = len(ids)
                if key is not None and cut[i]:
                    index[key] = known
                ids.append(key or '')
                height.append(_number(attr['height'][i]))
                floors.append(_number(attr['num_floors'][i]))
                kind.append(attr['class'][i] or attr['subtype'][i] or '')
                hidden.append(attr['is_underground'][i] is True)
            number[i] = known
        all_xy.append(xy)
        all_size.append(size)
        all_owner.append(number[owner])
    xy = np.vstack(all_xy) / (1 << z)
    size, owner = np.concatenate(all_size), np.concatenate(all_owner)
    # Drop underground structures and records left without geometry, then group the rings by building.
    visible = ~np.array(hidden, dtype=bool)
    has_ring = np.zeros(len(ids), dtype=bool)
    has_ring[owner] = True
    use = visible & has_ring
    new = np.cumsum(use) - 1
    ring_ok = use[owner]
    xy = xy[np.repeat(ring_ok, size)]
    size, owner = size[ring_ok], new[owner[ring_ok]]
    order = np.argsort(owner, kind='stable')
    start = np.r_[0, np.cumsum(size)]
    size = size[order]
    new_start = np.r_[0, np.cumsum(size)]
    take = np.repeat(start[order] - new_start[:-1], size) + np.arange(len(xy))
    lon, lat = geo.mercator_unit_to_lonlat(xy[take, 0], xy[take, 1])
    w = np.flatnonzero(use)
    return Buildings(lon, lat, new_start, owner[order], [ids[i] for i in w], np.array(height)[w],
                     np.array(floors)[w], [kind[i] for i in w], release)
