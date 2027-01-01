"""Buildings of the world from Overture Maps (ODbL). Finds the newest release by itself; no account or key.

The original files are read first: whole outlines, who drew each one and when, and the heights of the parts of a building.
When they cannot be read, the copy that Overture makes for display on maps is read instead.
"""
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import geo
from .mvt import decode_layer
from .net import SourceUnavailable, TooLarge, get_json, get_text
from .parquet import ParquetFile
from .pmtiles import PMTiles
from .shapes import Polygons

CATALOG = 'https://stac.overturemaps.org/catalog.json'
FILES = 'https://stac.overturemaps.org/%s/buildings/%s/collection.json'
ARCHIVE = 'https://tiles.overturemaps.org/%s/buildings.pmtiles'
STORE = 'https://overturemaps-extras-us-west-2.s3.us-west-2.amazonaws.com/'          # the same files, read when the site fails
MAX_TILES = 3000        # about 13,000 km2 near 25 degrees latitude
MOST = 3000000          # buildings of one run
ATTRIBUTION = 'Overture Maps Foundation, OpenStreetMap contributors (ODbL 1.0)'
MACHINE = ('microsoft', 'google', 'open buildings', 'east asian', 'ml ')         # sources whose outlines a computer drew
SOURCES = 'sources.list.element.'
BOX = 'bbox.xmin', 'bbox.ymin', 'bbox.xmax', 'bbox.ymax'
COLUMNS = ('id', 'geometry', 'height', 'num_floors', 'class', 'subtype', 'is_underground', 'has_parts', SOURCES + 'property',
           SOURCES + 'dataset', SOURCES + 'update_time') + BOX
PART_COLUMNS = ('building_id', 'geometry', 'height', 'num_floors', 'min_height', 'is_underground') + BOX
TILE_FIELDS = ('id', 'height', 'num_floors', 'class', 'subtype', 'is_underground', 'has_parts', '@geometry_source', 'sources')
PART_FIELDS = ('building_id', 'height', 'num_floors', 'min_height', 'is_underground')


class Buildings(object):
    """Outlines in longitude and latitude, and one value per building of everything else (NaN or '' when not known).

    machine   True where a computer drew the outline from a picture, False where a person or a city did
    day       when the outline last changed, as 2026-10-26
    mean      height that gives the volume of the building, from the heights of its parts (a tower on a low base)
    doubt     True where the computer was not sure: such an outline counts only where the images show a roof
    within    number of the outline by people that holds this one, or -1. People may have drawn the wall of a site as one
              building; such a pair waits for the images, and only one of the two is used (see draw.sites)
    """

    def __init__(self, shapes, ids, height, floors, kind, source, day, release, original):
        self.shapes, self.id, self.height, self.floors, self.kind = shapes, ids, height, floors, kind
        self.source, self.day, self.release, self.original = source, day, release, original
        names = {s: any(m in s.lower() + ' ' for m in MACHINE) for s in set(source.tolist())}
        self.machine = np.array([names[s] for s in source.tolist()], dtype=bool)
        self.mean, self.doubt = np.full(len(ids), np.nan), np.zeros(len(ids), dtype=bool)
        self.within = np.full(len(ids), -1)

    def __len__(self):
        return len(self.id)

    def select(self, keep):
        out = Buildings(self.shapes.select(keep), *(v[keep] for v in (self.id, self.height, self.floors, self.kind, self.source,
                                                                     self.day)), release=self.release, original=self.original)
        out.mean, out.doubt = self.mean[keep], self.doubt[keep]
        place = np.where(keep, np.cumsum(keep) - 1, -1)
        out.within = np.where(self.within >= 0, place[self.within], -1)[keep]
        return out


def join(a, b):
    """Two sets of buildings, one after the other. The release is that of the first."""
    both = lambda name: np.concatenate([getattr(a, name), getattr(b, name)])
    out = Buildings(Polygons.join([a.shapes, b.shapes]), *(both(k) for k in ('id', 'height', 'floors', 'kind', 'source', 'day')),
                    release=a.release, original=a.original)
    out.mean, out.doubt = both('mean'), both('doubt')
    out.within = np.r_[a.within, np.where(b.within >= 0, b.within + len(a), -1)]
    return out


def latest_release():
    """The newest release and the addresses of its copy for display, the best one first."""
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


def fetch(boxes, progress=lambda share: None):
    """All buildings that touch one box, or any box of a list, as west, south, east, north in degrees."""
    boxes = np.atleast_2d(np.asarray(boxes, dtype=np.float64))
    release, urls = latest_release()
    try:
        return _from_files(release, boxes, progress)
    except SourceUnavailable as e:
        why = e
    except (KeyError, IndexError, ValueError, TypeError) as e:          # the files have a new form
        why = SourceUnavailable('The building files have a new form (%s).' % type(e).__name__)
    for url in urls:
        try:
            return _from_tiles(release, PMTiles(url), boxes, progress)
        except SourceUnavailable as e:
            why = e
    raise why


# ---------------------------------------------------------------- the original files

def _touch(boxes, west, south, east, north):
    """Which boxes touch a box."""
    return (boxes[:, 0] <= east) & (boxes[:, 2] >= west) & (boxes[:, 1] <= north) & (boxes[:, 3] >= south)


def _files(release, kind, whole):
    """Addresses and sizes of the files that touch the box `whole`."""
    about = get_json(FILES % (release, kind))
    items = [l['href'] for l in about['links'] if l.get('rel') == 'item']
    boxes = about['extent']['spatial']['bbox'][1:]
    if len(boxes) == len(items):
        items = [i for i, b in zip(items, boxes) if _touch(np.array([b], dtype=float), *whole)[0]]
    out = []
    with ThreadPoolExecutor(16) as pool:
        for item in pool.map(get_json, items):
            if not _touch(np.array([item['bbox']], dtype=float), *whole)[0]:
                continue
            assets = [a for a in item['assets'].values() if a['href'].startswith('https') and a['href'].endswith('.parquet')]
            assets.sort(key=lambda a: 'amazonaws' not in a['href'])
            out.append((assets[0]['href'], assets[0]['file:size']))
    return out


def _parts(release, kind, boxes):
    """Every file with the parts of it that hold buildings near the boxes."""
    whole = tuple(boxes[:, :2].min(axis=0)) + tuple(boxes[:, 2:].max(axis=0))
    names = _files(release, kind, whole)
    out = []
    with ThreadPoolExecutor(4) as pool:
        for f in pool.map(lambda u: ParquetFile(*u), names):
            hit = []
            for k in range(len(f.parts)):
                spans = [f.span(k, n) for n in BOX]
                if None in spans or _touch(boxes, spans[0][0], spans[1][0], spans[2][1], spans[3][1]).any():
                    hit.append(k)
            if hit:
                out.append((f, hit))
    if not names:
        raise SourceUnavailable('The Overture catalogue has no building file for this place.')
    return out, whole


def _from_files(release, boxes, progress):
    todo, whole = _parts(release, 'building', boxes)
    count = sum(f.parts[k][0] for f, hit in todo for k in hit)
    if count > 4 * MOST:
        raise TooLarge('The study area is too large for one run. Run it city by city.')
    found, total, done = [], sum(len(hit) for _, hit in todo), 0
    for f, hit in todo:
        for a in range(0, len(hit), 4):
            for part in f.read(hit[a:a + 4], COLUMNS):
                found.append(_rows(part, whole))
            done += len(hit[a:a + 4])
            progress(0.9 * done / total)
    shapes = [w for part in found for w in part[0]]
    if len(shapes) > MOST:
        raise TooLarge('The study area has too many buildings for one run (%s). Run it city by city.' % format(len(shapes), ','))
    ids, height, floors, kind, source, day, parted = (np.concatenate([p[k] for p in found]) if found else np.zeros(0)
                                                      for k in range(1, 8))
    out = Buildings(Polygons.from_wkb(shapes), ids, height, floors, kind, source, day, release, True)
    parted = parted.astype(bool)
    if parted.any():
        try:
            _add_parts(out, parted, release, whole)
        except (SourceUnavailable, KeyError, IndexError, ValueError, TypeError):
            pass                                                # heights of parts are welcome, not needed
    progress(1)
    return out


def _text(column, rows):
    out = np.full(rows, '', dtype=object)
    if column is not None:
        known = {v: v.decode('utf-8', 'replace') for v in set(column.values.tolist())}
        out[column.row] = [known[v] for v in column.values.tolist()]
    return out


def _rows(part, whole):
    """The buildings of one part of a file that lie in the box `whole` and above the ground."""
    n = part['id'].rows
    box = np.column_stack([part[k].full(np.nan) for k in BOX])
    hidden = part['is_underground'].full(False) if 'is_underground' in part else np.zeros(n, bool)
    take = np.flatnonzero(_touch(box, *whole) & ~hidden.astype(bool))
    kind = _text(part.get('class'), n)
    kind = np.where(kind == '', _text(part.get('subtype'), n), kind)
    # A building can name several sources. The one without a property is that of the outline.
    source, day = np.full(n, '', dtype=object), np.full(n, '', dtype=object)
    names, what, when = (part.get(SOURCES + k) for k in ('dataset', 'property', 'update_time'))
    if names is not None:
        own = np.ones(len(names.values), dtype=bool)
        if what is not None and len(what.values) == len(names.values):
            own = np.array([v == b'' for v in what.values.tolist()], dtype=bool)
        row, first = np.unique(names.row[own], return_index=True)
        source[row] = [v.decode('utf-8', 'replace') for v in names.values[own][first].tolist()]
    if when is not None:
        for r, v in zip(when.row.tolist(), when.values.tolist()):
            day[r] = max(day[r], v[:10].decode('ascii', 'replace'))
    shapes = part['geometry'].full(None)[take].tolist()
    return (shapes, _text(part['id'], n)[take], part['height'].full(np.nan)[take].astype(float),
            part['num_floors'].full(np.nan)[take].astype(float), kind[take], source[take], day[take],
            part['has_parts'].full(False)[take] if 'has_parts' in part else np.zeros(len(take), bool))


def _add_parts(out, parted, release, whole):
    index = {i: k for k, i in enumerate(out.id.tolist()) if parted[k]}
    box = np.array([whole])
    todo, _ = _parts(release, 'building_part', box)
    found = []
    for f, hit in todo:
        for a in range(0, len(hit), 4):
            for part in f.read(hit[a:a + 4], PART_COLUMNS):
                n = part['building_id'].rows
                home = [index.get(v, -1) for v in _text(part['building_id'], n).tolist()]
                hidden = part['is_underground'].full(False) if 'is_underground' in part else np.zeros(n, bool)
                take = np.flatnonzero((np.array(home) >= 0) & ~hidden.astype(bool))
                found.append((np.array(home)[take], part['geometry'].full(None)[take].tolist()) + tuple(
                    part[k].full(np.nan)[take].astype(float) for k in ('height', 'num_floors', 'min_height')))
    if found:
        home, height, floors, base = (np.concatenate([p[k] for p in found]) for k in (0, 2, 3, 4))
        shapes = Polygons.from_wkb([w for p in found for w in p[1]])
        add_parts(out, home, shapes, height, floors, base)


def add_parts(out, home, shapes, height, floors, base):
    """Heights from the parts of the buildings `home`: the top of the highest, and the mean over the whole outline."""
    if not len(home):
        return
    degree = 111320.0
    flat = Polygons(shapes.xy * (degree * math.cos(math.radians(float(np.median(shapes.xy[:, 1])))), degree), shapes.ring_start,
                    shapes.owner, shapes.n)
    own = Polygons(out.shapes.xy * (degree * math.cos(math.radians(float(np.median(shapes.xy[:, 1])))), degree),
                   out.shapes.ring_start, out.shapes.owner, out.shapes.n)
    top = np.where(height > 0, height, np.where(floors > 0, floors * 3.5, np.nan))
    base = np.where(base > 0, base, 0)
    ok = np.isfinite(top) & (top > base)
    n = len(out)
    highest = np.zeros(n)
    np.maximum.at(highest, home[ok], top[ok])
    volume = np.bincount(home[ok], weights=(flat.area * (top - base))[ok], minlength=n)
    ground = np.bincount(home[ok], weights=(flat.area * (base < 3))[ok], minlength=n)
    known = highest > 0
    with np.errstate(divide='ignore', invalid='ignore'):
        full = known & (ground > 0.6 * own.area)
        out.mean = np.where(full, np.minimum(volume / own.area, highest), np.nan)
    out.height = np.where(known & ~(out.height >= highest), highest, out.height)


# ---------------------------------------------------------------- the copy for display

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


def _from_tiles(release, archive, boxes, progress):
    z = archive.max_zoom
    wanted = tiles_for(boxes, z)
    if len(wanted) > MAX_TILES:
        raise TooLarge('The study area is too large for one run (%d map tiles, limit %d). Run it city by city.' % (
            len(wanted), MAX_TILES))
    tiles = archive.read(wanted, z, lambda k, n, _: progress(0.9 * k / float(n)))
    best, extra = {}, []
    for (x, y), raw in sorted(tiles.items()):
        _tile(raw, x, y, z, best)
        extra += _tile_parts(raw, x, y, z)
    rows = list(best.values())
    shapes = Polygons.from_rings(*_stack([r[0] for r in rows]), n=len(rows))
    column = lambda k, kind: np.array([r[k] for r in rows], dtype=kind)
    out = Buildings(shapes, column(1, object), column(2, float), column(3, float), column(4, object), column(5, object),
                    column(6, object), release, False)
    index = {i: k for k, i in enumerate(out.id.tolist())}
    extra = [e for e in extra if e[0] in index]
    if extra:
        add_parts(out, np.array([index[e[0]] for e in extra]), Polygons.from_rings(*_stack([e[1] for e in extra]), n=len(extra)),
                  *(np.array([e[k] for e in extra], dtype=float) for k in (2, 3, 4)))
    progress(1)
    return out


def _stack(shapes):
    """Flat arrays from [[(ring, hole), ...], ...]"""
    xy = [r for s in shapes for r, _ in s]
    return (np.vstack(xy) if xy else np.zeros((0, 2)), np.r_[0, np.cumsum([len(r) for r in xy])].astype(np.int64),
            np.array([i for i, s in enumerate(shapes) for _ in s], dtype=np.int64),
            np.array([h for s in shapes for _, h in s], dtype=bool))


def _rings_of(layer, tx, ty, z):
    """Rings of every feature of a tile in degrees, and how far each feature reaches: complete ones stay off the rim."""
    size = 1.0 / (layer.extent * (1 << z))
    lon, lat = geo.mercator_unit_to_lonlat((layer.xy[:, 0] + tx * layer.extent) * size, (layer.xy[:, 1] + ty * layer.extent) * size)
    place = np.column_stack([lon, lat])
    first = layer.ring_start[:-1]
    area = geo.ring_measures(layer.xy.astype(np.float64), layer.ring_start)[0]
    lo, hi = np.minimum.reduceat(layer.xy, first, axis=0).min(axis=1), np.maximum.reduceat(layer.xy, first, axis=0).max(axis=1)
    rim = -int(layer.xy.min()) if layer.xy.min() < 0 else 0
    cut = np.zeros(layer.n, dtype=bool)
    cut[layer.ring_feature[(lo <= -rim) | (hi >= layer.extent + rim)]] = rim > 0
    out = [[] for _ in range(layer.n)]
    for r, f in enumerate(layer.ring_feature.tolist()):
        # In a tile the y axis points down, so an outline has a positive area there and a hole a negative one.
        out[f].append((place[layer.ring_start[r]:layer.ring_start[r + 1]], bool(area[r] < 0)))
    return out, cut, np.bincount(layer.ring_feature, weights=np.abs(area), minlength=layer.n)


def _tile(raw, tx, ty, z, best):
    """Adds the buildings of one tile. Of a building in several tiles the tile that has all of it, or most of it, counts."""
    layer = decode_layer(raw, 'building', TILE_FIELDS)
    if layer is None or not layer.n:
        return
    shapes, cut, area = _rings_of(layer, tx, ty, z)
    a = layer.attr
    for i, rings in enumerate(shapes):
        if not rings or a['is_underground'][i] is True:
            continue
        key = a['id'][i] or (tx, ty, i)
        score = (not cut[i], area[i])
        if key in best and best[key][7] >= score:
            continue
        day = ''
        try:
            day = max((s.get('update_time') or '')[:10] for s in json.loads(a['sources'][i] or '[]') if not s.get('property'))
        except (ValueError, TypeError, AttributeError):
            pass
        best[key] = (rings, a['id'][i] or '', _number(a['height'][i]), _number(a['num_floors'][i]),
                     a['class'][i] or a['subtype'][i] or '', a['@geometry_source'][i] or '', day, score)


def _tile_parts(raw, tx, ty, z):
    layer = decode_layer(raw, 'building_part', PART_FIELDS)
    if layer is None or not layer.n:
        return []
    shapes, cut, _ = _rings_of(layer, tx, ty, z)
    a = layer.attr
    lo = np.minimum.reduceat(layer.xy, layer.ring_start[:-1], axis=0)
    first = np.full(layer.n, True)
    np.logical_and.at(first, layer.ring_feature, ((lo >= 0) & (lo < layer.extent)).all(axis=1))     # each part once, in one tile
    return [(a['building_id'][i], rings, _number(a['height'][i]), _number(a['num_floors'][i]), _number(a['min_height'][i]))
            for i, rings in enumerate(shapes) if rings and first[i] and a['is_underground'][i] is not True]
