"""A second building map: outlines that Google and Microsoft drew from aerial pictures, joined by VIDA for Source Cooperative.

The newest map of Overture leaves many of these outlines out, in some cities whole neighbourhoods. This collection has them,
but it does not change any more. So it only fills places where the newest map shows nothing, and the images check it.
"""
import numpy as np

from . import geo
from .mvt import decode_layer
from .net import SourceUnavailable, TooLarge
from .overture import Buildings, join, tiles_for
from .pmtiles import PMTiles
from .shapes import Polygons, covered, shared

PATH = 'vida/google-microsoft-osm-open-buildings/pmtiles/goog_msft_osm.pmtiles'
URLS = 'https://data.source.coop/' + PATH, 'https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/' + PATH
LAYER = 'goog_msft_osm_building_footprints'
NAMES = {'google': 'Google Open Buildings', 'microsoft': 'Microsoft ML Buildings'}      # outlines by people are newer in Overture
ATTRIBUTION = 'Google Open Buildings and Microsoft, joined by VIDA (ODbL)'
DAY = '2024-05-28'
MAX_TILES = 12000
SURE = 0.65, 0.70           # Google gives outlines from the first value on; below the second only the images can tell
UNDER = 0.25                # part of an outline under those of the newest map from which it is the same building
BESIDE = 0.10               # the same for outlines by people: what is left over is hardly ever a building of its own
INSTEAD = 0.30              # an outline by Microsoft gives way to those by Google that cover this part of it
SITE = 1500.0, 0.10, 0.60   # an outline by people from this size (m2), with this part of it under the second map, can be a site
YARD = 8000.0               # from this size (m2) also with a smaller part of it under the second map
INSIDE = 0.60, 40.0         # part of an outline that lies in such a site, and its size (m2), from which it is a building there


class Outlines(object):
    """Outlines in longitude and latitude. A building at the edge of a tile can be there in several parts with one number.

    google   drawn by Google, not by Microsoft
    doubt    Google was not sure that this is a building
    """

    def __init__(self, shapes, number, google, doubt=None):
        self.shapes, self.number, self.google = shapes, number, google
        self.doubt = np.zeros(len(number), dtype=bool) if doubt is None else doubt

    def select(self, keep):
        return Outlines(self.shapes.select(keep), self.number[keep], self.google[keep], self.doubt[keep])


def fetch(boxes, progress=lambda share: None):
    """All outlines near the boxes, given as west, south, east, north in degrees."""
    why = None
    for url in URLS:
        try:
            archive = PMTiles(url)
            z = archive.max_zoom
            wanted = tiles_for(boxes, z)
            if len(wanted) > MAX_TILES:
                raise TooLarge('The area is too large for the second building map.')
            tiles = archive.read(wanted, z, lambda k, n, _: progress(k / float(n)))
            break
        except SourceUnavailable as e:
            why = e
    else:
        raise why
    xy, size, owner, hole, key, google, doubt, whole, count = [], [], [], [], [], [], [], [], 0
    for (x, y), raw in sorted(tiles.items()):
        layer = decode_layer(raw, LAYER, ('bf_source', 'confidence', 'area_in_meters', 'geohash'))
        if layer is None or not layer.n:
            continue
        a, first = layer.attr, np.unique(layer.ring_feature, return_index=True)[1]
        low = np.minimum.reduceat(np.minimum.reduceat(layer.xy, layer.ring_start[:-1], axis=0), first, axis=0).min(axis=1)
        high = np.maximum.reduceat(np.maximum.reduceat(layer.xy, layer.ring_start[:-1], axis=0), first, axis=0).max(axis=1)
        rim = max(-int(layer.xy.min()), 0)
        take = np.array([s in NAMES and (c is None or c >= SURE[0]) for s, c in zip(a['bf_source'], a['confidence'])], dtype=bool)
        ring = take[layer.ring_feature]
        n = np.diff(layer.ring_start)
        scale = 1.0 / (layer.extent * (1 << z))
        xy.append((layer.xy[np.repeat(ring, n)] + np.array([x, y], dtype=np.float64) * layer.extent) * scale)
        size.append(n[ring])
        owner.append((np.cumsum(take) - 1)[layer.ring_feature[ring]] + count)
        hole.append(geo.ring_measures(layer.xy.astype(np.float64), layer.ring_start)[0][ring] < 0)      # the y axis points down
        rows = np.flatnonzero(take).tolist()
        key += [(a['geohash'][i], a['area_in_meters'][i], a['bf_source'][i]) for i in rows]
        google += [a['bf_source'][i] == 'google' for i in rows]
        doubt += [a['confidence'][i] is not None and a['confidence'][i] < SURE[1] for i in rows]
        whole.append(((low > -rim) & (high < layer.extent + rim))[take])
        count += len(rows)
    if not count:
        return Outlines(Polygons.empty(), np.zeros(0, np.int64), np.zeros(0, bool))
    xy, whole = np.vstack(xy), np.concatenate(whole)
    shapes = Polygons.from_rings(np.column_stack(geo.mercator_unit_to_lonlat(xy[:, 0], xy[:, 1])), np.r_[0, np.cumsum(
        np.concatenate(size))].astype(np.int64), np.concatenate(owner), np.concatenate(hole), count)
    index = {}
    number = np.array([index.setdefault(k, len(index)) for k in key], dtype=np.int64)
    # Of a building in several tiles one whole copy is enough. Where no tile has it whole, its parts are joined later.
    order = np.lexsort((np.arange(count), ~whole, number))
    first = np.r_[True, number[order][1:] != number[order][:-1]]
    keep = np.zeros(count, dtype=bool)
    keep[order[first]] = True
    keep |= ~whole & ~np.isin(number, number[whole])
    return Outlines(shapes, number, np.array(google, dtype=bool), np.array(doubt, dtype=bool)).select(keep)


def _holders(newest, more):
    """For every outline of the second map the outline by people that can be the wall around it, or -1.

    People sometimes draw a whole site with its wall as one building. The second map then shows the buildings inside. Where
    people also gave a height, they did mean a building.
    """
    out = np.full(more.shapes.n, -1)
    people = np.flatnonzero(~newest.machine & ~(newest.height > 0) & ~(newest.floors > 0) & (newest.shapes.area >= SITE[0]))
    if len(people):
        some = np.zeros(newest.shapes.n, dtype=bool)
        some[people] = True
        a, b, part = shared(more.shapes, newest.shapes.select(some))
        area = more.shapes.area
        full = np.bincount(b, weights=part * area[a], minlength=len(people)) / newest.shapes.area[people]
        least = np.where(newest.shapes.area[people] >= YARD, 0, SITE[1])
        inside = (part >= INSIDE[0]) & (area[a] >= INSIDE[1]) & ~more.doubt[a] & (full[b] >= least[b]) & (full[b] < SITE[2])
        out[a[inside]] = people[b[inside]]
    return out


def fill(newest, more, joined):
    """The newest map with the outlines of the second one where it shows nothing. Both in the working coordinate system.

    `joined(shapes, number)` joins the parts that share a number. Google's outlines go before those of Microsoft, but not those
    that Google was not sure of. Outlines inside a possible site come along as well, with the number of the site.
    """
    holder = np.full(more.shapes.n, -1)
    if newest is None:
        have = Polygons.empty()
    else:
        have = newest.shapes
        human = have.select(~newest.machine | np.array(['google' in s.lower() for s in newest.source.tolist()], dtype=bool))
        g = more.google & ~more.doubt & (covered(more.shapes, human) < UNDER)
        weak = newest.machine & np.isnan(newest.height) & np.array(['microsoft' in s.lower() for s in newest.source.tolist()], dtype=bool)
        weak[weak] = covered(have.select(weak), more.shapes.select(g)) > INSTEAD
        newest = newest.select(~weak)
        have = newest.shapes
        holder = _holders(newest, more)
        some = g | ~more.google | more.doubt | (holder >= 0)
        more, holder = more.select(some), holder[some]
    google = more.google & ~more.doubt
    good = covered(more.shapes, have) < UNDER
    if newest is not None:
        good &= covered(more.shapes, have.select(~newest.machine)) < BESIDE
        good |= holder >= 0
    rest = ~more.google & good
    good[rest] = covered(more.shapes.select(rest), more.shapes.select(google)) < UNDER
    rest = more.doubt & good
    good[rest] = covered(more.shapes.select(rest), more.shapes.select(good & ~more.doubt)) < UNDER
    more, holder = more.select(good), holder[good]
    shapes, first = joined(more.shapes, more.number)
    n, google, doubt, holder = shapes.n, more.google[first], more.doubt[first], holder[first]
    source = np.where(google, NAMES['google'], NAMES['microsoft']).astype(object)
    nothing = np.full(n, np.nan)
    extra = Buildings(shapes, np.full(n, '', dtype=object), nothing, nothing.copy(), np.full(n, '', dtype=object), source,
                      np.full(n, DAY, dtype=object), newest.release if newest is not None else None, False)
    extra.doubt = doubt
    if newest is None:
        return extra, n
    out = join(newest, extra)
    out.within[len(newest):] = holder
    return out, int((holder < 0).sum())
