"""All buildings of the study area with what is known of their heights: drawn by the tool, or from the layer of the user."""
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from . import draw, geo, inputs, model, more, overture, scan
from .net import SourceUnavailable, TooLarge
from .shapes import Polygons

GAP = 0.05, 250.0, 2500.0       # a gap in the land up to twice as wide belongs to the area: part of its size, least and most metres
HOLE = 100.0            # km2: and so does a hole up to this size
MISSING = 0.05          # part of the buildings that stand in gaps of the land from which a layer leaves out whole neighbourhoods.
EDGE = 0.25, 10000.0    # Those at its edge then belong to the area too: up to this part of its size from the land, and most metres,
NEXT = 200.0            # with less than this many metres from one building to the next, the usual rule for where a town ends
FETCH = 1000.0          # metres, size of the squares in which the building map is read
FEW = 0.01              # the images are not read for less than this part of the user's buildings without a height
# Things on the building map in which nobody works
NO_JOBS = {'roof', 'carport', 'garage', 'garages', 'shed', 'greenhouse', 'parking', 'silo', 'storage_tank', 'static_caravan',
           'bunker', 'hut', 'ruins', 'service'}
TOWER = 25.0, 1500.0    # a tall building fills its outline up to this height (m), its floors above have this size at most (m2)


class City(object):
    """Buildings as shapes, with one value for each of everything else (NaN where nothing is known).

    height, floors   recorded on the map or in the layer of the user
    part             how much of the full height the building has on average, for a tower on a low base
    seen             what the satellite images show of the buildings, or None
    empty            True where nobody works in the building by its kind
    """

    def __init__(self, shapes, ids, source, height, floors, part=None, empty=None):
        self.shapes, self.id, self.source, self.height, self.floors = shapes, ids, source, height, floors
        self.part = np.ones(shapes.n) if part is None else part
        self.empty = np.zeros(shapes.n, dtype=bool) if empty is None else empty
        self.seen, self.release, self.survey = None, None, None
        self.second = False                     # some come from the second building map
        self.gone = self.grown = self.lower = 0

    def mean_floors(self):
        """The recorded floors as a mean over the whole outline: at least one."""
        return np.where(self.floors > 0, np.maximum(self.floors * self.part, np.minimum(self.floors, 1)), np.nan)

    def recorded(self):
        """The recorded height in metres, from the floors where only these are known."""
        return np.where(self.height > 0, self.height, np.where(self.floors > 0, self.floors * model.USUAL_FLOOR, np.nan))


class Area(object):
    """The land and the gaps in it, as cells. It can grow by the neighbourhoods at its edge."""

    def __init__(self, land, most=4e6):
        box = land.boxes()
        (x0, y0), (x1, y1) = np.nanmin(box[:, :2], axis=0) - GAP[2], np.nanmax(box[:, 2:], axis=0) + GAP[2]
        self.grid = model.Grid.around(x0, y0, x1, y1, max(25.0, np.sqrt((x1 - x0) * (y1 - y0) / most)))
        on = self.grid.cover(land.xy, land.ring_start, land.owner)
        r, c, _ = self.grid.locate(land.xy[:, 0], land.xy[:, 1])
        on[r, c] = True                                         # land too narrow to hold the centre of a cell
        size = 2 * int(np.clip(GAP[0] * np.sqrt(on.sum()) * self.grid.cell, *GAP[1:]) / self.grid.cell) + 1
        closed = on.astype(np.uint8)
        for work in (ndimage.maximum_filter1d, ndimage.minimum_filter1d):
            for axis in (0, 1):
                closed = work(closed, size, axis=axis)
        closed = closed.astype(bool) | on
        holes, n = ndimage.label(~closed)
        if n:
            edge = np.unique(np.r_[holes[0], holes[-1], holes[:, 0], holes[:, -1]])
            small = np.bincount(holes.ravel(), minlength=n + 1) * self.grid.cell ** 2 <= HOLE * 1e6
            small[np.r_[0, edge]] = False
            closed |= small[holes]
        self.land, self.cells = on, closed
        self._next = 2 * int(round(NEXT / 2 / self.grid.cell)) + 1

    def holds(self, shapes, cells=None):
        """Shapes that have a corner in the area, or in other cells."""
        cells = self.cells if cells is None else cells
        r, c, ok = self.grid.locate(shapes.xy[:, 0], shapes.xy[:, 1])
        ok[ok] = cells[r[ok], c[ok]]
        return np.bincount(shapes.corners(), weights=ok, minlength=shapes.n) > 0

    def around(self, shapes):
        """The cells around the area in which the city can go on, for a layer that leaves out whole neighbourhoods. Else None.

        `shapes` are the buildings of the area. They tell: in a layer of the whole city hardly any of them stands on no land.
        """
        r, c, ok = self.grid.locate(shapes.x, shapes.y)
        near = ndimage.maximum_filter(self.land, 3)
        if not ok.any() or np.mean(near[r[ok], c[ok]]) > 1 - MISSING:
            return None
        rows = np.flatnonzero(self.land.any(axis=1))
        first, last = self.land[rows].argmax(axis=1), self.land.shape[1] - 1 - self.land[rows, ::-1].argmax(axis=1)
        corners = np.vstack([np.column_stack([x, rows + y]) for x in (first - 0.5, last + 0.5) for y in (-0.5, 0.5)])
        inside = np.ones(self.cells.shape, dtype=bool)
        x, y = np.arange(inside.shape[1])[None, :], np.arange(inside.shape[0])[:, None]
        for a, b, d in ConvexHull(corners).equations:
            inside &= a * x + b * y + d <= 1e-9
        reach = min(EDGE[0] * np.sqrt(self.land.sum()) * self.grid.cell, EDGE[1])
        inside &= ndimage.distance_transform_edt(~self.land) * self.grid.cell <= reach
        inside = ndimage.binary_opening(inside & ~self.cells, np.ones((self._next, self._next)))       # no narrow strips
        return inside if inside.any() else None

    def grow(self, shapes, around):
        """Take in the neighbourhoods in these cells that touch the area. Tells which shapes the area holds then."""
        r, c, ok = self.grid.locate(shapes.x, shapes.y)
        town = np.zeros(self.cells.shape, dtype=bool)
        town[r[ok], c[ok]] = True
        town = ndimage.maximum_filter(town, self._next) & around
        part, _ = ndimage.label(town | self.cells, np.ones((3, 3)))
        self.cells = self.cells | town & np.isin(part, np.unique(part[self.cells]))
        return self.holds(shapes)

    def boxes(self, epsg, cells=None):
        """The area, or other cells, as boxes of west, south, east, north in degrees."""
        g, k = self.grid, max(int(FETCH // self.grid.cell), 1)
        r, c = np.nonzero(self.cells if cells is None else cells)
        blocks = np.unique(np.column_stack([r // k, c // k]), axis=0)
        first = np.r_[True, (np.diff(blocks[:, 0]) != 0) | (np.diff(blocks[:, 1]) != 1)]       # side by side: one box
        last = np.r_[first[1:], True]
        west, east = g.west + blocks[first, 1] * k * g.cell, g.west + (blocks[last, 1] + 1) * k * g.cell
        north = g.north - blocks[first, 0] * k * g.cell
        south = north - k * g.cell
        lon, lat = geo.utm_to_lonlat(np.column_stack([west, east, west, east]), np.column_stack([south, south, north, north]), epsg)
        return np.column_stack([lon.min(1), lat.min(1), lon.max(1), lat.max(1)])


def number(n, one, many):
    return '1 ' + one if n == 1 else '%s %s' % (format(int(n), ','), many)


def _flat(shapes, epsg):
    return Polygons(np.column_stack(geo.lonlat_to_utm(shapes.xy[:, 0], shapes.xy[:, 1], epsg)), shapes.ring_start, shapes.owner,
                    shapes.n)


def read_map(area, epsg, images, bench, say, progress):
    """The newest open building map of the area, filled up from a second one. None when neither can be read now."""
    try:
        maps = _both_maps(area.boxes(epsg), area.holds, epsg, images, bench, say, lambda share: progress(0.8 * share))
    except TooLarge as e:
        raise inputs.ToolError(str(e))
    around = area.around(maps.shapes) if maps is not None else None
    if around is not None:
        rest = lambda shapes: area.holds(shapes, around) & ~area.holds(shapes)
        try:
            edge = _both_maps(area.boxes(epsg, around), rest, epsg, False, bench, lambda text: None, lambda share: progress(0.8 + 0.2 * share))
            edge = edge.select(area.grow(edge.shapes, around))
            if len(edge):
                maps = overture.join(maps, edge)
                say('Your layer leaves out whole neighbourhoods. The tool added those at its edge: %s.' %
                    number(len(edge), 'building', 'buildings'))
        except (SourceUnavailable, TooLarge):
            pass
    progress(1)
    return maps


def _both_maps(boxes, wanted, epsg, images, bench, say, progress):
    newest, why = None, None
    try:
        newest = overture.fetch(boxes, lambda share: progress(0.6 * share))
        newest.shapes = _flat(newest.shapes, epsg)
        newest = newest.select(wanted(newest.shapes))
        say('The building map of %s has %s here.' % (scan.date_text(newest.release[:10]),
                                                     number(len(newest), 'building', 'buildings')))
    except SourceUnavailable as e:
        why = e
        say('The building map cannot be read now (%s).' % str(e).rstrip('.'))
    try:
        extra = more.fetch(boxes, lambda share: progress(0.6 + 0.3 * share))
        extra.shapes = _flat(extra.shapes, epsg)
        newest, n = more.fill(newest, extra.select(wanted(extra.shapes)), bench.joined)
        say('A second map adds %s.' % number(n, 'building', 'buildings') if why is None else
            'The tool uses a second map with %s instead.' % number(n, 'building', 'buildings'))
    except (SourceUnavailable, TooLarge, LookupError, ValueError, TypeError, RuntimeError) as e:     # one map is enough to go on
        if newest is None:
            if not images:
                raise why
            say('The tool draws all buildings from the satellite images.')
            return None
        say('The second building map cannot be used now (%s). The tool goes on without it.' % str(e).rstrip('.'))
    newest.shapes = bench.mended(newest.shapes)
    progress(1)
    return newest


def look(land, maps, epsg, needed, say, progress):
    """The survey of the newest satellite images of the land and of the buildings on the map. None when they cannot be read."""
    try:
        survey = scan.look(land, epsg, progress, None if maps is None else np.column_stack([maps.shapes.x, maps.shapes.y]))
    except SourceUnavailable as e:
        if needed:
            raise
        say('The satellite images cannot be read now (%s). The tool goes on without them.' % str(e).rstrip('.'))
        return None
    moved = survey.line_up(*([land] if maps is None else [land, maps.shapes]))
    say('Newest image: %s.%s' % (scan.date_text(survey.newest), '' if moved < 1 else
                                 ' The images lie about %.1f m beside your land. The tool corrected that.' % moved))
    return survey


def towers(height, floors, mean, area):
    """The floors that can be used, and how much of the full height a building has on average.

    Tall buildings get narrower towards the top, and some outlines hold a tower on a wide low base. The map can tell the mean
    height from the parts of a building. Elsewhere the size of a usual tower is used. San Francisco measured the mean height
    of its buildings by laser: height times outline gives 24% more floor space than that, this rule 4%.
    Floors that are far too few for the height are those of the base, such as 4 floors at a height of 263 m in Dubai.
    """
    with np.errstate(invalid='ignore', divide='ignore'):
        full = np.where(height > 0, height, floors * model.USUAL_FLOOR)
        base = height > 12 + 12 * floors
        low = np.where(base, floors * model.USUAL_FLOOR, np.minimum(full, TOWER[0]))
        usual = (low + (full - low) * np.minimum(TOWER[1] / area, 1)) / full
        part = np.clip(mean / height, 0.05, 1)
    part = np.where(np.isfinite(part), part, np.where(np.isfinite(usual), usual, 1.0))
    return np.where(base, np.nan, floors), part


def drawn(land, open_land, maps, survey, bench, epsg, say, progress):
    """Draw all buildings."""
    lost = []

    def gone(shapes, seen, machine):
        out = scan.gone(survey, shapes, seen, machine)
        lost.append(int((out & (maps.within < 0)).sum()))
        return out
    d = draw.draw(land, maps, survey, bench.overlay, bench.minus, open_land, gone, progress)
    d.shapes = bench.mended(d.shapes)
    d = d.select(d.shapes.area > 0)
    n, known = d.shapes.n, d.origin >= 0
    if not n:
        raise inputs.ToolError('No buildings were found on this land.')
    pick = lambda values, empty: np.where(known, values[d.origin], empty) if maps is not None and known.any() else np.full(n, empty)
    lon, lat = geo.utm_to_lonlat(d.shapes.x, d.shapes.y, epsg)
    ids = ['%.5f, %.5f' % (b, a) for a, b in zip(lon.tolist(), lat.tolist())]       # a place that can be looked up on any map
    times = {}
    for i, name in enumerate(ids):                                                  # one building around another one
        times[name] = times.get(name, 0) + 1
        if times[name] > 1:
            ids[i] = '%s (%d)' % (name, times[name])
    if maps is not None:
        for i in np.flatnonzero(np.isin(d.source, (draw.PEOPLE, draw.MACHINE))).tolist():
            ids[i] = maps.id[d.origin[i]] or ids[i]
        height = model.fitting_heights(maps.height, maps.floors)
        floors, part = towers(height, maps.floors, maps.mean, maps.shapes.area)
        empty = np.isin(maps.kind, list(NO_JOBS))
        out = City(d.shapes, ids, d.source, pick(height, np.nan), pick(floors, np.nan), pick(part, 1.0), pick(empty, False).astype(bool))
        out.release = maps.release
        out.second = bool((maps.day[d.origin[known]] == more.DAY).any())
    else:
        out = City(d.shapes, ids, d.source, np.full(n, np.nan), np.full(n, np.nan))
    count = lambda *kinds: int(np.isin(d.source, kinds).sum())
    say('%s drawn: %s from the building map, %s from the map and the lines of the land, %s that the map did not have.' % (
        number(n, 'building', 'buildings'), *(format(count(*k), ',') for k in (
            (draw.PEOPLE, draw.MACHINE), (draw.LOT,), (draw.IMAGE, draw.TRACED)))))
    out.gone = sum(lost)
    if out.gone:
        say('%s of the map %s not there any more in the newest images, so left out.' % (
            number(out.gone, 'building', 'buildings'), 'is' if out.gone == 1 else 'are'))
    return out


def measured(city, survey, say, progress=lambda share: None):
    """Add what the images show of every building. A recorded height that is out of date is taken away."""
    if survey is None:
        return
    city.survey, city.seen = survey, survey.measure(city.shapes, progress)
    taller = scan.grown(city.shapes, city.recorded(), city.seen)
    lower = scan.unbuilt(survey, city.shapes, city.recorded(), city.seen)
    city.grown, city.lower = int(taller.sum()), int(lower.sum())
    wrong = taller | lower
    city.height, city.floors = (np.where(wrong, np.nan, v) for v in (city.height, city.floors))
    city.part = np.where(wrong, 1, city.part)
    for n, word in ((city.grown, 'taller'), (city.lower, 'lower')):
        if n:
            say('%s much %s in the newest images than on the map. The tool used the new height.' %
                (number(n, 'building is', 'buildings are'), word))


def nearby(city, height):
    """Unknown heights from the usual height of the buildings around."""
    place = np.column_stack([city.shapes.x, city.shapes.y])
    lost = ~np.isfinite(height)
    out = height.copy()
    if lost.any():
        found = draw.local(place[~lost], height[~lost], place[lost], 50) if (~lost).any() else np.full(lost.sum(), np.nan)
        usual = np.median(height[~lost]) if (~lost).any() else np.nan
        out[lost] = np.where(np.isfinite(found), found, usual)
    return out
