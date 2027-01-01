"""Drawing the buildings of a small made-up town. Needs the Python of ArcGIS Pro for the shapes, but no internet."""
import types

import numpy as np
import pytest
from scipy import ndimage

arcpy = pytest.importorskip('arcpy')

from fpa import city, draw, gis, lots, model, overture, run, scan, trace  # noqa: E402
from fpa.shapes import Polygons, from_lists  # noqa: E402

UTM = 32637
KEY = 'T', UTM, 500000.0, 2400000.0             # a tile of images whose first block starts at its corner
X, Y = 501000.0, 2399000.0                      # the town stands 1 km inside
W, D = 24.0, 30.0                               # a lot


@pytest.fixture(scope='module')
def bench():
    with arcpy.EnvManager(**run.NEUTRAL), gis.Workbench(arcpy.SpatialReference(UTM)) as it:
        yield it


def box(x, y, w, h):
    return np.array([[X + x, Y + y], [X + x + w, Y + y], [X + x + w, Y + y + h], [X + x, Y + y + h]])


class Town(object):
    """Twelve streets with 20 lots each. A house stands 3 m from the street and 2 m from its neighbours."""

    def __init__(self, turn=12.0, streets=12, along=20):
        a = np.radians(turn)
        self.turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        place = [(i * W, j * (D + 12.0)) for j in range(streets) for i in range(along)]
        self.lots = self.shapes([box(x, y, W, D) for x, y in place])
        self.houses = self.shapes([box(x + 2, y + 3, W - 4, D - 9) for x, y in place])
        self.n = len(place)

    def shapes(self, rings):
        return from_lists([[[self.at(r)]] for r in rings])

    def at(self, ring):
        return (ring - [X, Y]).dot(self.turn) + [X, Y]


def on_map(shapes, source, height=None):
    n = shapes.n
    text = lambda v: np.array([v] * n, dtype=object)
    return overture.Buildings(shapes, np.array(['b%d' % i for i in range(n)], dtype=object),
                              np.full(n, np.nan) if height is None else np.array(height, float), np.full(n, np.nan), text(''),
                              text(source), text('2026-10-01'), '2026-12-16.0', True)


def seen_from_space(shapes, height=9.0, flat=None, green=0.0, year=None, alike=None):
    """A survey as clear images show these buildings: blurred, between 0.08 and 0.92.

    `year`: what the images of the year show, if it is something else. `alike`: how much the land looks as it did years ago.
    """
    out = scan.Survey(UTM)
    n = scan.BLOCK * scan.vision.FINE
    grid = model.Grid(KEY[2], KEY[3], scan.CELL, n, n)
    blurred = lambda v: 0.08 + 0.84 * ndimage.gaussian_filter(
        grid.cover(v.xy, v.ring_start, v.owner).astype(np.float32), 4.0 / scan.CELL)
    share = blurred(shapes)
    small = np.zeros((scan.BLOCK, scan.BLOCK), dtype=bool)
    lost = 0 if alike is None else int(round((scan.lost(alike, 1.0) + 5) * 20))
    out.keep(KEY, (0, 0), share, share if year is None else blurred(year), np.full((n, n), height, np.float32), np.ones((n, n), dtype=bool),
             small if flat is None else flat, np.full(small.shape, 250 * green, np.uint8), np.full(small.shape, 150, np.uint8),
             np.full(small.shape, lost, np.uint8), np.full(small.shape, 100, np.uint8))
    out.days, out.places = {'2026-12-20'}, 1
    out.scenes = {KEY: [types.SimpleNamespace(day='2026-12-20', sun_height=40)]}
    return out


def draw_it(bench, land, maps, survey, **more):
    return draw.draw(land, maps, survey, bench.overlay, bench.minus, **more)


def fit(bench, a, b):
    """For every shape of b, its overlap with the best one of a (common part of both together)."""
    p, q, piece = bench.overlay(a, b)
    one = piece.area / (a.area[p] + b.area[q] - piece.area)
    out = np.zeros(b.n)
    np.maximum.at(out, q, one)
    return out


def test_outlines_by_people_go_into_their_lots(bench):
    """The whole map stands 5 m off. The houses keep their form, and each goes back into its lot."""
    town = Town()
    maps = on_map(town.houses.moved(np.tile([4.0, -3.0], (town.n, 1))), 'OpenStreetMap')
    out = draw_it(bench, town.lots, maps, None)
    assert len(out.source) == town.n and set(out.source) == {draw.PEOPLE}
    assert out.shapes.area == pytest.approx(town.houses.area, rel=0.03)
    p, q, piece = bench.overlay(town.lots, out.shapes)
    assert np.bincount(q, weights=piece.area * (p == out.origin[q])).min() > 0.97 * out.shapes.area.min()
    assert np.median(fit(bench, out.shapes, town.houses)) > np.median(fit(bench, maps.shapes, town.houses)) + 0.1
    alone = draw_it(bench, town.lots, on_map(town.houses, 'OpenStreetMap'), None)       # a map in its place is not touched
    assert fit(bench, alone.shapes, town.houses).min() > 0.999


def test_loose_outlines_by_a_computer_get_the_walls_of_their_lots(bench):
    town, r = Town(), np.random.default_rng(3)
    rings = []
    for i in range(town.n):                                     # rounded, a little too large or small, and off by some metres
        ring = town.houses.xy[4 * i:4 * i + 4]
        middle, half = ring.mean(axis=0), (ring[1] - ring[0]) / 2
        up = (ring[3] - ring[0]) / 2
        a = np.linspace(0, 2 * np.pi, 13)[:-1]
        form = np.maximum(np.abs(np.cos(a)) ** 3 + np.abs(np.sin(a)) ** 3, 1e-9) ** (-1 / 3.0)
        rings.append(middle + r.normal(0, 0.8, 2) + [3, 2] + r.uniform(0.92, 1.04) * form[:, None] * (
            np.cos(a)[:, None] * half + np.sin(a)[:, None] * up))
    maps = on_map(from_lists([[[v]] for v in rings]), 'Microsoft ML Buildings')
    out = draw_it(bench, town.lots, maps, None)
    assert len(out.source) == town.n and (out.source == draw.LOT).mean() > 0.95
    assert (np.diff(out.shapes.ring_start) == 4).mean() > 0.95                          # four walls again
    before, after = fit(bench, maps.shapes, town.houses), fit(bench, out.shapes, town.houses)
    assert np.median(after) > np.median(before) + 0.05 and np.median(after) > 0.75


def test_houses_in_a_row_that_the_map_has_as_one(bench):
    """Terraces of 20 narrow houses. A computer drew one long outline for each terrace, and everything 3 m off."""
    town = Town()
    place = [(6.0 * i, -60.0 - 45 * j) for j in range(3) for i in range(20)]
    small, homes = town.shapes([box(x, y, 6, 30) for x, y in place]), town.shapes([box(x, y + 3, 6, 14) for x, y in place])
    terraces = town.shapes([box(0, -60.0 - 45 * j + 3, 120, 14) for j in range(3)])
    n = town.n + 3
    maps = on_map(Polygons.join([town.houses, terraces]).moved(np.tile([3.0, 1.0], (n, 1))), 'Microsoft ML Buildings')
    out = draw_it(bench, Polygons.join([town.lots, small]), maps, seen_from_space(Polygons.join([town.houses, terraces])))
    mine = out.lot >= town.n
    assert mine.sum() == 60 and (out.source[mine] == draw.LOT).all() and (out.origin[mine] >= town.n).all()
    assert np.median(fit(bench, out.shapes, homes)) > 0.7
    p, q, piece = bench.overlay(out.shapes, out.shapes)
    assert piece.area[p != q].sum() < 1


def test_houses_on_narrow_lots_that_only_the_images_show(bench):
    """Three rows of narrow houses with long yards. The map has most of the town, but nothing in the middle of the rows."""
    town = Town()
    place = [(5.5 * i, -60.0 - 45 * j) for j in range(3) for i in range(20)]
    small, homes = town.shapes([box(x, y, 5.5, 34) for x, y in place]), town.shapes([box(x, y + 3, 5.5, 16) for x, y in place])
    known = (np.arange(60) % 20 < 5) | (np.arange(60) % 20 > 14)
    maps = on_map(Polygons.join([town.houses, homes.select(known)]), 'OpenStreetMap')
    out = draw_it(bench, Polygons.join([town.lots, small]), maps, seen_from_space(Polygons.join([town.houses, homes])))
    new = out.source == draw.IMAGE
    assert set((out.lot[new] - town.n).tolist()) == set(np.flatnonzero(~known).tolist())
    assert np.median(fit(bench, out.shapes, homes)[~known]) > 0.6


def test_the_sides_of_narrow_and_pointed_lots():
    """The short end of a narrow lot is no cut corner: without it the long sides would meet two kilometres away."""
    narrow = [(4.4, 0), (4.8, 19.8), (2, 19.8), (0.4, 18.3), (0, 0.1)]
    rings = [narrow, [(0, 0), (10, 0), (10, 25), (0, 25)], [(0, 0), (12, 0), (7, 30), (5, 30)], [(0, 0), (12, 0), (6, 30)],
             [(0, 0), (18, 0), (20, 2), (20, 25), (0, 25)]]
    land = from_lists([[[np.array(r, float)]] for r in rings])
    sides = lots.read(land.xy, land.ring_start, land.owner, land.n)
    assert sides.count.tolist() == [4, 4, 4, 3, 4]
    corner, used, ok = sides.shape(np.arange(land.n), np.zeros((land.n, lots.MOST)))
    assert ok.all()
    for i in range(land.n):
        far = np.abs(corner[i][used[i]] - np.array(rings[i], float).mean(axis=0)).max()
        assert far <= 31


def test_houses_that_the_map_does_not_have(bench):
    """Half of the map is missing and the images show all houses. Some lots are empty, and one is a park."""
    town = Town()
    empty = np.zeros(town.n, dtype=bool)
    empty[[30, 31, 77, 140, 200]] = True
    known = (np.arange(town.n) % 2 == 0) & ~empty
    maps = on_map(town.houses.select(known), 'OpenStreetMap')
    survey = seen_from_space(town.houses.select(~empty))
    out = draw_it(bench, town.lots, maps, survey, open_land=np.arange(town.n) == 33)
    assert (out.source == draw.PEOPLE).sum() == known.sum()
    new = out.source == draw.IMAGE
    assert set(out.lot[new].tolist()) <= set(np.flatnonzero(~known & ~empty).tolist()) - {33}
    assert new.sum() > 0.95 * (~known & ~empty).sum()
    got = fit(bench, out.shapes, town.houses)[~known & ~empty & (np.arange(town.n) != 33)]
    assert np.median(got) > 0.7
    p, q, piece = bench.overlay(out.shapes, out.shapes)
    assert piece.area[p != q].sum() < 1                                                 # nothing stands on something else


def test_a_small_house_that_people_drew_stays_alone(bench):
    """The images show more roof on the lot than people drew. The house on the map is the building, and no second one goes around it."""
    town = Town()
    small = town.shapes([box(i * W + 7, j * (D + 12) + 3, 10, 9) for j in range(12) for i in range(20)])
    out = draw_it(bench, town.lots, on_map(small, 'OpenStreetMap'), seen_from_space(town.houses))
    assert set(out.source) == {draw.PEOPLE} and len(out.source) == town.n
    assert fit(bench, out.shapes, small).min() > 0.99
    row = town.shapes([box(0, j * (D + 12) + 3, 20 * W, 5) for j in range(12)])         # the same for a row of 20 houses drawn as one
    out = draw_it(bench, town.lots, on_map(row, 'OpenStreetMap'), seen_from_space(town.houses))
    assert set(out.source) == {draw.PEOPLE} and len(out.source) == 12


def test_a_hall_that_only_the_images_show(bench):
    """A hall with a wing on one large site. It gets right angles, and the direction of its land."""
    town = Town()
    site = town.shapes([box(0, -260, 220, 200)])
    parts = [town.at(box(40, -200, 110, 40)), town.at(box(40, -162, 36, 70))]
    hall = from_lists([[[p]] for p in parts])
    land = Polygons.join([town.lots, site])
    survey = seen_from_space(Polygons.join([town.houses, hall]))
    out = draw_it(bench, land, on_map(town.houses, 'OpenStreetMap'), survey)
    new = out.shapes.select(out.source == draw.TRACED)
    assert new.n == 1 and new.area[0] == pytest.approx(110 * 40 + 36 * 68, rel=0.1)
    ring = new.xy[new.ring_start[0]:new.ring_start[1]]
    a, b = np.roll(ring, 1, axis=0) - ring, np.roll(ring, -1, axis=0) - ring
    assert np.abs((a * b).sum(axis=1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)).max() < 1e-6
    angle = np.degrees(trace.direction(*(v.sum() for v in trace.directions(new)))[0])
    assert min(abs(angle - 12), 90 - abs(angle - 12)) < 3
    assert (out.source == draw.PEOPLE).sum() == town.n


def test_halls_that_stand_across_the_lots(bench):
    """A market: four long halls side by side, on eight lots that are divided the other way."""
    town = Town()
    here = [box(700 + 36 * i, 40 + 76 * j, 36, 76) for i in range(4) for j in range(2)]
    halls = town.shapes([box(703, 46, 138, 30), box(703, 90, 138, 19), box(703, 126, 138, 24), box(703, 162, 138, 24)])
    land = Polygons.join([town.lots, town.shapes(here)])
    maps = on_map(town.houses, 'OpenStreetMap')
    out = draw_it(bench, land, maps, seen_from_space(Polygons.join([town.houses, halls])))
    new = out.shapes.select(out.source != draw.PEOPLE)
    assert new.n == 4 and (out.source != draw.PEOPLE).sum() == (out.source == draw.TRACED).sum()
    assert fit(bench, halls, new).min() > 0.8
    # One hall on every lot is drawn with the sides of its lot, as before
    single = town.shapes([box(702 + 36 * i, 44 + 76 * j, 32, 67) for i in range(4) for j in range(2)])
    out = draw_it(bench, land, maps, seen_from_space(Polygons.join([town.houses, single])))
    new = out.shapes.select(out.source != draw.PEOPLE)
    assert (out.source == draw.IMAGE).sum() == new.n == 8 and fit(bench, single, new).min() > 0.8


def test_a_building_in_the_courtyard_of_another_one(bench):
    """Buildings around a yard, each with a small building in the middle of the yard. Both are drawn, and they never overlap."""
    town = Town(turn=0)
    sites, around, inside = [], [], []
    for k, (side, yard) in enumerate(((75, 45), (80, 40), (90, 35), (90, 60))):
        sites.append(box(130 * k, -260, 124, 124))
        x, y = 130 * k + 62, -198
        around.append([[town.at(box(x - side / 2, y - side / 2, side, side)), town.at(box(x - yard / 2, y - yard / 2, yard, yard))[::-1]]])
        inside.append([[town.at(box(x - 10, y - 10, 20, 20))]])
    around, inside = from_lists(around), from_lists(inside)
    land = Polygons.join([town.lots, town.shapes(sites)])
    survey = seen_from_space(Polygons.join([town.houses, around, inside]))
    out = draw_it(bench, land, on_map(town.houses, 'OpenStreetMap'), survey)
    new = out.shapes.select(out.source == draw.TRACED)
    assert new.n == 8 and fit(bench, new, around).min() > 0.8 and fit(bench, new, inside).min() > 0.75
    one, other, piece = bench.overlay(new, new)
    assert piece.area[one != other].sum() < 1


def test_a_site_that_people_drew_as_one_building(bench):
    """Two sites, each drawn by people as one building, with twelve houses inside on the second map.

    The images show houses in the first and one large building in the second. Without images the map stays as it is.
    The building next door lies 4 m over three of the houses. They stay, without this strip.
    """
    town = Town(turn=0)
    sites, houses = [], []
    for k in range(2):
        x = 200 * k
        sites.append(box(x, -260, 120, 120))
        houses.append([box(x + 8 + 28 * i, -250 + 38 * j, 17, 24) for i in range(4) for j in range(3)])
    beside = [box(-40, -260, 52, 120)]
    land = Polygons.join([town.lots, town.shapes([box(200 * k - 5, -265, 130, 130) for k in range(2)])])
    inner = town.shapes(houses[0] + houses[1])
    maps = overture.join(on_map(Polygons.join([town.houses, town.shapes(sites + beside)]), 'OpenStreetMap'), on_map(inner, 'Microsoft ML Buildings'))
    maps.within[-24:] = town.n + np.repeat([0, 1], 12)
    survey = seen_from_space(Polygons.join([town.houses, town.shapes(houses[0] + sites[1:] + beside)]))
    out = draw_it(bench, land, maps, survey)
    here = out.shapes.y < Y - 20
    first, second = here & (out.source == draw.MACHINE), here & (out.source == draw.PEOPLE) & (out.shapes.x > X + 160)
    assert first.sum() == 12 and fit(bench, out.shapes.select(first), town.shapes(houses[0])).min() > 0.6
    assert second.sum() == 1 and fit(bench, out.shapes.select(second), town.shapes(sites[1:])).min() > 0.95
    assert here.sum() == 14                                         # with the building next door
    alone = draw_it(bench, land, maps, None)
    assert (alone.shapes.y < Y - 20).sum() == 3


def test_a_yard_that_people_drew_as_a_building(bench):
    """Four outlines of 100 by 130 m. The images show one hall in each of them, but nothing in the third.

    The hall in the first is on the second map. Those in the second and the fourth are not, and are traced. The fourth yard stands
    on no lot. People know the height of the third. Where the images show something high, it is a dark tower or one that is
    being built, and the outlines stay. Where all is green, the garden of a large house goes, but a car park with a lawn on
    its roof stays.
    """
    town = Town(turn=0)
    yards = [box(200 * k, -260, 100, 130) for k in range(4)]
    halls = [box(200 * k + 30, -230, 30, 40) for k in (0, 1, 3)]
    land = Polygons.join([town.lots, town.shapes([box(200 * k - 5, -265, 110, 140) for k in range(3)])])
    height = [np.nan] * (town.n + 2) + [12.0, np.nan]
    maps = overture.join(on_map(Polygons.join([town.houses, town.shapes(yards)]), 'OpenStreetMap', height),
                         on_map(town.shapes(halls[:1]), 'Microsoft ML Buildings'))
    maps.within[-1] = town.n
    both = Polygons.join([town.houses, town.shapes(halls)])
    out = draw_it(bench, land, maps, seen_from_space(both))
    here = out.shapes.select(out.shapes.y < Y - 20)
    assert here.n == 4 and fit(bench, here, town.shapes(halls + yards[2:3])).min() > 0.6
    out = draw_it(bench, land, maps, seen_from_space(both, height=60.0))
    here = out.shapes.select(out.shapes.y < Y - 20)
    assert here.n == 4 and fit(bench, here, town.shapes(yards)).min() > 0.95
    maps.kind[town.n:town.n + 2] = 'house', 'parking'
    out = draw_it(bench, land, maps, seen_from_space(both, green=0.5))
    here = out.shapes.select(out.shapes.y < Y - 20)
    assert here.n == 4 and fit(bench, here, town.shapes(halls[:1] + yards[1:3] + halls[2:])).min() > 0.6
    assert fit(bench, here, town.shapes(yards[1:3])).min() > 0.95


def test_a_tower_that_leans_in_the_images(bench):
    """West of a building the images show 20 m more of roofs. Beside a tower of 120 m that is only the tower itself, which the
    satellite sees from the side, but beside a low building it is another one."""
    town = Town(turn=0)
    site, base, beside = box(0, -260, 220, 200), box(100, -180, 30, 34), box(80, -180, 20, 34)
    land = Polygons.join([town.lots, town.shapes([site])])
    survey = seen_from_space(Polygons.join([town.houses, town.shapes([base, beside])]))
    for height, count in ((120, 0), (12, 1)):
        maps = on_map(Polygons.join([town.houses, town.shapes([base])]), 'OpenStreetMap', [9.0] * town.n + [height])
        out = draw_it(bench, land, maps, survey)
        assert (out.source == draw.TRACED).sum() == count and (out.source == draw.PEOPLE).sum() == town.n + 1


def test_what_is_gone_and_what_shows_nothing(bench):
    """An outline by a computer on ground where the images show nothing is left out, and so is what `gone` names."""
    town = Town()
    ghosts = town.shapes([box(40 + 60 * i, -80, 25, 25) for i in range(6)])
    land = Polygons.join([town.lots, town.shapes([box(0, -300, 480, 280)])])
    maps = on_map(Polygons.join([town.houses, ghosts]), 'Microsoft ML Buildings')
    survey = seen_from_space(town.houses)
    gone = lambda shapes, seen, machine: (np.arange(shapes.n) == 3) & machine
    out = draw_it(bench, land, maps, survey, gone=gone)
    assert not (out.origin >= town.n).any() and 3 not in out.origin.tolist()
    assert len(out.source) >= town.n - 1


def test_a_car_park_in_the_low_sun_of_winter(bench):
    """In the newest images it looks like a roof, in those of the year it does not. So does a new building, but there the place has
    changed."""
    town = Town()
    site = town.shapes([box(600, 0, 300, 300)])
    kiosks = town.shapes([box(655, 60, 9, 9), box(712, 104, 9, 9)])                     # all that the map has of the large one
    parks = np.isin(np.arange(town.n), [45, 46, 127])
    large = town.shapes([box(650, 55, 80, 60)])
    land = Polygons.join([town.lots, site])
    maps = on_map(Polygons.join([town.houses.select(~parks), kiosks]), 'Microsoft ML Buildings')
    maps.machine[:-2] = False
    now = Polygons.join([town.houses, large])
    year = Polygons.join([town.houses.select(~parks), kiosks])
    out = draw_it(bench, land, maps, seen_from_space(now, year=year, alike=0.9))
    assert set(out.source) == {draw.PEOPLE, draw.MACHINE} and out.shapes.n == maps.shapes.n
    new = draw_it(bench, land, maps, seen_from_space(now, year=Polygons.join([year, large]), alike=0.1))
    assert (new.source == draw.IMAGE).sum() == 3 and (new.source == draw.TRACED).sum() == 1 and not (new.source == draw.MACHINE).any()
    green = draw_it(bench, land, maps, seen_from_space(now, year=year, alike=0.9, green=0.24))  # trees hide a roof in summer
    assert (green.source == draw.IMAGE).sum() == 3


def test_an_outline_over_lots_of_which_some_are_empty(bench):
    """A computer drew one outline over four lots, and the whole map stands 5 m off. Two of the lots are a car park."""
    town = Town()
    row = [box(600 + 30 * i, 40, 30, 36) for i in range(4)]
    halls = town.shapes([box(602 + 30 * i, 42, 26, 31) for i in range(2)])
    land = Polygons.join([town.lots, town.shapes(row)])
    drawn = Polygons.join([town.houses, town.shapes([box(601, 41, 118, 33)])])
    maps = on_map(drawn.moved(np.tile([4.0, -3.0], (drawn.n, 1))), 'Microsoft ML Buildings')
    out = draw_it(bench, land, maps, seen_from_space(Polygons.join([town.houses, halls])))
    assert sorted(out.lot[out.lot >= town.n].tolist()) == [town.n, town.n + 1]


def test_outlines_by_a_computer_that_are_no_buildings(bench):
    """In a district that people drew: a leftover, a doubtful outline with a roof and one without, a car park and a shed."""
    town = Town()
    site = town.shapes([box(600, 0, 300, 300)])
    others = [box(18, 3, 20, 21), box(640, 20, 20, 20), box(700, 20, 20, 20), box(760, 100, 60, 40), box(640, 200, 6, 6)]
    shapes = Polygons.join([town.houses.select(np.arange(town.n) != 1), town.shapes(others)])
    n = shapes.n - len(others)
    maps = on_map(shapes, 'Google Open Buildings')
    maps.machine[:n] = False
    maps.doubt[[n + 1, n + 2]] = True
    seen = seen_from_space(Polygons.join([town.houses, town.shapes([others[1], box(761, 101, 6, 6)])]))
    out = draw_it(bench, Polygons.join([town.lots, site]), maps, seen)
    left = set((out.origin[out.origin >= n] - n).tolist())
    assert left == {1} and set(range(n)) <= set(out.origin.tolist())
    blind = draw_it(bench, Polygons.join([town.lots, site]), maps, None)                # without images the doubtful ones stay out
    assert set((blind.origin[blind.origin >= n] - n).tolist()) == {3}


def test_a_tower_on_its_base_and_two_outlines_of_one_house(bench):
    town = Town()
    base, tower, twice = box(0, -120, 80, 60), box(20, -100, 25, 25), box(121, -119, 20, 20)
    same = box(120, -120, 22, 20)
    beside = box(141, -120, 30, 20)                             # it overlaps the last one by 1 m
    extra = town.shapes([base, tower, twice, same, beside])
    land = Polygons.join([town.lots, town.shapes([box(0, -300, 480, 280)])])
    height = [np.nan] * town.n + [12, 90, 9, 9, 9]
    maps = on_map(Polygons.join([town.houses, extra]), 'OpenStreetMap', height)
    out = draw_it(bench, land, maps, None)
    got = {int(o) - town.n: a for o, a in zip(out.origin, out.shapes.area) if o >= town.n}
    assert set(got) == {0, 1, 3, 4}
    assert got[1] == pytest.approx(625) and got[0] == pytest.approx(80 * 60 - 625) and got[4] + got[3] == pytest.approx(51 * 20)
    p, q, piece = bench.overlay(out.shapes, out.shapes)
    assert piece.area[p != q].sum() < 1


def test_no_land_in_the_layer_and_no_lots(bench):
    """Large pieces of land, as in a general plan: every building keeps the form it has on the map."""
    town = Town()
    land = town.shapes([box(-50, -50, 300, 700), box(250, -50, 300, 700)])
    for source in ('OpenStreetMap', 'Microsoft ML Buildings'):
        out = draw_it(bench, land, on_map(town.houses, source), seen_from_space(town.houses))
        assert len(out.source) == town.n and fit(bench, out.shapes, town.houses).min() > 0.99


def test_the_city_step_gives_names_and_heights(bench):
    town, said = Town(), []
    height = np.where(np.arange(town.n) < 5, 40.0, np.nan)
    maps = on_map(town.houses, 'OpenStreetMap', height)
    survey = seen_from_space(town.houses, 9.0)
    out = city.drawn(town.lots, np.zeros(town.n, dtype=bool), maps, survey, bench, UTM, said.append, lambda v: None)
    assert out.shapes.n == town.n and len(set(out.id)) == town.n and out.id[0].startswith('b') and out.gone == 0
    city.measured(out, survey, said.append)
    assert np.nanmedian(out.seen.height) == pytest.approx(9, abs=0.5) and np.isfinite(out.seen.height).all()
    assert (out.height == 40).sum() == 5 and '240 buildings drawn' in said[0]
    assert out.lower == out.grown == 0
    alone = city.drawn(town.lots, np.zeros(town.n, dtype=bool), None, survey, bench, UTM, said.append, lambda v: None)
    assert alone.shapes.n > 0.95 * town.n and ',' in alone.id[0]                        # without a map: a place on the earth


def test_a_planned_height_and_two_buildings_with_one_middle(bench, monkeypatch):
    """The images tell that the tower of the map is low, so it gets the height of the image. A yard and the house in it
    have the same middle, but never the same number."""
    town, said = Town(turn=0), []
    ring = from_lists([[[town.at(box(0, -260, 80, 80)), town.at(box(20, -240, 40, 40))[::-1]]]])
    house = town.shapes([box(30, -230, 20, 20)])
    land = Polygons.join([town.lots, town.shapes([box(-5, -265, 90, 90)])])
    maps = on_map(town.houses, 'OpenStreetMap', np.where(np.arange(town.n) == 7, 300.0, np.nan))
    survey = seen_from_space(Polygons.join([town.houses, ring, house]))
    out = city.drawn(land, np.zeros(land.n, dtype=bool), maps, survey, bench, UTM, said.append, lambda v: None)
    assert out.shapes.n == town.n + 2 and len(set(out.id)) == town.n + 2
    monkeypatch.setattr(scan, 'unbuilt', lambda survey, shapes, record, seen: record == 300)
    city.measured(out, survey, said.append)
    assert out.lower == 1 and out.grown == 0 and np.isnan(out.height).all()
    assert out.seen.height[out.id.index('b7')] == pytest.approx(9, abs=0.5)
    assert '1 building is much lower in the newest images than on the map.' in said[-1]
