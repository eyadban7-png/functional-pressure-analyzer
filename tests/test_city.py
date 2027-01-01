"""The two building maps, and the area that holds the city. Needs the Python of ArcGIS Pro, but no internet."""
import types

import numpy as np
import pytest

pytest.importorskip('arcpy')

from fpa import city, draw, inputs, more, net, overture  # noqa: E402
from fpa.shapes import Polygons, from_lists  # noqa: E402

X, Y, UTM = 520000.0, 2380000.0, 32637


def box(x, y, w, h=None):
    h = w if h is None else h
    return np.array([[X + x, Y + y], [X + x + w, Y + y], [X + x + w, Y + y + h], [X + x, Y + y + h]])


def squares(*boxes):
    return from_lists([[[box(*b)]] for b in boxes])


def buildings(boxes, source, height=None):
    n = len(boxes)
    text = lambda v: np.array(v if isinstance(v, list) else [v] * n, dtype=object)
    return overture.Buildings(squares(*boxes), text(['b%d' % i for i in range(n)]), np.array(height or [np.nan] * n, dtype=float),
                              np.full(n, np.nan), text(''), text(source), text('2026-10-01'), '2026-12-16.0', True)


def first_part(shapes, number):
    first = np.unique(number, return_index=True)[1]
    return shapes.select_many(first), first


def test_the_second_map_fills_only_the_gaps():
    newest = buildings([(0, 0, 20), (100, 0, 20), (200, 0, 20), (300, 0, 20)],
                       ['OpenStreetMap', 'Microsoft ML Buildings', 'Microsoft ML Buildings', 'Microsoft ML Buildings'],
                       [np.nan, np.nan, 12, np.nan])
    boxes = [(2, 2, 18), (102, 0, 9), (112, 0, 9), (202, 2, 14), (400, 0, 15), (500, 0, 10), (510, 0, 10), (601, 0, 12), (600, 0, 14)]
    google = np.array([0, 1, 1, 1, 0, 1, 1, 0, 1], dtype=bool)
    second = more.Outlines(squares(*boxes), np.array([0, 1, 2, 3, 4, 5, 5, 6, 7]), google)
    out, n = more.fill(newest, second, first_part)
    # The outline of a person stays. A weak one of Microsoft gives way to Google's two, one with a height does not.
    assert out.id.tolist()[:3] == ['b0', 'b2', 'b3']
    left = sorted(np.round(out.shapes.x[3:] - X).tolist())
    assert left == [106, 116, 408, 505, 607] and n == 5
    assert out.machine.tolist() == [False] + [True] * 7 and out.height[1] == 12
    assert set(out.day[3:]) == {more.DAY} and len(out.mean) == len(out) == out.shapes.n == 8
    assert out.release == '2026-12-16.0'


def test_what_the_second_map_adds_beside_other_outlines():
    """Beside an outline by people nothing is added that lies partly under it, and Google's doubtful outlines come last."""
    newest = buildings([(0, 0, 20), (100, 0, 20)], ['OpenStreetMap', 'Microsoft ML Buildings'])
    boxes = [(17, 0, 20), (117, 0, 20), (19, 100, 20), (300, 0, 20), (310, 0, 20), (400, 0, 20), (410, 0, 20), (500, 0, 20)]
    google = np.array([1, 1, 1, 0, 1, 1, 1, 1], dtype=bool)
    doubt = np.array([0, 0, 0, 0, 1, 0, 1, 1], dtype=bool)
    out, n = more.fill(newest, more.Outlines(squares(*boxes), np.arange(8), google, doubt), first_part)
    assert sorted(np.round(out.shapes.x[2:] - X).tolist()) == [29, 127, 310, 410, 510] and n == 5
    assert out.doubt.tolist() == [round(x - X) == 510 for x in out.shapes.x.tolist()]
    assert out.select(out.doubt).doubt.tolist() == [True]


def test_buildings_inside_the_wall_of_a_site_come_along():
    """People drew four large outlines. The second map shows buildings inside them. Only the first can be the wall of a site."""
    sites = [(0, 0, 60), (100, 0, 60), (200, 0, 60), (300, 0, 60)]
    newest = buildings(sites, 'OpenStreetMap', [np.nan, 12, np.nan, np.nan])            # people know the height of the second
    houses = lambda x, size: [(x + i, j, size) for i in (5, 35) for j in (5, 35)]
    boxes = houses(0, 16) + houses(100, 16) + houses(200, 26) + [(310, 10, 12)] + [(500, 0, 20)]      # too much, too little; alone
    out, n = more.fill(newest, more.Outlines(squares(*boxes), np.arange(len(boxes)), np.zeros(len(boxes), dtype=bool)), first_part)
    assert out.within.tolist() == [-1] * 4 + [0] * 4 + [-1] and n == 1
    assert (out.shapes.x[4:8] < X + 60).all()
    # The number of the site follows it, and an outline whose site is gone stands alone.
    keep = np.ones(len(out), dtype=bool)
    keep[1] = False
    two = overture.join(buildings([(900, 0, 9), (950, 0, 9)], 'OpenStreetMap'), out.select(keep))
    assert two.within.tolist() == [-1, -1] + [-1] * 3 + [2] * 4 + [-1]
    keep[0] = False
    assert set(out.select(keep).within.tolist()) == {-1}


def test_buildings_on_a_very_large_site_come_along():
    """Of a site as large as a harbour yard, the buildings are only a small part."""
    newest = buildings([(0, 0, 120), (200, 0, 60)], 'OpenStreetMap')
    out, n = more.fill(newest, more.Outlines(squares((10, 10, 14), (210, 10, 14)), np.arange(2), np.zeros(2, dtype=bool)), first_part)
    assert out.within.tolist() == [-1, -1, 0] and n == 0


def test_the_second_map_alone():
    second = more.Outlines(squares((0, 0, 20), (100, 0, 9)), np.array([0, 1]), np.array([True, False]))
    out, n = more.fill(None, second, first_part)
    assert n == len(out) == 2 and out.source.tolist() == ['Google Open Buildings', 'Microsoft ML Buildings']
    none = more.Outlines(Polygons.empty(), np.zeros(0, np.int64), np.zeros(0, bool))
    assert more.fill(None, none, first_part)[1] == 0
    newest = buildings([(0, 0, 20)], 'OpenStreetMap')
    out, n = more.fill(newest, none, first_part)
    assert n == 0 and len(out) == 1


def _tile(rings, sources, sure, size, name):
    """A tile as `decode_layer` gives it: every ring is one building."""
    return types.SimpleNamespace(n=len(rings), extent=4096, xy=np.vstack(rings), ring_start=np.arange(len(rings) + 1) * 4,
                                 ring_feature=np.arange(len(rings)),
                                 attr=dict(bf_source=sources, confidence=sure, area_in_meters=size, geohash=name))


def test_a_building_at_the_edge_of_a_tile_comes_once(monkeypatch):
    ring = lambda x0, y0, x1, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    tiles = {
        (100, 100): _tile([ring(4000, 10, 4170, 90), ring(4090, 500, 4176, 600), ring(-80, 10, 60, 60), ring(200, 10, 260, 60),
                           ring(300, 10, 360, 60), ring(400, 10, 460, 60)],
                          ['google', 'microsoft', 'osm', 'google', 'google', 'microsoft'], [.9, None, None, .66, .71, None],
                          [50.0, 60.0, 5.0, 6.0, 7.0, 8.0], ['a', 'b', 'c', 'd', 'e', 'f']),
        (101, 100): _tile([ring(-80, 10, 74, 90), ring(-6, 500, 400, 600), ring(1000, 1000, 1100, 1100)],
                          ['google', 'microsoft', 'google'], [.9, None, .9], [50.0, 60.0, 9.0], ['a', 'b', 'a'])}

    class Archive(object):
        max_zoom = 15

        def __init__(self, url):
            if url == more.URLS[0]:
                raise net.SourceUnavailable('no answer')            # the second address is tried

        def read(self, wanted, zoom, progress):
            assert {(100, 100), (101, 100)} <= {tuple(t) for t in wanted}
            return {k: v for k, v in tiles.items()}
    monkeypatch.setattr(more, 'PMTiles', Archive)
    monkeypatch.setattr(more, 'decode_layer', lambda raw, layer, fields: raw)
    monkeypatch.setattr(more, 'tiles_for', lambda boxes, zoom: [(100, 100), (101, 100)])
    out = more.fetch(np.array([[0, 0, 1, 1.0]]))
    size = np.bincount(out.number)
    # `a` lies whole in the first tile; `b` in the second. Two buildings with one name, `a`, stay apart by their size.
    assert out.shapes.n == 6 and size.tolist().count(1) == 6
    assert (out.shapes.area > 0).all() and out.google.sum() == 4 and out.doubt.sum() == 1
    # A building that no tile has whole keeps all its parts, with one number.
    tiles[100, 100].xy[4:8] = ring(3000, 500, 4176, 600)
    tiles[101, 100].xy[4:8] = ring(-80, 500, 4176, 600)
    out = more.fetch(np.array([[0, 0, 1, 1.0]]))
    assert out.shapes.n == 7 and sorted(np.bincount(out.number))[-1] == 2


def test_the_area_holds_districts_that_the_layer_leaves_out():
    """Blocks of lots with streets, a district without any lots in the middle, and a lone lot far away."""
    lots = [(i * 100, j * 100, 80) for i in range(30) for j in range(30) if not (10 <= i < 20 and 10 <= j < 20)] + [(9000, 0, 60)]
    area = city.Area(squares(*lots))
    at = [(1500, 1500, 10), (92, 92, 6), (3050, 1000, 10), (5000, 100, 10), (9020, 20, 10), (0, 3500, 10)]
    assert area.holds(squares(*at)).tolist() == [True, True, False, False, True, False]
    boxes = area.boxes(UTM)
    assert (boxes[:, 0] < boxes[:, 2]).all() and (boxes[:, 1] < boxes[:, 3]).all() and len(boxes) < 12
    one = city.Area(squares((0, 0, 40)))                                # a single lot is an area too
    assert one.holds(squares((5, 5, 10), (2000, 0, 10))).tolist() == [True, False]


def a_city_with_a_bay():
    """Land around a bay that is open to the east, with a small hole, and buildings: on the land, in the hole and in the bay."""
    land = squares((0, 0, 800, 6000), (800, 0, 400, 2000), (800, 2600, 400, 3400), (1200, 0, 800, 6000), (2000, 0, 4000, 1000),
                   (2000, 5000, 4000, 1000))
    on_land = [(100 * i, 100 * j, 10) for i in range(8) for j in range(15)]
    in_the_hole = [(850 + 50 * i, 2300, 10) for i in range(7)]
    next_to_it = [(2100 + 150 * i, 3000, 10) for i in range(7)]
    others = [(2600, 2000, 10), (-60, 3000, 10), (3300, 3000, 10)]          # too far from the next one, outside, too far from the land
    return land, on_land, in_the_hole, next_to_it, others


def test_neighbourhoods_at_the_edge_of_a_layer_with_holes():
    land, on_land, in_the_hole, next_to_it, others = a_city_with_a_bay()
    area = city.Area(land)
    assert area.around(squares(*on_land)) is None                           # the layer has the whole city
    assert area.around(Polygons.empty()) is None
    around = area.around(squares(*on_land + in_the_hole))
    size = around.sum() * area.grid.cell ** 2 / 1e6
    assert 10 < size < 12 and not (around & area.cells).any()
    there = squares(*next_to_it + others)
    assert not area.holds(there).any()
    assert area.grow(there, around).tolist() == [True] * 7 + [False] * 3
    assert area.holds(squares(*on_land + in_the_hole)).all()


@pytest.fixture()
def maps(monkeypatch):
    """Both maps with a few buildings each. `fail` names the ones that do not answer."""
    fail, said = set(), []

    def flat(shapes, epsg):
        return shapes
    monkeypatch.setattr(city, '_flat', flat)

    def first(boxes, progress):
        if 'first' in fail:
            raise net.SourceUnavailable('no answer.')
        return buildings([(0, 0, 20), (100, 0, 20), (9999, 0, 9)], 'OpenStreetMap')

    def second(boxes, progress):
        if 'second' in fail:
            raise net.SourceUnavailable('no answer')
        if 'broken' in fail:
            raise IndexError('a new form')
        return more.Outlines(squares((0, 0, 19), (200, 0, 20)), np.array([0, 1]), np.array([True, True]))
    monkeypatch.setattr(overture, 'fetch', first)
    monkeypatch.setattr(more, 'fetch', second)
    bench = types.SimpleNamespace(joined=first_part, mended=lambda shapes: shapes)
    area = city.Area(squares((0, 0, 300)))
    return fail, said, lambda images=True: city.read_map(area, UTM, images, bench, said.append, lambda v: None)


def test_one_map_is_enough(maps):
    fail, said, read = maps
    assert len(read()) == 3 and said[-1] == 'A second map adds 1 building.'
    for name in ('second', 'broken'):
        fail.clear()
        fail.add(name)
        assert len(read()) == 2 and 'goes on without it' in said[-1]
    fail.clear()
    fail.add('first')
    assert len(read()) == 2 and said[-1] == 'The tool uses a second map with 2 buildings instead.'
    fail.add('second')
    assert read() is None and said[-1] == 'The tool draws all buildings from the satellite images.'
    with pytest.raises(net.SourceUnavailable):
        read(images=False)


def test_the_maps_are_read_again_for_the_edge(monkeypatch):
    """The second reading asks only for the surroundings, adds what touches the city, and may fail."""
    land, on_land, in_the_hole, next_to_it, others = a_city_with_a_bay()
    asked, said, fail = [], [], set()

    def first(boxes, progress):
        asked.append(boxes)
        if len(asked) == 2 and fail:
            raise fail.pop()
        return buildings(on_land + in_the_hole + next_to_it[:4] + others, 'OpenStreetMap')
    monkeypatch.setattr(city, '_flat', lambda shapes, epsg: shapes)
    monkeypatch.setattr(overture, 'fetch', first)
    monkeypatch.setattr(more, 'fetch', lambda boxes, progress: more.Outlines(squares(*next_to_it[3:]), np.arange(4), np.ones(4, dtype=bool)))
    bench = types.SimpleNamespace(joined=first_part, mended=lambda shapes: shapes)
    read = lambda: city.read_map(city.Area(land), UTM, True, bench, said.append, lambda v: None)
    out = read()
    assert len(out) == len(on_land + in_the_hole + next_to_it) and out.machine.sum() == 3
    assert said[-1] == 'Your layer leaves out whole neighbourhoods. The tool added those at its edge: 7 buildings.'
    assert len(asked) == 2 and asked[1][:, 0].min() > asked[0][:, 0].min()
    asked.clear()
    fail.add(net.TooLarge('too large'))
    assert len(read()) == len(on_land + in_the_hole)


def test_a_missing_height_is_that_of_the_buildings_around():
    shapes = squares(*[(i * 30, j * 30, 10) for i in range(20) for j in range(20)])
    height = np.where(shapes.x < X + 300, 6.0, 30.0)
    lost = np.zeros(400, dtype=bool)
    lost[[5, 390]] = True
    town = city.City(shapes, [''] * 400, np.full(400, draw.OWN), height, np.full(400, np.nan))
    out = city.nearby(town, np.where(lost, np.nan, height))
    assert np.isfinite(out).all() and out[5] < 13 and out[390] > 20 and (out[~lost] == height[~lost]).all()


def test_floors_and_heights_of_the_map():
    town = city.City(squares((0, 0, 9), (20, 0, 9), (40, 0, 9)), [''] * 3, np.zeros(3), np.array([20, np.nan, np.nan]),
                     np.array([np.nan, 4, np.nan]))
    got = town.recorded()
    assert got[0] == 20 and 12 <= got[1] <= 16 and np.isnan(got[2])
    assert city.number(1, 'building', 'buildings') == '1 building' and city.number(2500, 'building', 'buildings') == '2,500 buildings'
    assert issubclass(inputs.ToolError, Exception)


def test_a_tower_on_a_low_base():
    """Height, recorded floors, mean height from the parts, footprint."""
    nan = np.nan
    height, floors, mean, area = np.array([
        [30, 8, nan, 900], [108, 2, 28.6, 8600], [230, 8, nan, 3350], [60, 1, nan, 700], [12, 1, nan, 5000], [nan, 5, nan, 400],
        [40, nan, 20, 900], [100, nan, nan, 3000], [100, nan, nan, 1400], [20, nan, nan, 9000], [nan, 20, nan, 6000],
        [nan, nan, nan, 6000]]).T
    use, part = city.towers(height, floors, mean, area)
    assert [v if v == v else None for v in use] == [8, None, None, None, 1, 5, None, None, None, None, 20, None]
    assert part == pytest.approx([1, 28.6 / 108, 0.515, 1, 1, 1, 0.5, 0.625, 1, 1, 0.518, 1], abs=0.01)
    town = city.City(squares(*[(0, 0, 10)] * 4), [''] * 4, None, None, np.array([10, 2, 0.5, nan]), np.array([0.3, 0.2, 0.2, 1]))
    assert [v if v == v else None for v in town.mean_floors()] == [3, 1, 0.5, None]
