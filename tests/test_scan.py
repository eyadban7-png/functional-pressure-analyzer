import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from fpa import model, scan, vision

needs_model = pytest.mark.skipif(not os.path.exists(vision.FILE), reason='the image model is not built')


@needs_model
def test_model_output_has_the_right_shape_and_range():
    net = vision.Model()
    images = np.random.default_rng(1).normal(size=(3, 8, 32, 48)).astype(np.float32)
    share, height = net.run(images, np.ones((3, 32, 48), dtype=bool))
    assert share.shape == height.shape == (128, 192)
    assert (share >= 0).all() and (share <= 1).all() and (height >= 0).all() and np.isfinite(height).all()


@needs_model
def test_cloudy_pixels_do_not_matter():
    """Whatever stands in a pixel marked as cloud, the answer stays the same."""
    net, r = vision.Model(), np.random.default_rng(2)
    bands, usable = r.integers(200, 4000, size=(2, 6, 32, 32)), np.ones((2, 32, 32), dtype=bool)
    usable[0, 8:20, 8:20] = False
    other = bands.copy()
    other[0][:, 8:20, 8:20] = 9000
    sun = (0.8, 1.1)
    one, two = (net.run(np.stack([vision.prepare(b, u, sun) for b, u in zip(x, usable)]), usable) for x in (bands, other))
    assert np.allclose(one[0], two[0]) and np.allclose(one[1], two[1])


@needs_model
def test_groups_of_images_give_the_same_answer_as_separate_runs():
    net = vision.Model()
    images = np.random.default_rng(4).normal(size=(4, 8, 32, 32)).astype(np.float32)
    usable = np.random.default_rng(5).random((4, 32, 32)) < 0.9
    now, year = net.run(images, usable, [range(2), range(4)])
    assert np.allclose(now, net.run(images[:2], usable[:2])) and np.allclose(year, net.run(images, usable))


def test_shadow_points_away_from_the_sun():
    class Morning(object):
        sun_height, sun_direction = 45.0, 90.0           # sun in the east
    east, north = vision.shadow(Morning)
    assert east == pytest.approx(-1) and north == pytest.approx(0, abs=1e-9)


def _mask(rows, cols, turn=0.0, half=(16.0, 8.0)):
    y, x = np.mgrid[:rows, :cols]
    x, y = (x + 0.5 - cols / 2) * scan.CELL, (rows / 2 - y - 0.5) * scan.CELL
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    return (np.abs(x * c + y * s) <= half[0]) & (np.abs(-x * s + y * c) <= half[1])


@pytest.mark.parametrize('turn', [0, 20, 45, 70])
def test_a_simple_building_becomes_a_rectangle(turn):
    mask = _mask(30, 30, turn)
    shape = scan.outline(mask, model.Grid(0, 75, scan.CELL, 30, 30))
    assert len(shape) == 1 and len(shape[0]) == 1 and len(shape[0][0]) == 4
    assert abs(model._ring_area(shape[0][0])) == pytest.approx(mask.sum() * scan.CELL ** 2, rel=0.01)
    assert shape[0][0].mean(axis=0) == pytest.approx([37.5, 37.5], abs=1.5)


def test_an_l_shaped_building_keeps_its_form():
    mask = np.zeros((40, 40), dtype=bool)
    mask[5:35, 5:13] = mask[27:35, 5:35] = True
    shape = scan.outline(mask, model.Grid(0, 100, scan.CELL, 40, 40))
    ring = shape[0][0]
    assert 6 <= len(ring) <= 14
    assert abs(model._ring_area(ring)) == pytest.approx(mask.sum() * scan.CELL ** 2, rel=0.08)


def test_simplify_keeps_the_corners():
    line = np.r_[np.column_stack([np.arange(0, 50), np.zeros(50)]), np.column_stack([np.full(30, 50), np.arange(0, 30)]),
                 np.column_stack([np.arange(50, 0, -1), np.full(50, 30)]), np.column_stack([np.zeros(30), np.arange(30, 0, -1)])]
    ring = scan.simplify(line.astype(float), 2.0)
    assert len(ring) == 4 and abs(model._ring_area(ring)) == pytest.approx(1500, rel=0.01)


def test_choose_takes_the_newest_clear_images_and_one_from_every_season_before(monkeypatch):
    class Scene(object):
        def __init__(self, day, clear):
            self.day, self.clear = day, clear
    monkeypatch.setattr(scan.sentinel, 'clear', lambda s, r0, r1, c0, c1: np.random.default_rng(1).random(
        ((r1 - r0) // 2, (c1 - c0) // 2)) < s.clear)
    pool, cores = ThreadPoolExecutor(2), [(512, 256), (1024, 768)]
    scenes = [Scene(*x) for x in (('2026-12-20', 0.1), ('2026-12-15', 1), ('2026-12-10', 0.5), ('2026-12-05', 0.97),
                                  ('2026-11-30', 1), ('2026-11-25', 1), ('2026-09-16', 0.6), ('2026-09-11', 1),
                                  ('2026-06-13', 0.7), ('2026-06-08', 0.3), ('2026-03-01', 0.4))]
    now, before = scan.choose(pool, scenes, cores, look_at=3)
    assert [s.day for s in now] == ['2026-12-15', '2026-12-05', '2026-11-30']
    assert [s.day for s in before] == ['2026-09-11', '2026-06-13']      # spring has no image that is clear enough
    now, before = scan.choose(pool, scenes[:3], cores)
    assert [s.day for s in now] == ['2026-12-15', '2026-12-10'] and before == []


def _town(rows=120, cols=120, seed=3):
    """Six bands of a built place: light roofs, dark shadows and streets."""
    r = np.random.default_rng(seed)
    light = np.kron(r.choice([600, 1500, 3200], size=(rows // 3, cols // 3)), np.ones((3, 3)))
    return np.stack([light * k for k in (0.8, 0.9, 1.0, 1.3, 1.2, 1.1)]).astype(np.uint16)


def test_flat_ground_is_bare_and_a_town_is_not():
    seen = np.ones((120, 120), dtype=bool)
    town = _town()
    sand = town.copy()
    sand[:, 40:100, 30:90] = 2600 + np.random.default_rng(1).normal(0, 25, size=(60, 60))
    corner = (scan.BLOCK - scan.EDGE, scan.BLOCK - scan.EDGE)               # a part of the second block both ways
    bare = scan._bare([(sand, seen), (sand, seen)], corner, (1, 1))
    assert bare.shape == (scan.BLOCK * vision.FINE,) * 2
    f, e = vision.FINE, scan.EDGE
    inside = bare[(50 - e) * f:(90 - e) * f, (40 - e) * f:(80 - e) * f]
    assert inside.all() and bare.sum() < 1.3 * 60 * 60 * f * f
    assert not scan._bare([(sand, seen), (town, seen)], corner, (1, 1)).any()     # one image shows buildings
    assert not scan._bare([(sand, ~seen)], corner, (1, 1)).any()                   # clouds say nothing


def test_alike_tells_an_unchanged_place_from_a_changed_one():
    town, other = _town(), _town(seed=9)
    brighter = (town * 1.2 + 100).astype(np.uint16)
    assert scan._alike(town[:3], brighter[:3])[20:100, 20:100].min() > 0.99
    assert np.median(scan._alike(town[:3], other[:3])[20:100, 20:100]) < 0.4


def test_own_change_ignores_what_changed_next_door():
    r = np.random.default_rng(3)
    old = _town(90, 90).astype(float)
    new = old * 1.1 + 40 + r.normal(0, 30, size=old.shape)
    new[:, 43:48, 38:43] = old[:, 43:48, 38:43] * 1.1 + 40
    new[:, 36:42, 44:52] = 5200                                             # a new white roof 60 m away
    assert scan._own_change(new, old, 45, 40) < scan.CHANGED / 2
    new[:, 43:48, 38:43] = 4500                                             # now the place itself
    assert scan._own_change(new, old, 45, 40) > 2 * scan.CHANGED
    other = _town(90, 90, seed=9)                                           # a whole new district: most places changed
    assert np.median([scan._own_change(other, old, k, 88 - k) for k in range(4, 88, 6)]) > scan.CHANGED
    assert np.isfinite(scan._own_change(np.full((3, 90, 90), 700), np.full((3, 90, 90), 700), 2, 88))


def test_which_buildings_are_gone(monkeypatch):
    """Flat ground: gone. Hardly seen now: gone only when older images showed the building, and the place changed or no image
    of the whole year shows anything."""
    names = ['flat', 'flat but seen', 'demolished', 'never seen', 'place unchanged', 'small', 'no jobs there', 'stands',
             'nothing all year', 'nothing, and little before', 'in shadow']
    out = scan.Result(len(names))
    out.flat = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0.0])
    out.share = np.array([0.3, 0.9, 0.01, 0.01, 0.01, 0.01, 0.01, 0.8, 0, 0, 0])
    out.cells = np.array([80, 80, 80, 80, 80, 20, 80, 80, 80, 80, 80]) * 1.0           # 6.25 m2 each
    out.sure = np.array([0.3, 0.9, 0.3, 0.3, 0.3, 0.3, 0.3, 0.8, 0, 0, 0]) * out.cells
    out.land = np.array([1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1.0])
    ring = np.array([[0, 0], [20, 0], [20, 25], [0, 25.0]])
    xy = np.vstack([ring + [500000 + 1000 + 200 * i, 4000000 - 5000] for i in range(len(names))])
    asked = []

    def then(net, pool, key, cores, now, xy, ring_start, owner, mine, empty, r, c, epsg, progress):
        asked.extend(names[i] for i in mine)
        was = np.array([0, 0, 0.8, 0.02, 0.8, 0.8, 0.8, 0.8, 0.8, 0.4, 0.8]) * out.cells
        cells = np.where(np.array(names) == 'in shadow', 0, out.cells)
        return was, cells, np.array([1, 1, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.9, 0.9, 0.1])
    monkeypatch.setattr(scan, '_then', then)
    newest = type('Scene', (), dict(sun_height=40))
    scan._look_back(out, None, None, {('T', 32637, 500000.0, 4000000.0): [newest]}, xy, np.arange(0, len(xy) + 1, 4),
                    np.arange(len(names)), 32637, lambda v: None)
    assert asked == ['demolished', 'never seen', 'place unchanged', 'nothing all year', 'nothing, and little before', 'in shadow']
    assert [n for n, gone in zip(names, out.gone) if gone] == ['flat', 'demolished', 'nothing all year']


def test_the_next_block_is_read_ahead_and_in_order():
    begun = []

    def work(item):
        begun.append(item)
        if item == 2:
            raise ValueError('lost')
        return item * 10
    got = []
    for item, result in scan._ahead(work, range(5)):
        assert item + 2 >= len(begun)                       # never more than the one after this
        got.append('lost' if item == 2 and result.exception() else result.result())
    assert got == [0, 10, 'lost', 30, 40] and begun == [0, 1, 2, 3, 4]
    blocks = scan._ahead(work, range(5))
    next(blocks)
    blocks.close()                                          # the user cancels: the rest is not read
    assert max(begun[5:]) <= 1


def test_images_with_a_low_sun_are_left_out():
    scenes = [type('Scene', (), dict(sun_height=h)) for h in (6.5, 40, None, 9.9, 10)]
    assert scan._bright(scenes) == [scenes[1], scenes[2], scenes[4]]
    assert scan._bright(scenes[:1]) == scenes[:1]           # better than nothing


@pytest.mark.parametrize('sun, year, gone', [
    (28, 0.3, ['demolished', 'place unchanged, nothing all year']),
    (28, 0.8, ['demolished', 'place unchanged, nothing all year']),           # it stood there until some months ago
    (12, 0.3, ['demolished', 'place unchanged, nothing all year']),
    (12, 0.8, ['place unchanged, nothing all year'])])                        # it may only be hidden by a long shadow
def test_a_building_in_the_shadow_of_a_tower_is_not_gone(monkeypatch, sun, year, gone):
    """All stood there some years ago and are hardly seen now. The images tell only of two of them that they are gone."""
    names = ['demolished', 'in deep shadow now', 'place unchanged', 'place unchanged, nothing all year']
    old, new = _town(660, 660), _town(660, 660, seed=9)
    new[:, 491:506, 114:129] = 150                                          # the middles lie in row 498, column 101, 121, 141
    new[:, 488:509, 131:172] = old[:, 488:509, 131:172]
    out = scan.Result(len(names))
    out.share, out.cells, out.land = np.full(4, 0.01), np.full(4, 80.0), np.ones(4)
    out.sure = np.array([year, year, year, 0.0]) * out.cells
    ring = np.array([[0, 0], [20, 0], [20, 25], [0, 25.0]])
    xy = np.vstack([ring + [500000 + 1000 + 200 * i, 4000000 - 5000] for i in range(len(names))])
    scene = lambda day: type('Scene', (), dict(tile='T', day=day, sun_height=sun))
    then, now = scene('2020-12-20'), scene('2026-12-18')

    def read(pool, scenes, cores, size=scan.CORE, some=None):
        (r0, c0), (r1, c1) = np.min(cores, axis=0), np.max(cores, axis=0) + size
        part = [np.pad(new if s is now else old, ((0, 0), (scan.EDGE,) * 2, (scan.EDGE,) * 2), mode='edge')[
            :some, r0:r1 + 2 * scan.EDGE, c0:c1 + 2 * scan.EDGE] for s in scenes]
        return [(p, np.ones(p.shape[1:], dtype=bool)) for p in part], (r0 - scan.EDGE, c0 - scan.EDGE)
    side = scan.BLOCK * vision.FINE
    built = np.ones((side, side), np.float32)
    monkeypatch.setattr(scan, '_read', read)
    monkeypatch.setattr(scan, '_answer', lambda *a: (built, built, built, built > 0))
    monkeypatch.setattr(scan.sentinel, 'search', lambda *a, **k: [then])
    monkeypatch.setattr(scan.sentinel, 'clear', lambda s, r0, r1, c0, c1: np.ones(((r1 - r0) // 2, (c1 - c0) // 2)))
    with ThreadPoolExecutor(2) as pool:
        scan._look_back(out, None, pool, {('T', 32637, 500000.0, 4000000.0): [now]}, xy, np.arange(0, len(xy) + 1, 4),
                        np.arange(len(names)), 32637, lambda v: None)
    assert [n for n, left_out in zip(names, out.gone) if left_out] == gone


def test_only_clear_buildings_are_drawn():
    """A group of cells becomes a building when the model is sure now and over the year, on job land, off the map."""
    side = scan.BLOCK * vision.FINE
    share, year, tall = (np.zeros((side, side), np.float32) for _ in range(3))
    land = type('Land', (), dict(xy=np.array([[0, 0], [2000, 0], [2000, -1000], [0, -1000.0]]), ring_start=np.array([0, 4]),
                                 owner=np.array([0])))
    spots = {'clear': (0, 0.9, 0.85), 'only now': (1, 0.9, 0.4), 'unsure': (2, 0.6, 0.6), 'on the map': (3, 0.9, 0.9),
             'flat ground': (4, 0.9, 0.9), 'no job land': (5, 0.9, 0.9), 'lawn': (6, 0.9, 0.9), 'dark street': (7, 0.9, 0.9)}
    flat = np.zeros((side, side), dtype=bool)
    winter, summer = np.full((2, 6, 160, 130), 2000.0)
    summer[3, 10:14, 100:105] = 3600                                    # the lawn is green in one image only
    winter[:, 10:14, 115:120], summer[:, 10:14, 115:120] = 700, 700
    view = [(bands, np.ones((160, 130), dtype=bool)) for bands in (winter, winter, summer)]
    for name, (k, now, all_year) in spots.items():
        box = slice(40, 56), slice(40 + 60 * k, 60 + 60 * k)            # 40 x 50 m
        if name == 'no job land':
            box = slice(600, 616), slice(40, 60)
        share[box], year[box], tall[box] = now, all_year, 21
        flat[box] = name == 'flat ground'
    west = (40 + 60 * 3) * scan.CELL
    xy = np.array([[west, -100], [west + 50, -100], [west + 50, -140], [west, -140.0]])
    out = scan.Result(1)
    scan._compare(out, (share, year, tall, np.ones((side, side), dtype=bool)), flat, ('T', 32637, 0.0, 0.0), (0, 0), 32637, land,
                  xy, np.array([0, 4]), np.array([0]), view, (0, 0))
    assert len(out.shapes) == 1 and out.tall == [pytest.approx(21)]
    assert out.shapes[0][0].mean(axis=0) == pytest.approx([125, -120], abs=2)
    assert abs(model._ring_area(out.shapes[0][0])) == pytest.approx(2000, rel=0.02)
    assert out.cells[0] == pytest.approx(320) and out.share[0] / out.cells[0] > 0.8
    # Without a building map all buildings come from the images, so less certain ones are drawn too.
    alone = scan.Result(0)
    scan._compare(alone, (share, year, tall, np.ones((side, side), dtype=bool)), flat, ('T', 32637, 0.0, 0.0), (0, 0), 32637,
                  land, np.zeros((0, 2)), np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int64), view, (0, 0))
    assert len(alone.shapes) == 5                       # also the unsure one, the one of the map, the green and the dark one


def test_grown():
    """A recorded height gives way to the image only for the tallest building of a place."""
    names = ['grew', 'a little taller', 'beside a tower', 'the tower', 'small', 'hardly seen', 'no record', 'gone tower',
             'grew beside the gone tower', 'near a drawn tower', 'beside an unknown tower', 'unknown tower']
    x = np.array([0, 500, 1000, 1050, 1500, 2000, 2500, 3000, 3050, 3500, 4000, 4050.0])
    record = np.array([12, 12, 12, 90, 12, 12, np.nan, 80, 12, 12, 12, np.nan])
    seen = scan.Result(len(names))
    seen.height = np.array([40, 24, 40, 80, 40, 40, 40, np.nan, 40, 40, 40, 60.0])
    seen.share = np.where(np.array(names) == 'hardly seen', 0.3, 0.9)
    seen.gone = np.array(names) == 'gone tower'
    seen.shapes, seen.tall = [(np.array([[3530, 0], [3560, 0], [3560, 30], [3530, 30.0]]),)], [70.0]
    area = np.where(np.array(names) == 'small', 200.0, 1000.0)
    out = scan.grown(area, x, np.zeros(len(x)), record, seen)
    assert [n for n, yes in zip(names, out) if yes] == ['grew', 'grew beside the gone tower']
    assert not scan.grown(area[:2] * 0, x[:2], x[:2], record[:2], scan.Result(2)).any()


def test_date_text():
    assert scan.date_text('2026-12-05') == '5 December 2026'
