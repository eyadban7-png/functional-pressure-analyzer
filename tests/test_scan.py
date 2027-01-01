import os
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from fpa import engine, scan, vision
from fpa.shapes import Polygons, from_lists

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


@needs_model
@pytest.mark.parametrize('device', ['numpy', 'processor', 'card'])
def test_every_way_to_run_the_model_gives_the_same_answer(monkeypatch, device):
    """The AI engine of Windows on the processor or the graphics card, and the slow way with plain arrays."""
    monkeypatch.setenv('FPA_ENGINE', device)
    try:
        net = engine.best()
    except Exception as e:
        pytest.skip('not on this computer: %s' % e)
    if device != 'numpy' and isinstance(net, vision.Model):
        pytest.skip('not on this computer')
    images = np.random.default_rng(4).normal(size=(4, 8, 32, 32)).astype(np.float32)
    usable = np.random.default_rng(5).random((4, 32, 32)) < 0.9
    got, want = (n.run(images, usable, [range(2), range(4)]) for n in (net, vision.Model()))
    for (a, b), (c, d) in zip(got, want):
        assert np.abs(a - c).max() < 0.02 and np.abs(b - d).max() < 0.02 * max(d.max(), 10)
    net.close()


def test_the_model_gives_its_memory_back(monkeypatch):
    """The tool runs inside ArcGIS Pro, which stays open: what a run keeps is missing in the next one."""
    class Net(object):
        open = True

        def close(self):
            self.open = False
    made = []
    monkeypatch.setattr(engine, 'best', lambda: made.append(Net()) or made[-1])
    with engine.opened() as net:
        assert net is made[0] and net.open
    assert not net.open
    with pytest.raises(KeyboardInterrupt), engine.opened() as net:
        raise KeyboardInterrupt                              # the user pressed Cancel
    assert len(made) == 2 and not net.open
    mine = Net()
    with engine.opened(mine) as net:
        assert net is mine
    assert mine.open and len(made) == 2                      # it belongs to the caller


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
    bare = scan.bare([(sand, seen), (sand, seen)])
    assert bare[50:90, 40:80].all() and bare.sum() < 1.3 * 60 * 60
    assert not scan.bare([(sand, seen), (town, seen)]).any()                # one image shows buildings
    assert not scan.bare([(sand, ~seen)]).any()                              # clouds say nothing
    corner = (scan.BLOCK - scan.EDGE, scan.BLOCK - scan.EDGE)               # a part of the second block both ways
    placed = scan._place(bare, corner, (1, 1))
    assert placed.shape == (scan.BLOCK,) * 2 and (placed[:88, :88] == bare[scan.EDGE:, scan.EDGE:]).all() and not placed[88:].any()


KEY = 'T', 32637, 500000.0, 4000000.0


def _houses(boxes):
    """Rectangles given as west, north, width and depth in metres from the corner of the tile."""
    return from_lists([[[np.array([[x, y - d], [x + w, y - d], [x + w, y], [x, y]]) + KEY[2:]]] for x, y, w, d in boxes])


def _survey(share, year=None, tall=9.0, known=None, flat=None, sun=40, since=None):
    """A survey of one block from the building share of each cell."""
    out, n = scan.Survey(KEY[1]), scan.BLOCK * vision.FINE
    full = lambda v: np.pad(np.asarray(v, np.float32), [(0, n - k) for k in np.shape(v)], mode='constant')
    small = np.zeros((scan.BLOCK, scan.BLOCK), dtype=bool)
    out.keep(KEY, (0, 0), full(share), full(share if year is None else year), np.full((n, n), tall, np.float32),
             np.ones((n, n), dtype=bool) if known is None else known, small if flat is None else flat, small.astype(np.uint8),
             np.full(small.shape, 100, np.uint8), *(since or (small.astype(np.uint8), np.full(small.shape, 100, np.uint8))))
    out.scenes[KEY] = [types.SimpleNamespace(tile='T', day='2026-12-18', sun_height=sun)]
    return out


def test_what_the_survey_says_of_a_building():
    share, year = np.zeros((200, 400)), np.zeros((200, 400))
    share[40:60, 40:60] = year[40:60, 40:60] = 0.9
    share[40:60, 100:120] = 0.8                                                 # it is new
    known = np.ones((4096, 4096), dtype=bool)
    known[:, 200:] = False
    flat = np.zeros((1024, 1024), dtype=bool)
    flat[30:40] = True
    seen = _survey(share, year, 12.0, known, flat).measure(_houses([
        (100, -100, 50, 50), (250, -100, 50, 50), (100, -300, 50, 50), (600, -100, 50, 50), (125, -100, 50, 50)]))
    assert seen.cells.tolist() == [400, 400, 400, 0, 400]
    assert seen.now == pytest.approx([0.9, 0.8, 0, np.nan, 0.45], abs=0.01, nan_ok=True)
    assert seen.year == pytest.approx([0.9, 0, 0, np.nan, 0.45], abs=0.01, nan_ok=True)
    assert seen.height[[0, 1, 4]] == pytest.approx([12, 12, 12], abs=0.6) and np.isnan(seen.height[[2, 3]]).all()
    assert seen.flat.tolist() == [0, 0, 1, 0, 0] and seen.peak[4] == pytest.approx(0.9, abs=0.01)


def test_the_survey_is_moved_onto_the_land():
    """The images lie 5 m south and 7.5 m east of the lots. Where nothing is built, the survey moves like the places around."""
    draw = np.random.default_rng(3)
    x, y = np.meshgrid(np.arange(40, 1900, 40), np.arange(-40, -1900, -45))
    x, y = x.ravel() + draw.uniform(0, 6, x.size), y.ravel() + draw.uniform(0, 6, x.size)
    houses = _houses(zip(x, y, draw.uniform(16, 28, x.size), draw.uniform(16, 30, x.size)))
    share = np.zeros((800, 800), dtype=np.float32)
    grid = scan._grid(KEY, (0, 0), share.shape)
    share[grid.cover(houses.xy, houses.ring_start, houses.owner)] = 0.9
    shown = np.roll(share, (2, 3), axis=(0, 1))
    survey = _survey(shown)
    before = survey.measure(houses).now.mean()
    move = survey.line_up(houses)
    after = survey.measure(houses).now.mean()
    assert before < 0.75 and after > 0.88 and move == pytest.approx(7.5, abs=0.5)
    straight = _survey(share)
    assert straight.line_up(houses) == 0 and (straight.raw(KEY, (0, 0), 0)[:800, :800] == _survey(share).raw(KEY, (0, 0), 0)[:800, :800]).all()
    assert _survey(share * 0).line_up(houses) == 0


def test_the_survey_is_read_in_another_zone():
    """The buildings are kept in the zone of the land, the images in the zone of their tile."""
    share = np.zeros((200, 200))
    share[40:60, 40:60] = 0.9
    survey = _survey(share)
    survey.epsg = 32636
    house = _houses([(100, -100, 50, 50)])
    moved = Polygons(scan._moved(house.xy, 32637, 32636), house.ring_start, house.owner, 1)
    assert survey.measure(moved).now[0] == pytest.approx(0.9, abs=0.03)


def test_alike_tells_an_unchanged_place_from_a_changed_one():
    town, other = _town(), _town(seed=9)
    brighter = (town * 1.2 + 100).astype(np.uint16)
    assert scan.alike(town[:3], brighter[:3])[20:100, 20:100].min() > 0.99
    assert np.median(scan.alike(town[:3], other[:3])[20:100, 20:100]) < 0.4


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


def _seen(n, **values):
    out = scan.Seen(n)
    for name, v in values.items():
        setattr(out, name, np.array(v, dtype=float))
    return out


def test_which_buildings_are_gone(monkeypatch):
    """Flat ground: gone. Hardly seen now: gone only when older images showed the building, and the place changed or no image
    of the whole year shows anything."""
    names = ['flat', 'flat but seen', 'demolished', 'never seen', 'place unchanged', 'small', 'stands', 'nothing all year',
             'nothing, and little before', 'in shadow']
    cells = np.array([80, 80, 80, 80, 80, 20, 80, 80, 80, 80]) * 1.0                    # 6.25 m2 each
    seen = _seen(len(names), flat=[1, 1, 0, 0, 0, 0, 0, 0, 0, 0], now=[0.3, 0.9, 0.01, 0.01, 0.01, 0.01, 0.8, 0, 0, 0], cells=cells,
                 weight=np.array([0.3, 0.9, 0.3, 0.3, 0.3, 0.3, 0.8, 0, 0, 0]) * cells)
    shapes, asked = _houses([(1000 + 200 * i, -5000, 20, 25) for i in range(len(names))]), []

    def then(net, pool, key, cores, now, shapes, mine, empty, r, c, epsg, progress):
        asked.extend(names[i] for i in mine)
        was = np.array([0, 0, 0.8, 0.02, 0.8, 0.8, 0.8, 0.8, 0.4, 0.8]) * cells
        return was, np.where(np.array(names) == 'in shadow', 0, cells), np.array([1, 1, 0.1, 0.1, 0.9, 0.1, 0.1, 0.9, 0.9, 0.1])
    monkeypatch.setattr(scan, '_then', then)
    gone = scan.gone(_survey(np.zeros((9, 9))), shapes, seen, net='a model')
    assert asked == ['demolished', 'never seen', 'place unchanged', 'nothing all year', 'nothing, and little before', 'in shadow']
    assert [n for n, out in zip(names, gone) if out] == ['flat', 'demolished', 'nothing all year']


def test_razed_land():
    """A district was pulled down since the older image. The outlines on it are gone, whoever drew them, but not a new building
    that people have drawn there, and nothing in the part of the town that stands."""
    n = scan.BLOCK
    then = _town(n + 60, n + 60)[:, :n, :n]
    now = (then * 1.1 + 50).astype(np.uint16)
    noise = np.random.default_rng(5).normal(0, 60, size=(4, 60, 60))
    now[:4, 100:160, 100:160] = (3000 + noise).astype(np.uint16)                            # rubble
    sky = np.ones((n, n), dtype=bool)
    clouds = sky.copy()
    clouds[:, 130:] = False
    haze = (0.3 * now + 2500 + np.random.default_rng(6).normal(0, 60, size=now.shape)).astype(np.uint16)
    since = scan._since([(haze[:4], sky), (now[:4], sky)], [(then[:4], clouds), (then[:4], sky)])  # haze on the newest day, and
    alone = scan._since([(haze[:4], sky)], [(then[:4], sky)])                                      # clouds in an older image
    assert np.median(alone[1][:90]) < 40 and np.median(since[1][:90]) > 90
    fine = n * vision.FINE
    share = np.full((fine, fine), 0.4)
    share[520:528, 520:528] = 0.55
    survey = _survey(share, since=since)
    shapes = _houses([(1200, -1200, 20, 20), (1500, -1500, 20, 20), (1300, -1300, 20, 20), (400, -400, 20, 20), (1200, -400, 20, 20)])
    seen = survey.measure(shapes)
    assert (seen.lost[:3] > 0.8).all() and (seen.kept[:3] < 0.5).all()
    assert (seen.lost[3:] < -1).all() and np.allclose(seen.kept[3:], 1, atol=0.1)
    assert scan.razed(seen, *scan.RAZED[0]).tolist() == [True, True, True, False, False]
    assert scan.razed(seen, *scan.RAZED[1]).tolist() == [False] * 5                         # people: hardly anything may be seen
    seen.now[1:] = 0.05
    both = scan.gone(survey, shapes, seen, np.array([True, False, True, True, False]), net='a model')
    assert both.tolist() == [True, True, True, False, False]
    assert survey.read(KEY, (0, 0))[3][410:630, 410:630].mean() > 0.9 and not survey.read(KEY, (0, 0))[3][:390].any()
    nothing = scan._since([(now[:4], sky)], [])                                             # no older image: nothing is razed
    assert not scan.razed(_survey(share, since=nothing).measure(shapes), *scan.RAZED[0]).any()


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
    cells = np.full(4, 80.0)
    seen = _seen(4, now=[0.01] * 4, cells=cells, weight=np.array([year, year, year, 0.0]) * cells)
    shapes = _houses([(1000 + 200 * i, -5000, 20, 25) for i in range(len(names))])
    scene = lambda day: types.SimpleNamespace(tile='T', day=day, sun_height=sun)
    then, now = scene('2020-12-20'), scene('2026-12-18')
    survey = _survey(np.zeros((9, 9)))
    survey.scenes[KEY] = [now]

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
    found = scan.gone(survey, shapes, seen, net='a model')
    assert [n for n, left_out in zip(names, found) if left_out] == gone


def test_grown():
    """A recorded height gives way to the image only for the tallest building of a place."""
    names = ['grew', 'a little taller', 'beside a tower', 'the tower', 'small', 'hardly seen', 'no record',
             'beside an unknown tower', 'unknown tower']
    x = [0, 500, 1000, 1050, 1500, 2000, 2500, 4000, 4050.0]
    record = np.array([12, 12, 12, 90, 12, 12, np.nan, 12, np.nan])
    shapes = _houses([(a, 0, 14 if n == 'small' else 32, 32) for a, n in zip(x, names)])
    seen = _seen(len(names), height=[40, 24, 40, 80, 40, 40, 40, 40, 60.0], now=[0.3 if n == 'hardly seen' else 0.9 for n in names])
    assert [n for n, yes in zip(names, scan.grown(shapes, record, seen)) if yes] == ['grew']
    assert not scan.grown(_houses([(0, 0, 5, 5)]), record[:1], _seen(1)).any()


def _sunny(towers, sun_height=30.0, sun_direction=180.0, cloudy=False):
    """An image of light land. Every tower (row, column, half width, height) throws a dark shadow to the north."""
    light = np.full((900, 1200), 3000, np.uint16)
    for r, c, half, height in towers:
        long = height / np.tan(np.radians(sun_height)) / 10
        light[int(r - half - long):r - half, c - half:c + half] = 600
    kind = np.full((450, 600), 9 if cloudy else 5, np.uint8)
    scene = types.SimpleNamespace(sun_height=sun_height, sun_direction=sun_direction, day='2026-12-20', light=light, kind=kind)
    return scene


def _read_sunny(monkeypatch):
    monkeypatch.setattr(scan.sentinel, 'read_band', lambda s, name, step, r0, r1, c0, c1: (
        s.light[r0:r1, c0:c1] if name == 'nir' else s.kind.repeat(2, axis=0).repeat(2, axis=1)[r0:r1, c0:c1]))
    monkeypatch.setattr(scan.sentinel, 'without_offset', lambda s, bands, usable: bands.astype(float))


def test_a_recorded_height_that_was_never_built(monkeypatch):
    """Two towers of 300 m on the map. The images show both far too low, but only one of them throws no shadow."""
    _read_sunny(monkeypatch)
    names = ['built', 'planned', 'planned, but the image sees it high', 'a low record', 'a mast']
    place = [(500, c) for c in (200, 400, 600, 800, 1000)]
    size = [40, 40, 40, 40, 10]
    record = np.array([300, 300, 300, 100, 300.0])
    shapes = _houses([(c * 10 - s / 2, -r * 10 - s / 2, s, s) for (r, c), s in zip(place, size)])
    seen = _seen(5, height=[60, 60, 200, 30, 20.0])
    survey = _survey(np.zeros((9, 9)))
    clear = _sunny([(500, 200, 2, 300)])
    survey.scenes[KEY] = [clear] * 3
    assert [n for n, no in zip(names, scan.unbuilt(survey, shapes, record, seen)) if no] == ['planned']
    # One image is not enough, clouds tell nothing, and a high sun throws a shadow too short to tell.
    for scenes in ([clear], [clear, _sunny([], cloudy=True)], [_sunny([], sun_height=80.0)] * 3, []):
        survey.scenes[KEY] = scenes
        assert not scan.unbuilt(survey, shapes, record, seen).any()


def test_date_text():
    assert scan.date_text('2026-12-05') == '5 December 2026'
