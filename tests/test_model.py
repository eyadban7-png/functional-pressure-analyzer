import numpy as np
import pytest

from fpa import classify, model


@pytest.fixture(scope='module')
def tables():
    sectors, uses = classify.load_sectors(), classify.load_uses()
    return sectors, uses, list(uses), list(uses.values())


def test_buildings_are_shared_between_pieces_of_land():
    building, footprint = np.array([0, 0, 1, 1, 2, 2, 3, 4, 4]), np.array([100.0] * 5)
    area = np.array([60, 60, 50, 50, 100, 60, 95, 97, 5], dtype=float)
    x = np.array([0, 0, 0, 10, 0, 20, 0, 0, 40], dtype=float)
    square = lambda a: 4 * np.sqrt(a)
    counted, keep, entire = model.counted_area(
        building, area, square(area), x, x, np.ones(9, dtype=int), footprint, square(footprint))
    assert counted[:2] == pytest.approx([30, 30])           # the same land twice: 60 m2 count once
    assert counted[2:4] == pytest.approx([50, 50])          # two halves of one building
    assert counted[4:6] == pytest.approx([62.5, 37.5])      # land that overlaps: never more than the building
    assert counted[6] == pytest.approx(100)                 # almost wholly inside: counted in full
    assert counted[7:] == pytest.approx([100, 0]) and keep.tolist() == [True] * 8 + [False]
    assert entire.tolist() == [False] * 6 + [True, True, False]
    # Three offices and a shop with the same shape: the building is three quarters offices.
    part, whole = np.array([8000.0, 8000]), np.array([10000.0])
    counted = model.counted_area(np.zeros(2, dtype=int), part, square(part), x[:2], x[:2], np.array([3, 1]), whole, square(whole))[0]
    assert counted == pytest.approx([6000, 2000])


@pytest.mark.parametrize('building, parts, counted', [
    ((10, 20), [(8.8, 20), (1.2, 20)], [200, 0]),                       # the maps do not fit exactly: the strip goes back
    ((10, 20), [(6, 20), (4, 20)], [120, 80]),                          # a real part of the building
    ((2.4, 60), [(2.4, 20), (2.4, 20), (2.4, 20)], [48, 48, 48]),       # the building itself is narrow
    ((60, 60), [(55, 60), (5, 60)], [3300, 300]),                       # a small share, but a real part
    ((60, 60), [(50, 60), (8, 60)], [3600 * 50 / 58.0, 3600 * 8 / 58.0]),           # and a strip on the street
    ((3.4, 41), [(3.4, 23), (3.4, 18)], [3.4 * 23, 3.4 * 18]),          # a narrow building on two pieces of land
    ((10, 20), [(1.5, 20)], [0]),                                       # only the edge of a neighbour's building
    ((10, 20), [(8.8, 20)], [200])])                                    # the strip lies on the street
def test_a_narrow_strip_is_not_a_part_of_a_building(building, parts, counted):
    around = lambda w, d: 2.0 * (w + d)
    n = len(parts)
    x = np.arange(n) * 50.0
    out, keep, entire = model.counted_area(
        np.zeros(n, dtype=int), np.array([float(w * d) for w, d in parts]), np.array([around(*p) for p in parts]), x, x,
        np.ones(n, dtype=int), np.array([float(building[0] * building[1])]), np.array([around(*building)]))
    assert out == pytest.approx(counted) and keep.tolist() == [c > 0 for c in counted]
    assert entire.tolist() == [c == building[0] * building[1] for c in counted]


def test_land_in_the_layer_twice_is_used_once():
    use, area = np.array([1, 2, 1, 1, 2]), np.array([10.0, 20, 10, 10, 10])
    x = np.array([5.0, 5, 5, 6, 5])
    keep, times = model.once(use, area, x, x)
    assert keep.tolist() == [True, True, False, True, True] and times.tolist() == [2, 1, 2, 1, 1]
    assert model.once(use[:1], area[:1], x[:1], x[:1])[0].tolist() == [True]


def piece(tables, code, footprint, floors=np.nan, height=np.nan, satellite=np.nan, occupancy=1.0):
    sectors, _, codes, uses = tables
    use = np.array([codes.index(code)])
    one = lambda v: np.array([float(v)])
    n, source = model.estimate_floors(use, uses, sectors, one(floors), one(height), one(satellite))
    gfa, jobs = model.estimate_jobs(use, uses, sectors, one(footprint), n, occupancy)
    pick = lambda a: {c: a[0, j] for j, c in enumerate(sectors) if a[0, j]}
    return n[0], source[0], pick(gfa), pick(jobs)


def test_office_by_hand(tables):
    # 1,000 m2 outline, 5 floors: 5,000 GEA -> 4,750 GIA -> 3,918.75 NIA; 12 m2 per job -> 326.6 jobs.
    n, source, gfa, jobs = piece(tables, 'OFFICE', 1000, floors=5)
    assert (n, source) == (5, model.FLOORS_RECORDED)
    assert gfa == {'OFFICE': 5000} and jobs['OFFICE'] == pytest.approx(326.5625)
    assert piece(tables, 'OFFICE', 1000, floors=5, occupancy=0.9)[3]['OFFICE'] == pytest.approx(293.90625)


def test_a_very_wide_low_office_is_a_hall(tables):
    sectors, _, codes, uses = tables
    use, office, other = np.full(3, codes.index('PUBLIC')), list(sectors).index('PUBLIC'), sectors['OTHER']
    area, floors = np.array([50000.0, 50000, 15000]), np.array([1.0, 3, 1])
    gfa, jobs = model.estimate_jobs(use, uses, sectors, area, floors, 1.0, area)
    assert gfa[:, office].tolist() == [50000, 150000, 15000] and (jobs[:, office] == jobs.sum(axis=1)).all()
    assert jobs[0, office] == pytest.approx(50000 * other.usable / other.m2_per_job)            # a hall
    assert jobs[1, office] / 150000 == pytest.approx(jobs[2, office] / 15000)                   # offices
    assert jobs[2, office] / 15000 > 2 * jobs[0, office] / 50000


def test_floor_sources_in_order(tables):
    assert piece(tables, 'OFFICE', 100, floors=4, height=40, satellite=8)[:2] == (4, model.FLOORS_RECORDED)
    assert piece(tables, 'OFFICE', 100, height=38, satellite=8)[:2] == (10, model.FLOORS_FROM_HEIGHT)
    assert piece(tables, 'OFFICE', 100, satellite=7.8)[:2] == (2, model.FLOORS_FROM_SATELLITE)
    assert piece(tables, 'OFFICE', 100, satellite=1.0)[0] == 1
    assert piece(tables, 'OFFICE', 100, height=11.3)[0] == 2              # two whole storeys and a roof, not three
    assert piece(tables, 'OFFICE', 100)[:2] == (3, model.FLOORS_DEFAULT)


def test_tall_shed_is_one_storey_unless_recorded(tables):
    assert piece(tables, 'LOGISTICS', 5000, height=24)[0] == 1
    assert piece(tables, 'LOGISTICS', 5000, floors=3, height=24)[0] == 3


def test_mixed_uses(tables):
    _, _, gfa, _ = piece(tables, 'MIX_HOME', 200, floors=6)
    assert gfa == {'RETAIL': 200}
    _, _, gfa, _ = piece(tables, 'MIX_OFFICE', 200, floors=6)
    assert gfa == {'RETAIL': 200, 'OFFICE': 1000}
    assert piece(tables, 'RETAIL2', 200, floors=5)[2] == {'RETAIL': 400}
    assert piece(tables, 'RETAIL2', 200, floors=1)[2] == {'RETAIL': 200}
    assert piece(tables, 'MIX_HALF', 200, floors=5)[2] == {'OFFICE': 500}
    assert piece(tables, 'NONE', 200, floors=5)[2] == {}


def test_calibration():
    jobs = np.array([[10.0, 0], [30, 60]])
    out, factor = model.calibrate(jobs, {0: 80}, None)
    assert out.sum(axis=0) == pytest.approx([80, 60]) and factor == pytest.approx([2, 1])
    out, factor = model.calibrate(jobs, {0: 80}, 280)
    assert out.sum() == pytest.approx(280) and factor == pytest.approx([4, 2])


def test_density_keeps_every_job_and_is_round():
    grid = model.Grid(0, 4000, 20, 200, 200)
    r, c, ok = grid.locate([2010.0], [1990.0])
    cells = model.job_grid(grid, r, c, np.array([[500.0]]))
    d = model.job_density(cells, grid, 400)[0]
    assert ok.all() and d.sum() * grid.cell_ha == pytest.approx(500)
    assert d[r[0], c[0]] == d.max()
    assert d.max() == pytest.approx(500 * 3 / (np.pi * 4 ** 2), rel=0.01)          # quartic peak, radius 4 hm
    rows, cols = np.nonzero(d)
    assert np.hypot(rows - r[0], cols - c[0]).max() * 20 < 400


def test_cells_inside_polygons():
    grid = model.Grid(0, 100, 1, 100, 100)
    outer = np.array([[10, 10], [60, 10], [60, 40], [10, 40]], float)
    hole = np.array([[20, 20], [20, 30], [30, 30], [30, 20]], float)
    slanted = np.array([[70, 50], [90, 70], [70, 90]], float)
    outside = np.array([[-50, 95], [5, 95], [5, 200], [-50, 200]], float)       # mostly off the grid
    xy, start = np.vstack([outer, hole, slanted, outside]), np.array([0, 4, 8, 11, 15])
    who, r, c0, c1 = grid.spans(xy, start, np.array([0, 0, 1, 2]))
    size = np.bincount(who, weights=c1 - c0)
    assert size[0] == 50 * 30 - 100 and size[1] == pytest.approx(400, abs=20) and size[2] == 5 * 5
    cover = grid.cover(xy, start, np.array([0, 0, 1, 2]))
    assert cover.sum() == size.sum() and cover[99 - 15, 15] and not cover[99 - 25, 25] and cover[99 - 70, 75]


def city():
    """Main centre with three sectors, a smaller mixed centre, and a factory area with a single sector."""
    grid = model.Grid(0, 8000, 40, 200, 200)
    rng = np.random.RandomState(4)
    x, y, jobs = [], [], []

    def cluster(cx, cy, n, mix):
        x.append(rng.normal(cx, 250, n))
        y.append(rng.normal(cy, 250, n))
        jobs.append(np.tile(mix, (n, 1)))
    cluster(2500, 5500, 400, [40, 15, 0])
    cluster(5500, 5500, 150, [20, 10, 0])
    cluster(4000, 1500, 200, [0, 0, 25])
    x.append(rng.uniform(100, 7900, 1500))
    y.append(rng.uniform(100, 7900, 1500))
    jobs.append(np.tile([0.2, 0.6, 0.02], (1500, 1)))
    r, c, ok = grid.locate(np.concatenate(x), np.concatenate(y))
    return grid, model.job_grid(grid, r[ok], c[ok], np.vstack(jobs)[ok]), np.ones(grid.shape, bool)


def test_zones_of_a_known_city():
    grid, cells, mask = city()
    density = model.job_density(cells, grid, 400)
    weights = cells.reshape(3, -1).sum(axis=1)
    index = model.pressure_index(density, mask, weights)
    assert 0 <= index.min() and index.max() <= 100
    zones = model.find_zones(index, density.sum(axis=0), cells, mask, grid.cell_ha, 0.05, 20, 0.5)
    at = lambda px, py: zones.label[tuple(int(v[0]) for v in grid.locate([px], [py])[:2])]
    main, second, factory = at(2500, 5500), at(5500, 5500), at(4000, 1500)
    assert zones.kind[main - 1] == model.PRIMARY and main == 1
    assert zones.kind[second - 1] == model.SECONDARY
    assert zones.kind[factory - 1] == model.SPECIALISED
    assert zones.jobs[main - 1].sum() > 0.6 * 400 * 55          # the zone holds most of the centre's jobs
    assert model.find_zones(index, density.sum(axis=0), cells, mask, grid.cell_ha, 0.05, 20, 0.5,
                             False).kind.tolist().count(
        model.SPECIALISED) == 0


def test_strip_beside_a_busy_zone_is_not_a_zone():
    """Smoothing makes the edge of a busy place look dense. Without jobs of its own that edge is not specialised."""
    grid = model.Grid(0, 4000, 20, 200, 200)
    mask = np.ones(grid.shape, bool)
    index = np.random.RandomState(1).uniform(1, 50, grid.shape)
    cells = np.full((2, 200, 200), 0.001)
    cells[0, 88:112, 68:92] = 20.0                              # a solid office block of 23 ha
    index[88:112, 68:92] = 90.0
    find = lambda total: model.find_zones(index, total, cells, mask, grid.cell_ha, 0.04, 20, 0.5)
    density = model.job_density(cells, grid, 400).sum(axis=0)
    edge = model.top_cells(density, mask, 0.04)[0] & (index < 90)
    assert edge.sum() > 500                                     # the empty edge does pass the density test
    assert find(density).kind.tolist() == [model.PRIMARY]
    cells[1, 150:170, 150:170] = 30.0                           # a hospital standing on its own does count
    zones = find(model.job_density(cells, grid, 400).sum(axis=0))
    assert zones.kind.tolist() == [model.PRIMARY, model.SPECIALISED] and zones.label[160, 160] == 2


def test_top_share_and_empty_study_area():
    grid, cells, mask = city()
    index = model.pressure_index(model.job_density(cells, grid, 400), mask, [1, 1, 1])
    top, limit = model.top_cells(index, mask, 0.10)
    assert top.sum() / (index > 0).sum() == pytest.approx(0.10, abs=0.002) and index[top].min() >= limit
    empty = np.zeros(grid.shape)
    assert len(model.find_zones(empty, empty, cells * 0, mask, grid.cell_ha)) == 0


def test_sensitivity_table():
    grid, cells, mask = city()
    rows = model.sensitivity(cells, grid, mask, [3, 2, 1], 400, 0.10, 20, 0.5, True)
    assert rows[0]['case'] == 'base' and rows[0]['overlap'] == 1 and rows[0]['primary_kept'] == 1
    assert {r['case'] for r in rows} == {'base', 'share', 'radius', 'weights'}
    area = {r['value']: r['area_ha'] for r in rows if r['case'] == 'share'}
    assert area[0.05] < rows[0]['area_ha'] < area[0.15] < area[0.20]
    assert all(0 <= r['overlap'] <= 1 for r in rows)


def test_mask_and_diversity():
    grid = model.Grid(0, 1000, 20, 50, 50)
    land = np.ones(grid.shape, bool)
    land[:, 24] = False                       # a street
    land[10:12, 5:7] = False                  # a small gap
    assert model.study_mask(land, grid)[3:-3].all()
    land[:, 30:] = False
    assert not model.study_mask(land, grid)[:, 40:].any()
    assert model.diversity(np.array([[5.0, 0, 0], [1, 1, 1], [0, 0, 0]])) == pytest.approx([0, 1, 0])


def test_settings_by_size():
    assert model.choose_radius(90) == 400 and model.choose_radius(1700) == 800
    assert model.choose_cell(400, 12000, 12000) == 20 and model.choose_cell(800, 40000, 60000) == 40
    c = model.choose_cell(800, 120000, 110000)
    assert (121600 / c) * (111600 / c) <= model.MAX_CELLS * 1.05


def test_outline_keeps_area_and_holes():
    grid = model.Grid(500000, 2400000, 20, 200, 200)
    r, c = np.mgrid[0:200, 0:200]
    ring = (np.hypot(r - 100, c - 90) < 60) & (np.hypot(r - 100, c - 90) > 20)
    shape = model.zone_outline(ring, grid)
    assert len(shape) == 1 and len(shape[0]) == 2
    outer, hole = (model._ring_area(x) for x in shape[0])
    assert outer > 0 > hole
    assert outer + hole == pytest.approx(ring.sum() * 400, rel=0.01)
    centre = shape[0][0].mean(axis=0)
    assert centre == pytest.approx([500000 + 90.5 * 20, 2400000 - 100.5 * 20], abs=5)


def test_outline_of_touching_corners_is_closed():
    grid = model.Grid(0, 1000, 10, 100, 100)
    rng = np.random.RandomState(1)
    blob = np.zeros(grid.shape, bool)
    for _ in range(12):
        a, b = rng.randint(20, 70, 2)
        blob[a:a + 8, b:b + 8] = True
    label, n = model.connect(blob, 1)
    for k in range(1, n + 1):
        shape = model.zone_outline(label == k, grid, 0.6)
        area = sum(model._ring_area(x) for part in shape for x in part)
        assert area == pytest.approx((label == k).sum() * 100, rel=0.05)


def test_a_height_too_low_for_its_floors_is_left_out():
    height, floors = np.array([14.4, 14.4, 117, 6, 3, np.nan]), np.array([36, 4, 36, np.nan, 2, 5])
    assert np.array_equal(model.fitting_heights(height, floors), [np.nan, 14.4, 117, 6, 3, np.nan], equal_nan=True)
