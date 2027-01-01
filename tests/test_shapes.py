"""Many polygons in flat arrays, and the shapes of lots."""
import numpy as np
import pytest

from fpa import lots
from fpa.shapes import Polygons, covered, crossing, from_lists, inside, near, shared

X, Y = 520000.0, 2380000.0          # as far from the origin as real places are


def box(x, y, w, h=None):
    h = w if h is None else h
    return np.array([[X + x, Y + y], [X + x + w, Y + y], [X + x + w, Y + y + h], [X + x, Y + y + h]])


def turned(ring, degrees):
    a, middle = np.radians(degrees), ring.mean(axis=0)
    return (ring - middle).dot([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + middle


@pytest.fixture()
def some():
    """A square, one with a hole, nothing, and one of two parts. The rings run in any direction."""
    return from_lists([[[box(0, 0, 10)[::-1]]], [[box(50, 0, 20), box(55, 5, 4)]], [], [[box(100, 0, 10)], [box(120, 0, 5)]]])


def test_areas_and_places(some):
    assert some.area == pytest.approx([100, 384, 0, 125])
    assert (some.x[0], some.y[0]) == pytest.approx((X + 5, Y + 5))
    assert (some.ring_area > 0).tolist() == [True, True, False, True, True]
    assert some.boxes()[3] == pytest.approx([X + 100, Y, X + 125, Y + 10]) and np.isnan(some.x[2])
    assert some.edge() == pytest.approx([40, 96, 0, 60])


def test_there_and_back_through_wkb(some):
    wkb = some.to_wkb()
    assert wkb[2] is None
    back = Polygons.from_wkb(wkb)
    assert back.n == 4 and back.area == pytest.approx(some.area) and back.owner.tolist() == some.owner.tolist()


def test_choosing(some):
    assert some.select([True, False, False, True]).area == pytest.approx([100, 125])
    assert some.select_many([3, 0, 0, 2, 1]).area == pytest.approx([125, 100, 100, 0, 384])
    assert some.only(np.array([False, True, True, False])).area == pytest.approx([0, 384, 0, 0])
    new = from_lists([[[box(0, 0, 30)]], [[box(9, 9, 2)]]])
    assert some.replaced(np.array([3, 0]), new).area == pytest.approx([4, 384, 0, 900])
    assert some.without_small(30).area == pytest.approx([100, 384, 0, 100])
    assert Polygons.join([some, None, new]).area == pytest.approx([100, 384, 0, 125, 900, 4])
    assert Polygons.join([None]).n == 0
    assert some.moved(np.array([[1, 2], [0, 0], [0, 0], [-5, 0.0]])).x[[0, 3]] == pytest.approx(some.x[[0, 3]] + [1, -5])


def test_points_in_polygons(some):
    at = np.array([[5, 5], [57, 7], [52, 2], [122, 2], [110, 9], [104, 4]]) + [X, Y]
    assert inside(at, np.array([0, 1, 1, 3, 3, 3]), some).tolist() == [True, False, True, True, False, True]
    point, poly = near(at, some)
    assert set(zip(point.tolist(), poly.tolist())) == {(0, 0), (1, 1), (2, 1), (3, 3), (4, 3), (5, 3)}
    assert not len(inside(np.zeros((0, 2)), np.zeros(0, int), some)) and not len(near(at, Polygons.empty())[0])


def test_which_shapes_lie_over_each_other():
    sq = lambda x, y, s: np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], float)
    a = from_lists([[[sq(0, 0, 10)]], [[sq(100, 0, 10)]], [[sq(45, 0, 10)]]])
    b = from_lists([[[sq(-5, -5, 30)]], [[sq(50, -5, 30)]], [[sq(0, 0, 5)]]])
    one, other, part = shared(a, b)
    assert sorted(zip(one.tolist(), other.tolist())) == [(0, 0), (0, 2), (2, 1)]
    found = dict(zip(zip(one.tolist(), other.tolist()), part.tolist()))
    assert found[0, 0] == 1 and found[0, 2] == pytest.approx(0.25, abs=0.1) and found[2, 1] == pytest.approx(0.5, abs=0.1)
    assert [len(v) for v in shared(a, Polygons.empty())] == [0, 0, 0] == [len(v) for v in shared(Polygons.empty(), b)]


def test_how_much_of_a_shape_is_covered():
    a = from_lists([[[box(0, 0, 20)]], [[box(100, 0, 20)]], [[turned(box(200, 0, 20), 30)]], [], [[box(300, 0, 20)]]])
    b = from_lists([[[box(-5, -5, 40)]], [[box(110, -5, 40)]], [[box(190, -10, 26, 50)]], [[box(300, 0, 10)]], [[box(310, 0, 10)]]])
    assert covered(a, b) == pytest.approx([1, 0.5, 0.83, 0, 0.5], abs=0.12)
    assert not covered(a, Polygons.empty()).any() and not len(covered(Polygons.empty(), b))
    many = Polygons.join([a] * 30000)
    assert covered(many, b).reshape(-1, 5)[-1] == pytest.approx(covered(a, b))


def test_outlines_that_cross_themselves():
    eight = np.array([[0, 0], [20, 20], [20, 0], [0, 20.0]]) + [X, Y]
    spike = np.array([[0, 0], [20, 0], [20, 10], [40, 10], [20, 10], [20, 20], [0, 20.0]]) + [X, Y]
    comb = np.array([[0, 0], [50, 0], [50, 20], [40, 20], [40, 10], [30, 10], [30, 20], [20, 20], [20, 10], [10, 10], [10, 20],
                     [0, 20.0]]) + [X, Y]                               # walls in one line that do not touch
    shapes = [[[box(0, 0, 10)]], [[eight]], [[comb]], [[spike]], [], [[box(0, 0, 20), box(5, 5, 5)]],
              [[box(0, 0, 20), box(15, 5, 10)]], [[turned(comb, 33)]], [[box(0, 0, 9)], [box(20, 0, 9)]]]
    want = [False, True, False, True, False, False, True, False, False]
    assert crossing(from_lists(shapes)).tolist() == want
    assert crossing(from_lists(shapes * 5000)).tolist() == want * 5000
    a = np.linspace(0, 2 * np.pi, 3001)[:-1]
    assert not crossing(from_lists([[[np.column_stack([np.cos(a), np.sin(a)]) * 400 + [X, Y]]]])).any()
    assert not len(crossing(Polygons.empty()))


def test_corners_in_the_same_place_go():
    ring = np.array([[0, 0], [20, 0], [20.001, 0.002], [20, 20], [0, 20.0]]) + [X, Y]
    line = np.array([[0, 0], [10, 0], [10.001, 0.0]]) + [X, Y]
    shapes = from_lists([[[ring]], [[line]], [[box(0, 0, 30), box(5, 5, 5)]], [[np.r_[ring, ring[:1] + 0.001]]]])
    out = shapes.without_double()
    assert out.n == 4 and np.bincount(out.corners(), minlength=4).tolist() == [4, 0, 8, 4]
    assert out.area == pytest.approx([400, 0, 875, 400], abs=0.1) and out.without_double() is out
    assert not len(Polygons.empty().without_double())


def lot(ring):
    return lots.read(ring, np.array([0, len(ring)]), np.array([0]), 1)


def test_the_sides_of_a_lot():
    """Points along a straight side and cut corners do not count. A lot that bends inwards far has no sides to follow."""
    ring = box(0, 0, 30, 20)
    extra = np.vstack([ring[0], ring[0] + [10, 0.2], ring[1] - [2, 0], ring[1] + [0, 2], ring[2:]])
    sides = lot(turned(extra, 25))
    assert sides.count.tolist() == [4]
    assert sorted(lots.width(sides, np.array([0]))[0, :4]) == pytest.approx([20, 20, 30, 30], abs=0.6)
    corner, used, ok = sides.shape(np.array([0]), np.full((1, lots.MOST), 3.0))
    shape = Polygons(corner[used], np.array([0, 4]), np.array([0]), 1)
    assert ok.all() and shape.area[0] == pytest.approx(24 * 14, rel=0.05)
    assert not sides.shape(np.array([0]), np.full((1, lots.MOST), 12.0))[2].any()           # nothing is left
    bent = np.array([[0, 0], [30, 0], [30, 20], [15, 8], [0, 20.0]]) + [X, Y]
    assert lot(bent).count.tolist() == [0]


def test_a_building_beside_its_lot_goes_in_by_the_shortest_way():
    sides = lots.read(np.vstack([box(0, 0, 30, 20), box(40, 0, 30, 20)]), np.array([0, 4, 8]), np.array([0, 1]), 2)
    houses = [box(-3, 4, 20, 12), box(43, 10, 20, 12), box(50, 4, 10, 10), box(20, 0, 20, 20)]
    start = np.arange(5) * 4
    lot_of = np.array([0, 1, 1, 0])
    edge = lots.edges(sides, lot_of, np.vstack(houses), start)
    move, ok = lots.smallest_move(sides, lot_of, edge)
    assert move[:3] == pytest.approx(np.array([[3.5, 0], [0, -2.5], [0, 0]]), abs=0.1)
    assert ok.tolist() == [True, True, True, False]                                           # 10 m is too far
    assert sorted(edge[2, :4]) == pytest.approx([4, 6, 10, 10])
    assert lots.room(sides, lot_of, edge) == pytest.approx([4, 4, 5, 0], abs=0.01)            # wherever they stand
    move, _ = lots.smallest_move(sides, lot_of, edge, slack=9)
    assert move[1] == pytest.approx([2, -6], abs=0.3)                                         # no room for 9 m: to the middle


def test_a_neighbourhood_moves_as_one():
    """Houses fill the width of their lots, and the map stands 1.5 m off. One house is larger than its lot, some are drawn badly."""
    r = np.random.default_rng(5)
    place = [(12.0 * i, 40.0 * j) for j in range(5) for i in range(16)]
    sides = lots.read(np.vstack([box(x, y, 12, 30) for x, y in place]), np.arange(len(place) + 1) * 4, np.arange(len(place)), len(place))
    off = np.array([1.5, 0.4]) + r.normal(0, 0.3, (len(place), 2))
    houses = [box(x + a, y + 2 + b, 12, 14) for (x, y), (a, b) in zip(place, off)]
    houses[7] = houses[7] + np.array([[-5, 0], [5, 0], [5, 0], [-5, 0]])
    lot_of, start = np.arange(len(place)), np.arange(len(place) + 1) * 4
    edge, middle = lots.edges(sides, lot_of, np.vstack(houses), start), np.array([h.mean(axis=0) for h in houses])
    way = lots.common_way(sides, lot_of, edge, middle, np.vstack([middle, middle[:1] + [0, 9000]]))
    assert way[:-1, 0] == pytest.approx(-1.5, abs=0.35) and np.abs(way[:-1, 1]).max() < 0.2 and way[-1].tolist() == [0, 0]
    right = np.vstack([h - o for h, o in zip(houses, off)])                                 # a map in its place does not move
    still = lots.common_way(sides, lot_of, lots.edges(sides, lot_of, right, start), middle, middle)
    assert np.abs(still).max() < 0.05
