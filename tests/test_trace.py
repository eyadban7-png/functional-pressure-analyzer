"""Outlines from the building share of the images."""
import numpy as np
import pytest
from scipy import ndimage

from fpa import model, trace
from fpa.shapes import Polygons, from_lists

CELL = 2.5


def picture(parts, turn=0.0, side=72, sigma=4.0):
    """Building share of a window as the images show it: each part is (east, north, width, depth) from the middle, in metres."""
    y, x = np.mgrid[:side, :side]
    x, y = (x + 0.5 - side / 2) * CELL, (side / 2 - y - 0.5) * CELL
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    u, v = x * c + y * s, -x * s + y * c
    on = np.zeros((side, side), dtype=bool)
    for east, north, w, d in parts:
        on |= (np.abs(u - east) <= w / 2) & (np.abs(v - north) <= d / 2)
    return ndimage.gaussian_filter(on.astype(float), sigma / CELL), on


def drawn(share, hint=0j):
    grid = model.Grid(0, share.shape[0] * CELL, CELL, *share.shape)
    mine = share > 0.05
    angle = trace.walls(share, share > 0.5, CELL, hint)
    return trace.building(share, mine, grid, angle), angle, grid


def corners_are_right(ring):
    a, b = np.roll(ring, 1, axis=0) - ring, np.roll(ring, -1, axis=0) - ring
    return np.abs((a * b).sum(axis=1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)).max() < 1e-6


@pytest.mark.parametrize('turn', [0, 17, 45, 70])
def test_a_hall_becomes_a_rectangle(turn):
    share, on = picture([(0, 0, 60, 34)], turn)
    out, angle, grid = drawn(share)
    assert len(out) == 1 and len(out[0]) == 1 and len(out[0][0]) == 4
    assert np.degrees(angle) % 90 == pytest.approx(turn, abs=2.6)
    shape = from_lists([out])
    assert shape.area[0] == pytest.approx(60 * 34, rel=0.06) and corners_are_right(out[0][0])
    assert (shape.x[0], shape.y[0]) == pytest.approx((90, 90), abs=1.5)


def test_a_school_with_wings_and_a_courtyard_keeps_its_form():
    share, on = picture([(0, 30, 90, 18), (0, -30, 90, 18), (-36, 0, 18, 70), (36, 0, 18, 70)], 20)
    out, _, grid = drawn(share)
    assert len(out) == 1 and len(out[0]) == 2                                       # an outline and the courtyard
    shape = from_lists([out])
    cover = grid.cover(shape.xy, shape.ring_start, shape.owner)
    assert (cover & on).sum() / float((cover | on).sum()) > 0.85
    share, on = picture([(-20, 0, 20, 80), (10, -30, 60, 20)], 35)                    # an L
    out, _, grid = drawn(share)
    shape = from_lists([out])
    cover = grid.cover(shape.xy, shape.ring_start, shape.owner)
    assert 6 <= len(out[0][0]) <= 8 and (cover & on).sum() / float((cover | on).sum()) > 0.85


def test_two_halls_side_by_side_are_two_buildings():
    share, _ = picture([(-25, 0, 36, 50), (25, 0, 36, 50)])                          # 14 m between them
    number = trace.split(share, share > 0.3, CELL)
    assert number.max() == 2 and number[36, 26] != number[36, 46]
    share, _ = picture([(0, 0, 80, 40)])
    assert trace.split(share, share > 0.3, CELL).max() == 1


def test_direction_of_many_shapes():
    ring = np.array([[0, 0], [40, 0], [40, 10], [0, 10.0]])
    a = np.radians(30)
    turned = ring.dot([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    total, long = trace.directions(Polygons(np.vstack([turned, turned + 100]), np.array([0, 4, 8]), np.array([0, 1]), 2))
    angle, clear = trace.direction(total.sum(), long.sum())
    assert np.degrees(angle) == pytest.approx(30) and clear == pytest.approx(1) and long.tolist() == pytest.approx([100, 100])
