"""The steps on shapes that ArcGIS does for the tool. Needs the Python of ArcGIS Pro."""
import os

import numpy as np
import pytest

arcpy = pytest.importorskip('arcpy')

from fpa import gis, run  # noqa: E402
from fpa.shapes import Polygons, from_lists  # noqa: E402

X, Y = 520000.0, 2380000.0


def box(x, y, w, h=None):
    h = w if h is None else h
    return np.array([[X + x, Y + y], [X + x + w, Y + y], [X + x + w, Y + y + h], [X + x, Y + y + h]])


@pytest.fixture(scope='module')
def bench():
    with arcpy.EnvManager(**run.NEUTRAL), gis.Workbench(arcpy.SpatialReference(32637)) as it:
        yield it


def test_common_parts_of_land_and_buildings(bench):
    land = from_lists([[[box(0, 0, 100)]], [[box(100, 0, 100)]], [[box(300, 0, 100), box(340, 40, 20)]]])
    houses = from_lists([[[box(10, 10, 20)]], [[box(90, 50, 20)]], [[box(330, 30, 40)]], [[box(250, 0, 20)]]])
    for _ in range(2):                                      # the land stays there for the second time
        a, b, parts = bench.overlay(land, houses)
        got = {(i, j): round(v, 1) for i, j, v in zip(a.tolist(), b.tolist(), parts.area.tolist())}
        assert got == {(0, 0): 400, (0, 1): 200, (1, 1): 200, (2, 2): 1200}
    a, b, parts = bench.overlay(land, Polygons.empty())
    assert len(a) == len(b) == parts.n == 0


def test_a_shape_is_cut_by_others(bench):
    shapes = from_lists([[[box(0, 0, 40)]], [[box(20, 0, 40)]], [[box(0, 0, 60, 39.95)]], [[box(200, 0, 10)]]])
    left, rest = bench.minus(shapes, [0, 1, 3], [[1], [0, 2], []])
    assert left.tolist() == [True, False, True]                 # of the second one only a thin strip would be left
    assert rest.area == pytest.approx([800, 0, 100])


def test_parts_with_one_number_become_one_building(bench):
    """A building cut at the edge of a map tile comes in parts. The others keep their form and their order."""
    shapes = from_lists([[[box(500, 0, 10)]], [[box(0, 0, 30, 20)]], [[box(700, 0, 12), box(704, 4, 4)]], [[box(28, 0, 30, 20)]],
                         [[box(900, 0, 15)]], [[box(1000, 0, 10)], [box(1020, 0, 10)]]])
    number = np.array([7, 2, 9, 2, 4, 1])
    out, first = bench.joined(shapes, number)
    assert first.tolist() == [5, 1, 4, 0, 2]                    # by number: 1, 2, 4, 7, 9
    assert out.n == 5 and out.area == pytest.approx([200, 58 * 20, 225, 100, 144 - 16])
    assert out.boxes()[1] == pytest.approx([X, Y, X + 58, Y + 20])
    same, first = bench.joined(shapes, np.arange(6))
    assert first.tolist() == list(range(6)) and same.area == pytest.approx(shapes.area)
    none, first = bench.joined(Polygons.empty(), np.zeros(0, np.int64))
    assert none.n == 0 and len(first) == 0


def test_outlines_that_cross_themselves_are_mended(bench):
    eight = np.array([[0, 0], [20, 20], [20, 0], [0, 20.0]]) + [X, Y]
    flat = np.array([[0, 0], [20, 0], [10, 0.0]]) + [X, Y]
    shapes = from_lists([[[box(0, 0, 40)]], [[eight]], [[flat]], [[box(50, 0, 10)]]])
    out = bench.mended(shapes)
    assert out.n == 4 and out.area == pytest.approx([1600, 200, 0, 100])
    assert bench.mended(out).area == pytest.approx(out.area)
    good = shapes.select([True, False, False, True])
    assert bench.mended(good) is good


def test_the_shapes_never_lie_in_the_memory_of_arcgis_and_leave_nothing_behind():
    """That store breaks now and then with the buildings of a whole city, and closes ArcGIS Pro."""
    land, houses = from_lists([[[box(0, 0, 100)]]]), from_lists([[[box(10, 10, 20)]]])
    with arcpy.EnvManager(**run.NEUTRAL):
        with pytest.raises(ZeroDivisionError):
            with gis.Workbench(arcpy.SpatialReference(32637)) as it:
                assert it.overlay(land, houses)[2].area == pytest.approx([400])
                assert arcpy.Exists(os.path.join(it.gdb, gis.B)) and not arcpy.Exists('memory/' + gis.B)
                1 / 0
    assert not os.path.exists(it.folder)
