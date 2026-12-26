import math

import numpy as np
import pytest

from fpa import geo



@pytest.mark.parametrize('lon,lat,zone', [(39.18, 21.54, 32637), (-122.42, 37.77, 32610), (151.2, -33.87, 32756),
                                          (3.0, 0.0, 32631), (12.5, 55.7, 32633)])
def test_zone(lon, lat, zone):
    assert geo.utm_epsg(lon, lat) == zone


@pytest.mark.parametrize('epsg,lat0', [(32637, 21.5), (32610, 37.8), (32756, -33.9)])
def test_round_trip(epsg, lat0):
    lon0 = (epsg % 100) * 6 - 183
    lon, lat = np.meshgrid(np.linspace(lon0 - 3.5, lon0 + 3.5, 15), np.linspace(lat0 - 1, lat0 + 1, 9))
    x, y = geo.lonlat_to_utm(lon, lat, epsg)
    lon2, lat2 = geo.utm_to_lonlat(x, y, epsg)
    assert np.abs(lon2 - lon).max() < 1e-9 and np.abs(lat2 - lat).max() < 1e-9


def test_central_meridian_and_equator():
    x, y = geo.lonlat_to_utm(np.array([39.0, 39.0]), np.array([0.0, 21.0]), 32637)
    assert x == pytest.approx([500000, 500000], abs=1e-6)
    # Meridian arc from the equator to 21 N on WGS 84, times the UTM scale factor.
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    phi = np.linspace(0, math.radians(21), 20001)
    m = a * (1 - e2) / (1 - e2 * np.sin(phi) ** 2) ** 1.5
    arc = np.sum((m[1:] + m[:-1]) / 2 * np.diff(phi))
    assert y[0] == pytest.approx(0, abs=1e-6) and y[1] == pytest.approx(0.9996 * arc, abs=0.001)


def test_ring_measures_with_hole_and_far_origin():
    outer = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float) + 4e6
    hole = np.array([[2, 2], [2, 4], [4, 4], [4, 2]], float) + 4e6
    area, centre = geo.ring_measures(np.vstack([outer, hole]), np.array([0, 4, 8]))
    assert area == pytest.approx([100, -4])
    assert centre[0] == pytest.approx([4e6 + 5, 4e6 + 5]) and centre[1] == pytest.approx([4e6 + 3, 4e6 + 3])
    assert geo.ring_lengths(np.vstack([outer, hole]), np.array([0, 4, 8])) == pytest.approx([40, 8])
    closed = np.vstack([outer, outer[:1]])                      # with the first vertex again at the end
    assert geo.ring_lengths(closed, np.array([0, 5])) == pytest.approx([40])


def test_clip_ring():
    square = [(-5, -5), (5, -5), (5, 5), (-5, 5)]
    out = np.array(geo.clip_ring(square, 0, 0, 10, 10), float)
    assert abs(geo.ring_measures(out, np.array([0, len(out)]))[0][0]) == pytest.approx(25)
    assert geo.clip_ring(square, 6, 6, 10, 10) == []


def test_tiles_for_boxes():
    from fpa.overture import tiles_for
    one = tiles_for((39.19, 21.54, 39.191, 21.541), 14)
    assert len(one) == 1
    x, y = one[0]
    west, north = geo.mercator_unit_to_lonlat(x / 16384.0, y / 16384.0)
    east, south = geo.mercator_unit_to_lonlat((x + 1) / 16384.0, (y + 1) / 16384.0)
    assert west <= 39.19 < east and south <= 21.54 < north
    many = tiles_for([(39.10, 21.45, 39.25, 21.65), (39.19, 21.54, 39.191, 21.541)], 14)
    # 0.15 degrees is 6.8 tiles wide and 0.20 degrees of latitude 9.8 tiles high at this place
    assert len(many) == 8 * 11 and one[0] in many
