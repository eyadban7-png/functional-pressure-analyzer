"""Coordinates and polygon helpers (numpy only)."""
import math

import numpy as np

_A = 6378137.0
_F = 1 / 298.257223563
_N = _F / (2 - _F)
_K0 = 0.9996
_RECT = _A / (1 + _N) * (1 + _N ** 2 / 4 + _N ** 4 / 64 + _N ** 6 / 256)
_ALPHA = (
    _N / 2 - 2 * _N ** 2 / 3 + 5 * _N ** 3 / 16 + 41 * _N ** 4 / 180,
    13 * _N ** 2 / 48 - 3 * _N ** 3 / 5 + 557 * _N ** 4 / 1440,
    61 * _N ** 3 / 240 - 103 * _N ** 4 / 140,
    49561 * _N ** 4 / 161280,
)
_BETA = (
    _N / 2 - 2 * _N ** 2 / 3 + 37 * _N ** 3 / 96 - _N ** 4 / 360,
    _N ** 2 / 48 + _N ** 3 / 15 - 437 * _N ** 4 / 1440,
    17 * _N ** 3 / 480 - 37 * _N ** 4 / 840,
    4397 * _N ** 4 / 161280,
)


def utm_epsg(lon, lat):
    """EPSG code of the WGS 84 / UTM zone that contains a point."""
    zone = min(int((lon + 180) // 6) + 1, 60)
    return (32600 if lat >= 0 else 32700) + zone


def lonlat_to_utm(lon, lat, epsg):
    """Project WGS 84 longitude/latitude to a UTM zone (Krueger series, better than 1 mm inside the zone)."""
    lon0 = math.radians((epsg % 100) * 6 - 183)
    phi = np.radians(np.asarray(lat, dtype=np.float64))
    lam = np.radians(np.asarray(lon, dtype=np.float64)) - lon0
    e = 2 * math.sqrt(_N) / (1 + _N)
    s = np.sin(phi)
    t = np.sinh(np.arctanh(s) - e * np.arctanh(e * s))
    xi = np.arctan2(t, np.cos(lam))
    eta = np.arctanh(np.sin(lam) / np.sqrt(1 + t * t))
    x, y = eta.copy(), xi.copy()
    for j, a in enumerate(_ALPHA, 1):
        x += a * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
        y += a * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
    north = 0.0 if epsg < 32700 else 1e7
    return 500000.0 + _K0 * _RECT * x, north + _K0 * _RECT * y


def utm_to_lonlat(x, y, epsg):
    """Inverse of lonlat_to_utm."""
    north = 0.0 if epsg < 32700 else 1e7
    xi = (np.asarray(y, dtype=np.float64) - north) / (_K0 * _RECT)
    eta = (np.asarray(x, dtype=np.float64) - 500000.0) / (_K0 * _RECT)
    a, b = xi.copy(), eta.copy()
    for j, k in enumerate(_BETA, 1):
        a -= k * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        b -= k * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    e2 = _F * (2 - _F)
    target = np.sin(a) / np.sqrt(np.sinh(b) ** 2 + np.cos(a) ** 2)      # tan of the conformal latitude
    tan = target.copy()
    for _ in range(4):                                                  # Newton steps to the true latitude
        s = np.sinh(math.sqrt(e2) * np.arctanh(math.sqrt(e2) * tan / np.sqrt(1 + tan * tan)))
        value = tan * np.sqrt(1 + s * s) - s * np.sqrt(1 + tan * tan)
        tan += (target - value) / np.sqrt(1 + value * value) * (1 + (1 - e2) * tan * tan) / (
            (1 - e2) * np.sqrt(1 + tan * tan))
    lon0 = (epsg % 100) * 6 - 183
    return lon0 + np.degrees(np.arctan2(np.sinh(b), np.cos(a))), np.degrees(np.arctan(tan))


def mercator_unit_to_lonlat(u, v):
    """Web Mercator position in the unit square (origin top left) to longitude/latitude."""
    return u * 360.0 - 180.0, np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * v))))


def ring_measures(xy, ring_start):
    """Signed area and centroid of every ring (rings are open: last vertex differs from the first)."""
    if len(ring_start) < 2:
        return np.zeros(0), np.zeros((0, 2))
    first = ring_start[:-1]
    size = np.diff(ring_start)
    origin = xy[first]
    p = xy - np.repeat(origin, size, axis=0)      # local coordinates keep the arithmetic exact
    nxt = np.arange(len(xy)) + 1
    nxt[ring_start[1:] - 1] = first
    q = p[nxt]
    cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    area = np.add.reduceat(cross, first) / 2.0
    with np.errstate(divide='ignore', invalid='ignore'):
        cx = np.add.reduceat((p[:, 0] + q[:, 0]) * cross, first) / (6 * area)
        cy = np.add.reduceat((p[:, 1] + q[:, 1]) * cross, first) / (6 * area)
    flat = ~np.isfinite(cx) | ~np.isfinite(cy)
    if flat.any():
        cx[flat] = (np.add.reduceat(p[:, 0], first) / size)[flat]
        cy[flat] = (np.add.reduceat(p[:, 1], first) / size)[flat]
    return area, np.column_stack([cx, cy]) + origin


def ring_lengths(xy, ring_start):
    """Length of the edge of every ring, with the edge from the last vertex to the first."""
    if len(ring_start) < 2:
        return np.zeros(0)
    nxt = np.arange(len(xy)) + 1
    nxt[ring_start[1:] - 1] = ring_start[:-1]
    return np.add.reduceat(np.hypot(*(xy[nxt] - xy).T), ring_start[:-1])


def clip_ring(ring, x0, y0, x1, y1):
    """Clip one ring (list of (x, y)) to a rectangle. Returns [] when nothing is left."""
    for axis, limit, keep_low in ((0, x0, False), (0, x1, True), (1, y0, False), (1, y1, True)):
        if not ring:
            return []
        out = []
        prev = ring[-1]
        prev_in = prev[axis] <= limit if keep_low else prev[axis] >= limit
        for cur in ring:
            cur_in = cur[axis] <= limit if keep_low else cur[axis] >= limit
            if cur_in != prev_in:
                f = (limit - prev[axis]) / float(cur[axis] - prev[axis])
                other = prev[1 - axis] + f * (cur[1 - axis] - prev[1 - axis])
                out.append((limit, other) if axis == 0 else (other, limit))
            if cur_in:
                out.append(cur)
            prev, prev_in = cur, cur_in
        ring = out
    return ring if len(ring) > 2 else []
