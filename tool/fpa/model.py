"""From floor area to jobs, job density, the pressure index and its zones (numpy and scipy only)."""
import math

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve
from scipy.stats import rankdata

# Where the number of storeys came from, best first.
FLOORS_RECORDED, FLOORS_FROM_HEIGHT, FLOORS_FROM_SATELLITE, FLOORS_DEFAULT = 1, 2, 3, 4
MAX_CELLS = 4000000
USUAL_FLOOR = 3.5       # metres from floor to floor where the use says nothing
LEAST_FLOOR = 2.4                          # a storey is never lower than this, in metres
STRIP = 3.0             # metres: a part of a building that is narrower only shows that two maps do not fit exactly
HALL = 20000.0          # m2: an office building this wide with one or two floors is a hall


# ---------------------------------------------------------------- land and buildings

def equal_rows(*columns):
    """The number of a group for every row: rows with the same values, to one decimal, share a group.

    Two shapes with the same area and the same centre are one shape that is there twice.
    """
    rows = np.round(np.column_stack(columns), 1)
    order = np.lexsort(rows.T)
    first = np.ones(len(rows), dtype=bool)
    first[1:] = (rows[order[1:]] != rows[order[:-1]]).any(axis=1)
    out = np.empty(len(rows), dtype=np.int64)
    out[order] = np.cumsum(first) - 1
    return out


def once(use, area, x, y):
    """Which parcels to use, and how often each is in the layer. Of parcels with one shape and one use the first is kept."""
    group = equal_rows(area, x, y, use)
    keep = np.zeros(len(use), dtype=bool)
    keep[np.unique(group, return_index=True)[1]] = True
    return keep, np.bincount(group)[group]


def width(area, edge):
    """Width of the rectangle with this area and this length of edge: for a long strip its width, for a square its side."""
    half = edge / 2.0
    return (half - np.sqrt(np.maximum(half * half - 4 * area, 0))) / 2.0


def counted_area(building, area, edge, x, y, times, footprint, outline):
    """Area that counts of each piece of a building inside a parcel, which pieces to keep, and which stand for a whole
    building.

    `edge` and `outline` are the lengths around the piece and around the whole building. A narrow strip on the land of a
    neighbour is dropped. When only the edge of a building, or a tenth of it, lies on no parcel at all, the pieces that
    are kept share the whole building. Where parcels overlap, they share it too, so it is not counted twice. Parcels of
    one shape with different uses share a piece by the number of `times` that each is in the layer.
    """
    footprint, outline = np.maximum(footprint, 1e-6), np.maximum(outline, 1e-6)
    narrow = np.minimum(STRIP, width(footprint, outline) / 2)
    keep = (area >= footprint[building] / 2) | (width(area, edge) >= narrow[building])
    same = equal_rows(building, area, x, y)
    area = area * times / np.bincount(same, weights=times)[same]
    on_land, kept = (np.bincount(building, weights=a, minlength=len(footprint)) for a in (area, area * keep))
    full = footprint - on_land < np.maximum(0.1 * footprint, narrow / 2 * outline / 2)
    first = np.unique(same[keep], return_index=True)[1]
    alone = np.bincount(building[keep][first], minlength=len(footprint)) == 1
    counted = area * keep * np.where(full, footprint / np.maximum(kept, 1e-6), 1.0)[building]
    return counted, keep, keep & (full & alone)[building]


# ---------------------------------------------------------------- jobs

def fitting_heights(height, floors):
    """Leaves out a recorded height that is too low for the recorded floors.

    It belongs to a lower part of the building or to what stood there before. San Francisco has 53 of them among 35,080
    buildings, such as 14 m for a hotel with 36 floors; the height then comes from the floors.
    """
    return np.where((floors >= 4) & (height < floors * LEAST_FLOOR), np.nan, height)


def estimate_floors(use, uses, sectors, floors, height, satellite):
    """Storeys above ground for every building piece, and where the number came from.

    A height is turned into the whole storeys that fit under it. In 19 city centres with both figures recorded this
    has almost no bias, while rounding to the nearest storey counts roof structures as an extra floor.
    """
    main = [sectors[u.parts[-1][0]] if u.parts else None for u in uses]
    pick = lambda f, empty: np.array([f(s) if s else empty for s in main], dtype=np.float64)[use]
    storey = pick(lambda s: s.floor_height, USUAL_FLOOR)
    cap = pick(lambda s: s.max_floors_from_height, np.inf)
    n = pick(lambda s: s.default_floors, 1.0)
    source = np.full(len(use), FLOORS_DEFAULT, dtype=np.int8)
    for value, code in ((satellite, FLOORS_FROM_SATELLITE), (height, FLOORS_FROM_HEIGHT)):
        known = np.isfinite(value) & (value > 0)
        n[known] = np.clip(np.floor(value[known] / storey[known] + 1e-6), 1, cap[known])
        source[known] = code
    known = np.isfinite(floors) & (floors > 0)
    n[known] = floors[known]
    source[known] = FLOORS_RECORDED
    return n, source


def counted_floors(n, rule):
    """Storeys used by one part of a building."""
    if rule == 'all':
        return n
    if rule == 'half':
        return n / 2.0
    if rule == 'above':
        return np.maximum(n - 1, 0)
    return np.minimum(n, {'ground': 1, 'two': 2}[rule])


def estimate_jobs(use, uses, sectors, footprint, floors, occupancy=1.0, whole=0.0):
    """Gross floor area and jobs of every building piece, one column per sector.

    `whole` is the footprint of the whole building. Very wide and low offices are halls, with the jobs of other services.
    """
    column = {code: j for j, code in enumerate(sectors)}
    area = np.zeros((len(use), len(sectors)))
    for u, item in enumerate(uses):
        m = np.flatnonzero(use == u)
        for code, rule in item.parts:
            area[m, column[code]] += footprint[m] * counted_floors(floors[m], rule)
    rate = np.array([s.usable / s.m2_per_job for s in sectors.values()])
    jobs = area * rate * occupancy
    hall = (np.asarray(whole) >= HALL) & (floors <= 2)
    for code in ('OFFICE', 'PUBLIC'):
        jobs[hall, column[code]] *= min(rate[column['OTHER']] / rate[column[code]], 1.0)
    return area, jobs


def calibrate(jobs, known_by_sector=None, known_total=None):
    """Scale the estimate to known job totals. Returns the scaled jobs and the factor used for each sector."""
    factor = np.ones(jobs.shape[1])
    for j, total in (known_by_sector or {}).items():
        have = jobs[:, j].sum()
        if have > 0:
            factor[j] = total / have
    jobs = jobs * factor
    if known_total and jobs.sum() > 0:
        k = known_total / jobs.sum()
        jobs, factor = jobs * k, factor * k
    return jobs, factor


# ---------------------------------------------------------------- grid

class Grid(object):
    """North-up square grid. Row 0 is the northern edge."""

    def __init__(self, west, north, cell, rows, cols):
        self.west, self.north, self.cell, self.rows, self.cols = west, north, cell, rows, cols

    @classmethod
    def around(cls, xmin, ymin, xmax, ymax, cell):
        west, north = math.floor(xmin / cell) * cell, math.ceil(ymax / cell) * cell
        return cls(west, north, cell, int(math.ceil((north - ymin) / cell)), int(math.ceil((xmax - west) / cell)))

    @property
    def shape(self):
        return self.rows, self.cols

    @property
    def cell_ha(self):
        return self.cell ** 2 / 10000.0

    def locate(self, x, y):
        """Row, column and an inside flag for each position."""
        c = np.floor((np.asarray(x) - self.west) / self.cell).astype(np.int64)
        r = np.floor((self.north - np.asarray(y)) / self.cell).astype(np.int64)
        return r, c, (r >= 0) & (r < self.rows) & (c >= 0) & (c < self.cols)

    def spans(self, xy, ring_start, owner):
        """Runs of cells whose centre lies inside each polygon (even-odd rule).

        Returns polygon, row, first column and last column + 1 for every run.
        """
        nxt = np.arange(len(xy)) + 1
        nxt[ring_start[1:] - 1] = ring_start[:-1]
        row = (self.north - xy[:, 1]) / self.cell - 0.5
        lo = np.clip(np.ceil(np.minimum(row, row[nxt])), 0, self.rows).astype(np.int64)
        hi = np.clip(np.ceil(np.maximum(row, row[nxt])), 0, self.rows).astype(np.int64)
        n = hi - lo                                             # rows whose centre line each edge crosses
        edge = np.repeat(np.arange(len(xy)), n)
        r = np.repeat(lo - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(len(edge))
        a, b = edge, nxt[edge]
        x = xy[a, 0] + (r - row[a]) / (row[b] - row[a]) * (xy[b, 0] - xy[a, 0])
        col = np.clip(np.ceil((x - self.west) / self.cell - 0.5), 0, self.cols).astype(np.int64)
        who = np.repeat(owner, np.diff(ring_start))[edge]
        order = np.lexsort((col, r, who))
        who, r, col = who[order], r[order], col[order]
        c0, c1 = col[0::2], col[1::2]
        m = c1 > c0
        return who[0::2][m], r[0::2][m], c0[m], c1[m]

    def cells(self, xy, ring_start, owner):
        """Every cell whose centre lies inside each polygon: number of the polygon, and place in the flattened grid."""
        o, r, c0, c1 = self.spans(xy, ring_start, owner)
        n = c1 - c0
        first = r * self.cols + c0 - np.r_[0, np.cumsum(n)[:-1]]
        return np.repeat(o, n), np.repeat(first, n) + np.arange(n.sum())

    def cover(self, xy, ring_start, owner):
        """Cells whose centre lies inside any of the polygons."""
        out = np.zeros(self.rows * self.cols, dtype=bool)
        out[self.cells(xy, ring_start, owner)[1]] = True
        return out.reshape(self.shape)


def choose_radius(study_km2):
    """A 5-minute walk (400 m) for a district or compact city, a 10-minute walk (800 m) for a large city."""
    return 400.0 if study_km2 <= 150 else 800.0


def choose_cell(radius, width, height):
    """About a twentieth of the radius, coarser when the grid would become too large."""
    cell = radius / 20.0
    pad = 2 * radius
    while (width + pad) * (height + pad) / cell ** 2 > MAX_CELLS:
        cell *= 1.25
    return max(float(round(cell)), 1.0)


# ---------------------------------------------------------------- density

def quartic_kernel(radius, cell):
    """Quartic kernel as used for kernel density maps, scaled so that no job is lost or added."""
    n = int(radius // cell)
    y, x = np.mgrid[-n:n + 1, -n:n + 1] * float(cell)
    k = np.clip(1 - (x * x + y * y) / float(radius) ** 2, 0, None) ** 2
    return k / k.sum()


def job_grid(grid, row, col, jobs):
    """Jobs in each cell, one layer per sector."""
    flat = row * grid.cols + col
    return np.stack([np.bincount(flat, weights=jobs[:, j], minlength=grid.rows * grid.cols).reshape(grid.shape)
                     for j in range(jobs.shape[1])])


def job_density(cells, grid, radius):
    """Jobs per hectare around every cell, for one layer or a stack of layers."""
    kernel = quartic_kernel(radius, grid.cell)

    def one(layer):
        top = layer.max()
        if top <= 0:
            return np.zeros(layer.shape)
        d = fftconvolve(layer, kernel, mode='same')
        d[d < top * kernel.max() * 1e-12] = 0          # rounding noise of the transform
        return d / grid.cell_ha
    return one(cells) if cells.ndim == 2 else np.stack([one(c) for c in cells])


# ---------------------------------------------------------------- index and zones

def percentile_rank(values, mask):
    """0-100 rank among the cells of the study area with a positive value; 0 elsewhere."""
    out = np.zeros(values.shape)
    m = mask & (values > 0)
    if m.any():
        out[m] = rankdata(values[m], 'average') / m.sum() * 100.0
    return out


def pressure_index(density, mask, weights):
    """Weighted mean of the sector ranks. 100 means the highest rank in every sector at the same place."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    index = np.zeros(mask.shape)
    for layer, share in zip(density, w):
        if share > 0:
            index += share * percentile_rank(layer, mask)
    return index


def top_cells(values, mask, share):
    """The highest `share` of the positive cells in the study area, and the threshold used."""
    m = mask & (values > 0)
    if not m.any():
        return np.zeros(mask.shape, dtype=bool), float('nan')
    limit = np.quantile(values[m], 1 - share)
    return m & (values >= limit), float(limit)


def connect(cells, min_cells):
    """Label groups of touching cells (8 neighbours), dropping groups below the minimum size."""
    label, n = ndimage.label(cells, structure=np.ones((3, 3), dtype=int))
    size = np.bincount(label.ravel(), minlength=n + 1)
    keep = size >= max(min_cells, 1)
    keep[0] = False
    new = np.cumsum(keep) * keep
    return new[label], int(keep.sum())


PRIMARY, SECONDARY, SPECIALISED = 'Primary', 'Secondary', 'Specialised'


class Zones(object):
    """Pressure zones in order of jobs. `label` holds 1..n on the grid, 0 outside."""

    def __init__(self, label, jobs, kind, threshold):
        self.label, self.jobs, self.kind, self.threshold = label, jobs, kind, threshold

    def __len__(self):
        return len(self.kind)


def find_zones(index, total_density, cells, mask, cell_ha, share=0.10, min_cells=1, primary_share=0.5,
               specialised=True):
    """Primary and secondary zones from the index, then specialised zones from job density alone.

    Primary: at least `primary_share` of the jobs of the busiest zone. Secondary: the other zones of the index.
    Specialised: places with equally rare job density that the index leaves out because few sectors are present. The
    density has to come from the jobs of the place itself, so a strip beside a busy zone does not count.
    """
    top, limit = top_cells(index, mask, share)
    label, n = connect(top, min_cells)
    count = [n]
    if specialised:
        dense, needed = top_cells(total_density, mask, share)
        extra, m = connect(dense & (label == 0), min_cells)
        size = np.bincount(extra.ravel(), minlength=m + 1)[1:] * cell_ha
        own = np.bincount(extra.ravel(), weights=cells.sum(axis=0).ravel(), minlength=m + 1)[1:] >= needed * size
        extra, m = np.r_[0, np.cumsum(own) * own][extra], int(own.sum())
        label = np.where(extra > 0, extra + n, label)
        count.append(m)
    total = sum(count)
    jobs = np.stack([np.bincount(label.ravel(), weights=c.ravel(), minlength=total + 1)[1:] for c in cells], axis=1)
    sums = jobs.sum(axis=1)
    lead = sums[:n].max() if n else 0
    kind = np.array([PRIMARY if s >= primary_share * lead else SECONDARY for s in sums[:n]]
                    + [SPECIALISED] * (total - n), dtype=object)
    rank = {PRIMARY: 0, SECONDARY: 1, SPECIALISED: 2}
    order = sorted(range(total), key=lambda i: (rank[kind[i]], -sums[i]))
    new = np.zeros(total + 1, dtype=np.int64)
    new[np.array(order, dtype=np.int64) + 1] = np.arange(1, total + 1)
    return Zones(new[label], jobs[order], kind[order] if total else kind, limit)


def jaccard(a, b):
    union = (a | b).sum()
    return float((a & b).sum()) / union if union else 1.0


def sensitivity(cells, grid, mask, weights, radius, share, min_cells, primary_share, specialised, base=None):
    """How far the zones move when one setting changes. One row per case."""
    def run(r, s, w):
        d = job_density(cells, grid, r)
        z = find_zones(pressure_index(d, mask, w), d.sum(axis=0), cells, mask, grid.cell_ha, s, min_cells,
                       primary_share, specialised)
        return z
    base = base or run(radius, share, weights)
    all_jobs = cells.sum()
    present = (cells.reshape(len(cells), -1).sum(axis=1) > 0).astype(float)
    cases = [('share', s, radius, s, weights) for s in (0.05, 0.10, 0.15, 0.20) if abs(s - share) > 1e-9]
    cases += [('radius', r, r, share, weights) for r in (radius * 0.5, radius * 1.5)]
    cases += [('weights', None, radius, share, present)]
    rows = [('base', None, base)] + [(name, value, run(r, s, w)) for name, value, r, s, w in cases]
    out = []
    main = (base.label > 0) & np.isin(base.label, 1 + np.flatnonzero(base.kind == PRIMARY))
    for name, value, z in rows:
        on = z.label > 0
        first = on & np.isin(z.label, 1 + np.flatnonzero(z.kind == PRIMARY))
        out.append({'case': name, 'value': value, 'zones': len(z), 'primary': int((z.kind == PRIMARY).sum()),
                    'area_ha': on.sum() * grid.cell_ha, 'jobs_share': z.jobs.sum() / all_jobs if all_jobs else 0.0,
                    'overlap': jaccard(on, base.label > 0), 'primary_kept': float((first & main).sum()) /
                    main.sum() if main.any() else 1.0})
    return out


def diversity(jobs):
    """Mix of sectors in each row: 0 for a single sector, 1 for an even spread over all sectors."""
    total = jobs.sum(axis=1, keepdims=True)
    p = np.divide(jobs, total, out=np.zeros_like(jobs, dtype=np.float64), where=total > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        h = -np.where(p > 0, p * np.log(p), 0).sum(axis=1)
    return np.abs(h) / math.log(max(jobs.shape[1], 2))


def study_mask(covered, grid, reach=60.0):
    """Close streets and small gaps between parcels so the study area is one surface."""
    n = max(int(math.ceil(reach / grid.cell)), 1)
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    disc = x * x + y * y <= n * n
    padded = np.pad(covered, n, mode='constant')
    closed = ndimage.binary_closing(padded, structure=disc)
    closed = ndimage.binary_fill_holes(closed) if closed.any() else closed
    return closed[n:-n, n:-n] | covered


# ---------------------------------------------------------------- outlines

# Corners of a square of four cell centres: top left 8, top right 4, bottom right 2, bottom left 1. Each case lists the
# edges the outline enters and leaves by, with the inside on its left.
_CASES = {8: 'LT', 4: 'TR', 2: 'RB', 1: 'BL', 12: 'LR', 6: 'TB', 3: 'RL', 9: 'BT', 14: 'LB', 13: 'BR', 11: 'RT', 7: 'TL'}
_SADDLES = {(10, True): ('RT', 'LB'), (10, False): ('LT', 'RB'), (5, True): ('TL', 'BR'), (5, False): ('TR', 'BL')}


def zone_outline(inside, grid, smooth=1.2):
    """Rounded outline of a group of cells, with the same area: [[outline, hole, ...], ...] as open rings."""
    r, c = np.nonzero(inside)
    pad = int(4 * smooth) + 2
    r0, c0 = r.min() - pad, c.min() - pad
    box = np.zeros((r.max() - r0 + 1 + pad, c.max() - c0 + 1 + pad))
    box[r - r0, c - c0] = 1.0
    soft = ndimage.gaussian_filter(box, smooth)
    ranked = np.partition(soft.ravel(), [-len(r) - 1, -len(r)])
    level = (ranked[-len(r)] + ranked[-len(r) - 1]) / 2.0
    up = soft > level
    code = up[:-1, :-1] * 8 + up[:-1, 1:] * 4 + up[1:, 1:] * 2 + up[1:, :-1] * 1
    follow, where = {}, {}

    def crossing(i, j, side):
        a, b = {'T': ((i, j), (i, j + 1)), 'B': ((i + 1, j), (i + 1, j + 1)), 'L': ((i, j), (i + 1, j)),
                'R': ((i, j + 1), (i + 1, j + 1))}[side]
        if (a, b) not in where:
            f = (level - soft[a]) / (soft[b] - soft[a])
            where[a, b] = (grid.west + (c0 + a[1] + f * (b[1] - a[1]) + 0.5) * grid.cell,
                           grid.north - (r0 + a[0] + f * (b[0] - a[0]) + 0.5) * grid.cell)
        return a, b
    for i, j in zip(*np.nonzero((code > 0) & (code < 15))):
        k = int(code[i, j])
        moves = (_CASES[k],) if k in _CASES else _SADDLES[k, bool(soft[i:i + 2, j:j + 2].mean() > level)]
        for start, end in moves:
            follow[crossing(i, j, start)] = crossing(i, j, end)
    rings = []
    while follow:
        first = key = next(iter(follow))
        ring = []
        while key in follow:
            ring.append(where[key])
            key = follow.pop(key)
        if key == first and len(ring) > 3:
            rings.append(np.array(ring))
    area = [_ring_area(ring) for ring in rings]
    out = [[ring] for ring, a in zip(rings, area) if a > 0]
    for ring, a in zip(rings, area):
        if a < 0 and -a > grid.cell ** 2:
            home = next((p for p in out if _contains(p[0], ring[0])), None)
            if home is not None:
                home.append(ring)
    return out


def _ring_area(ring):
    p = ring - ring[0]
    q = np.roll(p, -1, axis=0)
    return float((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum() / 2)


def _contains(ring, point):
    a, b = ring, np.roll(ring, -1, axis=0)
    m = (a[:, 1] > point[1]) != (b[:, 1] > point[1])
    x = a[m, 0] + (point[1] - a[m, 1]) * (b[m, 0] - a[m, 0]) / (b[m, 1] - a[m, 1])
    return bool((point[0] < x).sum() % 2)
