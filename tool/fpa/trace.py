"""Outlines of buildings from the building share of the satellite survey, with right angles (numpy and scipy only).

Used where neither a map nor the lines of a small lot tell the shape: schools, malls, halls and other large sites.
"""
import numpy as np
from scipy import ndimage

STEP = 1.0              # metres, cells of the turned grid
ROUND = 7               # cells: narrower notches and bumps are only noise of a picture with 10 m pixels
JOG = 6.0               # metres, shorter steps in an outline are taken out
HINT = 0.3              # how much the land and the buildings around a building tell about the direction of its walls
DIP = 0.2, 150.0        # two buildings are apart when the share between them falls by this much; m2 of the smallest one
YARD = 150.0, 0.35      # m2, smallest courtyard that is kept, and the most that may be built there: roofs have darker parts too


def directions(shapes):
    """For every polygon a sum that holds the direction of its edges, and their length. Sums of polygons can be added up."""
    xy, ring_start = shapes.xy, shapes.ring_start
    if not len(xy):
        return np.zeros(shapes.n, complex), np.zeros(shapes.n)
    nxt = np.arange(len(xy)) + 1
    nxt[ring_start[1:] - 1] = ring_start[:-1]
    d = xy[nxt] - xy
    long = np.hypot(d[:, 0], d[:, 1])
    owner = np.repeat(shapes.owner, np.diff(ring_start))
    turn = long * np.exp(4j * np.arctan2(d[:, 1], d[:, 0]))
    add = lambda v: np.bincount(owner, weights=v, minlength=shapes.n)
    return add(turn.real) + 1j * add(turn.imag), add(long)


def direction(total, long):
    """Main direction in radians between 0 and a quarter turn, and how clear it is (0 to 1), from sums of `directions`."""
    return float(np.angle(total) / 4 % (np.pi / 2)), float(abs(total) / max(long, 1e-9))


def walls(share, mine, cell, hint):
    """Direction of the walls of a building, in radians between 0 and a quarter turn.

    Where the share falls there is a wall. In the right direction the walls stand in few lines, so the slopes summed along
    these lines are largest. `hint`: a sum of `directions` with a length of at most 1, from the land and buildings around it.
    """
    down, right = np.gradient(share, cell)
    r, c = np.nonzero(mine & (np.hypot(down, right) > 0.02))
    if len(r) < 8:
        return direction(hint, 1)[0]
    x, y, gx, gy = c * cell, -r * cell, right[r, c], -down[r, c]

    def score(angle):
        total = 0.0
        for a in (angle, angle + np.pi / 2):
            along = x * np.cos(a) + y * np.sin(a)
            line = np.bincount(np.round((along - along.min()) / 2).astype(np.int64), weights=gx * np.cos(a) + gy * np.sin(a))
            total += (ndimage.uniform_filter1d(line, 3, mode='constant') ** 2).sum()
        return total * (1 + HINT * (hint * np.exp(-4j * angle)).real)
    angles = np.radians(np.arange(0, 90, 5.0))
    best = max(angles, key=score)
    for turn in (2.5, 1.25):
        best = max((best - np.radians(turn), best, best + np.radians(turn)), key=score)
    return float(best % (np.pi / 2))


def split(share, mine, cell):
    """Number the buildings of a built area from 1: a line of lower share divides it. 0 lies outside and on the lines."""
    seeds, birth, lead = np.zeros(share.shape, np.int32), [0.0], [0]

    def find(v):
        while lead[v] != v:
            v = lead[v]
        return v
    for level in np.arange(0.95, 0.5, -0.05):
        label, n = ndimage.label((share >= level) & mine)
        size = np.bincount(label.ravel(), minlength=n + 1) * cell ** 2
        at = seeds > 0
        inside = {}
        for k, v in np.unique(np.column_stack([label[at], seeds[at]]), axis=0).tolist():
            inside.setdefault(k, set()).add(find(v))
        for have in inside.values():
            if len(have) > 1:                                               # they meet: the fainter ones join the clearest
                first = max(have, key=lambda v: birth[v])
                for v in have - {first}:
                    if birth[v] - level < DIP[0] - 1e-6:
                        lead[v] = first
        size[[0] + list(inside)] = 0
        new = np.flatnonzero(size >= DIP[1])                                # new buildings come up
        if len(new):
            name = np.zeros(n + 1, np.int32)
            name[new] = np.arange(len(lead), len(lead) + len(new))
            lead.extend(name[new].tolist())
            birth.extend([level] * len(new))
            seeds = np.maximum(seeds, name[label])
    root = np.array([find(v) for v in range(len(lead))])
    names = np.unique(root[1:])
    if len(names) < 2:
        return mine.astype(np.int32)
    number = np.zeros(len(lead), np.int32)
    number[names] = np.arange(1, len(names) + 1)
    cost = np.round((1 - np.clip(share, 0, 1)) * 250).astype(np.uint8)
    out = ndimage.watershed_ift(cost, number[root][seeds]) * mine
    return np.where(_between(out) & (share < 0.9), 0, out)


def _between(label):
    """Cells that touch a cell of another building."""
    high = ndimage.maximum_filter(label, 3)
    low = ndimage.minimum_filter(np.where(label > 0, label, 1 << 30), 3)
    return (label > 0) & ((high != label) | (low != label))


def building(share, mine, grid, angle):
    """The outline of one building: [[outline, hole, ...], ...] in the system of the grid, all with right angles.

    share   how much of every cell is built (0 to 1), a window of the survey with some room around the building
    mine    cells of the window that may belong to it: the cells of its neighbours are left out
    grid    position of the window
    angle   direction of the walls
    """
    built = share * mine
    size = built.sum() * grid.cell ** 2
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])      # columns: the two directions
    rows, cols = built.shape
    ends = np.array([[0, 0], [cols, 0], [cols, -rows], [0, -rows]]) * grid.cell + [grid.west, grid.north]
    q = ends.dot(turn)
    (u0, v0), (u1, v1) = np.floor(q.min(axis=0)), np.ceil(q.max(axis=0))
    u, v = np.meshgrid(np.arange(u0, u1, STEP) + STEP / 2, np.arange(v0, v1, STEP) + STEP / 2)
    at = np.stack([u, v], axis=-1).dot(turn.T)
    col, row = (at[..., 0] - grid.west) / grid.cell - 0.5, (grid.north - at[..., 1]) / grid.cell - 0.5
    fine = ndimage.map_coordinates(built, [row, col], order=1, mode='constant')
    # The level at which the outline holds as much area as the survey shows
    low, high, best = 0.2, 0.8, None
    for _ in range(7):
        level = (low + high) / 2
        cells = _plain(fine > level, fine)
        area = cells.sum() * STEP ** 2
        if best is None or abs(area - size) < abs(best[0] - size):
            best = area, cells
        low, high = (level, high) if area > size else (low, level)
    out = []
    for ring_set in _rings(best[1]):
        rings = [_square(r * STEP + [u0, v0]) for r in ring_set]
        if rings[0] is not None:
            out.append([r.dot(turn.T) for r in rings if r is not None])
    return out


def _plain(cells, share):
    """Without notches, bumps and small holes."""
    pad = np.pad(cells, ROUND, mode='constant').astype(np.uint8)
    for work in (ndimage.maximum_filter1d, ndimage.minimum_filter1d, ndimage.minimum_filter1d, ndimage.maximum_filter1d):
        pad = work(work(pad, ROUND, axis=0, mode='constant'), ROUND, axis=1, mode='constant')
    pad = pad > 0
    holes, n = ndimage.label(~pad)
    if n > 1:
        size = np.bincount(holes.ravel(), minlength=n + 1)
        built = np.bincount(holes.ravel(), weights=np.pad(share, ROUND, mode='constant').ravel(), minlength=n + 1)
        fill = (size * STEP ** 2 < YARD[0]) | (built > YARD[1] * size)
        fill[[0, holes[0, 0]]] = False                                      # the building itself, and what is outside
        pad |= fill[holes]
    return pad[ROUND:-ROUND, ROUND:-ROUND]


def _rings(cells):
    """Edges of groups of cells as rings of corners (column, row), each outline with its holes."""
    label, n = ndimage.label(cells)
    out = []
    for k, box in enumerate(ndimage.find_objects(label), 1):
        mine = np.pad(label[box] == k, 1, mode='constant')
        step = {}
        # Edges run with the inside on the left; the rows of the turned grid go up.
        r, c = np.nonzero(mine & ~np.roll(mine, 1, axis=0))
        step.update({(b, a, 0): (b + 1, a) for a, b in zip(r.tolist(), c.tolist())})            # lower edge, to the right
        r, c = np.nonzero(mine & ~np.roll(mine, -1, axis=0))
        step.update({(b + 1, a + 1, 2): (b, a + 1) for a, b in zip(r.tolist(), c.tolist())})    # upper edge, to the left
        r, c = np.nonzero(mine & ~np.roll(mine, -1, axis=1))
        step.update({(b + 1, a, 1): (b + 1, a + 1) for a, b in zip(r.tolist(), c.tolist())})    # right edge, up
        r, c = np.nonzero(mine & ~np.roll(mine, 1, axis=1))
        step.update({(b, a + 1, 3): (b, a) for a, b in zip(r.tolist(), c.tolist())})            # left edge, down
        rings = []
        while step:
            key = first = next(iter(step))
            ring, way = [], None
            while key in step:
                if key[2] != way:
                    ring.append(key[:2])
                way = key[2]
                x, y = step.pop(key)
                # At a corner that two cells share, turn left first so that the ring stays with its own cell.
                key = next(((x, y, w % 4) for w in (way + 1, way, way + 3) if (x, y, w % 4) in step), None)
            if way == first[2] and len(ring) > 1:
                ring = ring[1:]
            ring = np.array(ring, dtype=float) + [box[1].start - 1, box[0].start - 1]
            rings.append(ring)
        area = [_area(r) for r in rings]
        main = int(np.argmax(area))
        out.append([rings[main]] + [r for i, r in enumerate(rings) if i != main and area[i] < 0])
    return out


def _area(ring):
    q = np.roll(ring, -1, axis=0)
    return float((ring[:, 0] * q[:, 1] - q[:, 0] * ring[:, 1]).sum() / 2)


def _square(ring):
    """A ring with right angles without steps shorter than JOG. The two walls beside a step meet in the middle of it."""
    p = ring.copy()
    while len(p) > 4:
        d = np.roll(p, -1, axis=0) - p
        long = np.abs(d).sum(axis=1)
        k = int(long.argmin())
        if long[k] >= JOG:
            break
        n = len(p)
        before, after = (k - 1) % n, (k + 1) % n                    # the walls beside the step k -> k + 1
        axis = int(np.abs(d[k]).argmax())                           # the step runs along this axis
        w = long[before], long[after]
        same = np.dot(d[before], d[after]) > 0
        level = (p[k, axis] * w[0] + p[after, axis] * w[1]) / (w[0] + w[1]) if same else \
            (p[k, axis] if w[0] < w[1] else p[after, axis])
        if same:
            p[before, axis] = p[k, axis] = p[after, axis] = p[(k + 2) % n, axis] = level
            p = np.delete(p, [k, after], axis=0)
        else:                                                       # a thin bump or notch: cut it off at its shorter wall
            cut = min(w)
            other = 1 - axis
            if w[0] <= w[1]:
                p[after, other] = p[before, other]
                p = np.delete(p, [before, k], axis=0)
            else:
                p[k, other] = p[(k + 2) % n, other]
                p = np.delete(p, [after, (k + 2) % n], axis=0)
            if cut <= 0 and len(p) < 4:
                break
    p = p[np.abs(np.roll(p, -1, axis=0) - p).sum(axis=1) > 1e-6]
    return p if len(p) >= 4 and abs(_area(p)) > 4 else None
