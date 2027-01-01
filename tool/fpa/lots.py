"""What a piece of land tells about the building on it (numpy and scipy only).

A land use layer drawn lot by lot is more exact than any map of buildings. The lots give the direction of a building, the line
that it does not cross, and, together with the neighbours, how far it usually stands from the edge of its land.
Compared with 1,820 buildings of Jeddah that people drew by hand, an outline that follows the sides of the lot at the distances
that a machine-made outline has is closer to the real one (67% of the buildings share more than three quarters of their area
with it) than the machine-made outline itself (58%).
"""
import numpy as np
from scipy.spatial import cKDTree

STRAIGHT = 0.8                  # metres: a corner closer than this to the line between its neighbours is no corner
SHORT = 3.0                     # metres: a shorter side is a cut corner
SAME = np.sin(np.radians(10))   # two sides that turn less than this are one side
SHARP = np.sin(np.radians(30))  # two sides that turn back by more than this meet too far away: something is missing between them
WIDER = 1.2, 10.0               # share, and square metres: more than the lot itself that its sides may enclose
INWARD = 1.5                    # metres a lot may bend inwards and still count as convex
MOST = 8                        # sides
OPPOSITE = np.cos(np.radians(20))   # two sides that face each other


class Sides(object):
    """The straight sides of convex lots, counter-clockwise.

    point, normal   (lots, sides, 2): a point on each side and its direction to the inside, NaN after the last side
    count           number of sides, 0 for a lot that is not convex or has too many sides
    """

    def __init__(self, point, normal, count):
        self.point, self.normal, self.count = point, normal, count

    def distance(self, lot, xy):
        """Distance of points from every side of their lot, positive on the inside. NaN for sides that do not exist."""
        d = xy[:, None, :] - self.point[lot]
        return (d * self.normal[lot]).sum(axis=2)

    def shape(self, lot, back):
        """The lots `lot` with every side moved inwards by `back` (lots, sides). Returns corners, first corner of each and `ok`."""
        n = self.count[lot]
        point = self.point[lot] + self.normal[lot] * back[:, :, None]
        normal = self.normal[lot]
        many = len(lot)
        nxt = (np.arange(MOST)[None] + 1) % np.maximum(n, 1)[:, None]
        rows = np.arange(many)[:, None]
        p2, n2 = point[rows, nxt], normal[rows, nxt]
        # corner between side j and side j + 1
        c1, c2 = (normal * point).sum(axis=2), (n2 * p2).sum(axis=2)
        with np.errstate(divide='ignore', invalid='ignore'):
            det = normal[:, :, 0] * n2[:, :, 1] - normal[:, :, 1] * n2[:, :, 0]
            corner = np.stack([(c1 * n2[:, :, 1] - c2 * normal[:, :, 1]) / det,
                               (normal[:, :, 0] * c2 - n2[:, :, 0] * c1) / det], axis=2)
            before = corner[rows, (np.arange(MOST)[None] - 1) % np.maximum(n, 1)[:, None]]
            along = np.stack([normal[:, :, 1], -normal[:, :, 0]], axis=2)       # direction of travel, inside on the left
            length = ((corner - before) * along).sum(axis=2)
            used = np.arange(MOST)[None] < n[:, None]
            ok = (n >= 3) & np.where(used, length > 0.5, True).all(axis=1) & np.where(used, det > 0, True).all(axis=1)
        return corner, used, ok


def read(xy, ring_start, owner, n):
    """Sides of the lots given as rings. Only lots of one ring are read, or of one large ring with small ones beside it."""
    point = np.full((n, MOST, 2), np.nan)
    normal = np.full((n, MOST, 2), np.nan)
    count = np.zeros(n, dtype=np.int64)
    size = np.diff(ring_start)
    rings = np.bincount(owner, minlength=n)
    first = np.searchsorted(owner, np.arange(n))                    # the rings are in the order of their lots
    lots = np.flatnonzero((rings == 1) & (size[np.minimum(first, max(len(size) - 1, 0))] >= 3)) if len(size) else np.zeros(0, int)
    ring = first[lots]
    for v in np.unique(size[ring]):
        if v > 60:
            continue
        mine = size[ring] == v
        at = ring_start[ring[mine]][:, None] + np.arange(v)
        _read(xy[at], lots[mine], point, normal, count)
        # Sides that enclose much more than the lot itself were not read well
        corner, used, ok = Sides(point, normal, count).shape(lots[mine], np.zeros((mine.sum(), MOST)))
        corner = np.where(used[:, :, None], corner, corner[np.arange(len(corner)), np.maximum(count[lots[mine]], 1) - 1][:, None])
        most = WIDER[0] * np.abs(_area(xy[at])) + WIDER[1]
        count[lots[mine][~(ok & (np.nan_to_num(np.abs(_area(corner)), nan=np.inf) <= most))]] = 0
    return Sides(point, normal, count)


def _area(p):
    """Area of polygons with the same number of corners, (polygons, corners, 2)."""
    p = p - p[:, :1]                                                    # large coordinates would cost digits
    turn = np.roll(p, -1, axis=1)
    return 0.5 * (p[:, :, 0] * turn[:, :, 1] - turn[:, :, 0] * p[:, :, 1]).sum(axis=1)


def _read(p, who, point, normal, count):
    """Lots with the same number of corners: p is (lots, corners, 2)."""
    turn = np.roll(p, -1, axis=1)
    area = (p[:, :, 0] * turn[:, :, 1] - turn[:, :, 0] * p[:, :, 1]).sum(axis=1)
    p = np.where((area > 0)[:, None, None], p, p[:, ::-1])
    corners = p                                                         # all of them, for the test of convexity
    # 1. Leave out corners that are none, one by one
    while p.shape[1] > 3:
        a, c = np.roll(p, 1, axis=1), np.roll(p, -1, axis=1)
        d = c - a
        long = np.hypot(d[:, :, 0], d[:, :, 1])
        off = np.abs(d[:, :, 0] * (p[:, :, 1] - a[:, :, 1]) - d[:, :, 1] * (p[:, :, 0] - a[:, :, 0])) / np.maximum(long, 1e-6)
        worst = off.argmin(axis=1)
        drop = off[np.arange(len(p)), worst] < STRAIGHT
        if not drop.any():
            break
        if not drop.all():                                              # the finished ones go on without the others
            _sides(p[~drop], corners[~drop], who[~drop], point, normal, count)
        p, corners, who, worst = p[drop], corners[drop], who[drop], worst[drop]
        keep = np.ones(p.shape[:2], dtype=bool)
        keep[np.arange(len(p)), worst] = False
        p = p[keep].reshape(len(p), -1, 2)
    if len(p):
        _sides(p, corners, who, point, normal, count)


def _sides(p, corners, who, point, normal, count):
    d = np.roll(p, -1, axis=1) - p
    long = np.hypot(d[:, :, 0], d[:, :, 1])
    use = long >= SHORT
    d = d / np.maximum(long, 1e-9)[:, :, None]
    v = p.shape[1]
    rows = np.arange(len(p))[:, None]

    def turns():
        last = np.maximum.accumulate(np.where(use, np.arange(v)[None], -1), axis=1)
        prev = np.roll(last, 1, axis=1)
        prev[:, 0] = last[:, -1]
        prev = np.where(prev < 0, last[:, -1:], prev)                   # the last used side before this one, going round
        q = d[rows, prev]
        return prev, q[:, :, 0] * d[:, :, 1] - q[:, :, 1] * d[:, :, 0], (q * d).sum(axis=2) > 0, use & (prev != np.arange(v)[None])

    # 2. Of two sides that follow each other with nearly the same direction, the longer one stays
    for _ in range(v):
        prev, sine, ahead, real = turns()
        same = real & (np.abs(sine) < SAME) & ahead
        if not same.any():
            break
        i = np.flatnonzero(same.any(axis=1))
        j = same[i].argmax(axis=1)
        k = prev[i, j]
        shorter = np.where(long[i, j] < long[i, k], j, k)
        use[i, shorter] = False
    # 3. The short side at the end of a narrow lot is no cut corner: without it the long sides would meet far away
    prev, sine, ahead, real = turns()
    for i, b in zip(*np.nonzero(real & ~ahead & (sine < SHARP))):
        between = (prev[i, b] + 1 + np.arange((b - prev[i, b] - 1) % v)) % v
        if len(between):
            use[i, between[long[i, between].argmax()]] = True
    n = use.sum(axis=1)
    inner = np.stack([-d[:, :, 1], d[:, :, 0]], axis=2)
    dist = ((corners[:, :, None, :] - p[:, None, :, :]) * inner[:, None, :, :]).sum(axis=3).min(axis=1)
    good = (n >= 3) & (n <= MOST) & np.where(use, dist >= -INWARD, True).all(axis=1)
    if not good.any():
        return
    p, inner, use, who, n = p[good], inner[good], use[good], who[good], n[good]
    place = np.cumsum(use, axis=1) - 1
    row, col = np.nonzero(use)
    point[who[row], place[row, col]] = p[row, col]
    normal[who[row], place[row, col]] = inner[row, col]
    count[who] = n


def edges(sides, lot, xy, start):
    """Distance of the outermost corner of every shape from every side of its lot, negative where the shape crosses the line."""
    which = np.repeat(np.arange(len(lot)), np.diff(start))
    reach = np.minimum.reduceat(sides.distance(lot[which], xy), start[:-1], axis=0)
    return np.where(np.isfinite(reach), reach, 1e9)


def common_way(sides, lot, edge, place, at, near=40, reach=250.0, least=6, hold=0.25, step=50.0, turns=25, most=3):
    """The way by which the shapes around each of the places `at` stand beside their land, all together.

    A map is often drawn over a picture that was not quite in place, so everything around is off by nearly the same way. It is
    found from the `near` shapes at `place`, with their lots and `edge` (see edges): the smallest way after which they cross
    the lines of their lots least. Moving every building on its own fits the lots better but the real outlines worse, as the
    official outlines of San Francisco and Washington show.
    """
    out = np.zeros((len(at), 2))
    ok = np.isfinite(place).all(axis=1)
    lot, edge, place = lot[ok], edge[ok], place[ok]
    if len(lot) < least or not len(at):
        return out
    side = np.argsort(edge, axis=1)[:, :most]                       # only the nearest lines can be crossed
    row = np.arange(len(lot))[:, None]
    edge, normal = np.r_[edge[row, side], np.full((1, most), 1e9)], np.nan_to_num(sides.normal[lot])[row, side]
    normal = np.concatenate([normal, np.zeros((1, most, 2))])
    node, home = np.unique(np.floor(np.nan_to_num(at) / step).astype(np.int64), axis=0, return_inverse=True)
    near = min(near, len(lot))
    far, which = cKDTree(place).query((node + 0.5) * step, k=near, distance_upper_bound=reach)
    which = np.where(np.isfinite(far), which, len(lot)).reshape(len(node), near)
    count = (which < len(lot)).sum(axis=1)
    best = np.zeros((len(node), 2))
    enough = np.flatnonzero(count >= least)
    for a in range(0, len(enough), 20000):
        now = enough[a:a + 20000]
        way = np.zeros((len(now), 2))
        open_ = np.arange(len(now))                                 # neighbourhoods that still move
        for _ in range(turns):
            w = which[now[open_]]
            n, v, many = normal[w], way[open_], count[now[open_]]
            over = -(edge[w] + n[..., 0] * v[:, 0, None, None] + n[..., 1] * v[:, 1, None, None])
            pull = np.where(over > 0, np.minimum(1, 1 / np.maximum(over, 1e-9)), 0)         # beyond 1 m it grows no more
            stay = hold * many * np.minimum(1, 1 / np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-9))
            x, y = pull * n[..., 0], pull * n[..., 1]
            xx, xy, yy = (x * n[..., 0]).sum(axis=(1, 2)) + stay, (x * n[..., 1]).sum(axis=(1, 2)), (
                y * n[..., 1]).sum(axis=(1, 2)) + stay
            right = (x * over).sum(axis=(1, 2)) - stay * v[:, 0], (y * over).sum(axis=(1, 2)) - stay * v[:, 1]
            det = xx * yy - xy * xy
            go = 0.7 * np.column_stack([right[0] * yy - right[1] * xy, right[1] * xx - right[0] * xy]) / det[:, None]
            way[open_] += go
            open_ = open_[np.abs(go).max(axis=1) > 0.01]
            if not len(open_):
                break
        best[now] = way
    return best[np.ravel(home)]


def smallest_move(sides, lot, edge, slack=0.5, most=8.0, turns=40):
    """The shortest way to bring every shape at least `slack` metres into its lot, for shapes with these `edges`.

    Returns (shapes, 2) and `ok`. Where the room is too narrow for that, the shape goes to the middle.
    """
    normal = np.nan_to_num(sides.normal[lot])
    slack = np.broadcast_to(slack, (len(lot),))[:, None]
    move = np.zeros((len(lot), 2))
    for _ in range(turns):
        gap = slack - (edge + (normal * move[:, None, :]).sum(axis=2))
        push = gap > 0.05
        if not push.any():
            break
        move += (normal * (gap * push)[:, :, None]).sum(axis=1) / np.maximum(push.sum(axis=1), 1)[:, None]
    return move, (np.hypot(move[:, 0], move[:, 1]) <= most) & (sides.count[lot] >= 3)


def room(sides, lot, edge):
    """Half of the smallest room between every shape and two opposite lines of its lot, NaN where no two are opposite.

    It is the same wherever the shape stands on the lot, so it tells how far the buildings of a neighbourhood keep from the
    lines also when the whole map is out of place.
    """
    out = np.full(len(lot), np.nan)
    normal = np.nan_to_num(sides.normal[lot])
    for i in range(MOST):
        for j in range(i + 1, MOST):
            facing = ((normal[:, i] * normal[:, j]).sum(axis=1) < -OPPOSITE) & (edge[:, i] < 1e8) & (edge[:, j] < 1e8)
            out = np.fmin(out, np.where(facing, (edge[:, i] + edge[:, j]) / 2, np.nan))
    return out


def width(sides, lot):
    """Depth of the lot behind every side: the distance to its farthest corner."""
    corner, used, ok = sides.shape(lot, np.zeros((len(lot), MOST)))
    d = ((corner[:, None, :, :] - sides.point[lot][:, :, None, :]) * sides.normal[lot][:, :, None, :]).sum(axis=3)
    d = np.where(used[:, None, :], d, -np.inf).max(axis=2)
    return np.where(used & ok[:, None], d, np.nan)
