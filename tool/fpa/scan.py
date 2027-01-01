"""Looks at the study area in the newest satellite images: where buildings stand now, and how high they are.

The whole area is read once. What the images show is kept as a survey: a fine grid of building share and height that the
buildings are drawn and measured from.
"""
import datetime
import zlib
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import engine, geo, model, sentinel, vision
from .net import SourceUnavailable

BLOCK = 1024                # image pixels read at once, as the files are stored
CORE, EDGE = 256, 32        # pixels the model answers for at once, and the extra pixels it sees around them
CELL = 10.0 / vision.FINE   # metres
NEWEST = 3                  # newest images used for every place: they show what stands there now
SEASON = 91                 # days: one image from each of the three seasons before is used as well
CLEAR = 0.92                # part of the land an image must show to be taken before older ones
LOW_SUN = 10                # degrees: with a lower sun the shadows hide the buildings, so such an image is not used
DIM = 20                    # with a lower sun than this some buildings are still hidden, so those seen in other seasons stay
SEEN = 0.5                  # building share from which a cell counts as built
FLAT = 0.06                 # ground with less contrast than this within 40 m is bare: no building stands there
TONE = 0.09                 # ground beside it is bare too when its colours differ less than this
HARDLY = 0.06               # a mapped building with a smaller share than this in the newest images may be gone
BEFORE = 0.35               # it is gone when it had at least this share in older images; some kinds are never recognised
ALIKE = 0.5                 # the place did not change when the old and the new image go together more than this
CHANGED = 0.28              # nor when its own brightness changed less than this part of the brightness around it
NOTHING = 0.02              # with a smaller share than this over the whole year, no image of the year shows a building
SHADE = 600                 # near infrared (0-10000) below which a place lies in deep shadow, so nothing can be told of it
BIG = 300.0                 # m2, smallest building that is compared with older images
PAST = 6                    # years between the old and the newest image
WINDOW, WINDOWS = 64, 250   # pixels of the squares looked at in older images, and the most squares
GREW = 1.6, 6.0             # a recorded height is out of date when the image shows more than this times it plus these metres
TALL, AROUND = 600.0, 80.0  # m2, smallest building checked for that, and metres around it where nothing may be as tall
PLANNED = 150.0, 0.5, 200.0 # a recorded height from the first value on (m) is checked where the images show less than this part of it,
                            # for buildings from the last value on (m2)
SHADOW = 0.40, 0.85, 110.0  # part of a shadow that is looked at, and how long the shadow must be (m)
DARK = 0.6, 0.15            # a pixel with less than this part of the usual light lies in the shadow; the tower is not there when no line
                            # along the shadow has more than the second part of its pixels in the dark
LEVELS = 125                # steps in which a share is kept
SHIFT, SQUARE = 4, 256      # cells: the images can lie so far beside the land, one move for every square
STAY = 4e-4, 4e-3           # what a move costs, and what it costs to move in another way than the rest of the image
UNKNOWN = 255
HIDDEN = 0, 1, 8, 9, 10     # kinds of pixels that show no ground: no data, broken, clouds. The kind `cloud shadow` is not among them,
                            # because the shadow of a tower is often taken for one
LAND = 4, 5, 7              # plants, bare or built land, and land that was not told apart
LOST = 1.3, 3.2             # how sure it is that a place was razed: the first value, less this for every step of likeness
LEFT = 0.9                  # a place that kept more of its contrast than this was not razed
RAZED = (0.6, 0.6, 0.15), (0.6, 0.3, 0.1)   # razed land: (part of the contrast left, highest share now below it, and above it) for
                            # outlines by a computer and by people. People also draw what was built since the older image


class Seen(object):
    """What the images show of some shapes, one value for each.

    cells    cells of the shape that an image shows
    now      building share in the newest images (0 to 1), NaN where nothing is known
    year     building share over the whole year
    height   metres, NaN where hardly anything built is seen
    flat     part of the shape that is flat bare ground
    green    highest vegetation index of the year (0 to 1)
    peak     highest building share now inside the shape
    lost     how sure it is that the place was razed in the last years (see `lost`), and
    kept     the part of its contrast that is left
    alike    how much it looks as it did some years ago (see `likeness`)
    """

    def __init__(self, n):
        for name in ('cells', 'now', 'year', 'height', 'flat', 'green', 'peak', 'weight', 'lost', 'kept', 'alike'):
            setattr(self, name, np.zeros(n))

    def finish(self):
        with np.errstate(divide='ignore', invalid='ignore'):
            self.height = np.where(self.weight > 0.02 * self.cells, self.height / self.weight, np.nan)
            self.now, self.year = (np.where(self.cells > 0, v / self.cells, np.nan) for v in (self.now, self.year))
            self.flat, self.green, self.alike = (np.where(self.cells > 0, v / self.cells, 0)
                                                 for v in (self.flat, self.green, self.alike))
            self.lost, self.kept = (np.where(self.cells > 0, v / self.cells, w) for v, w in ((self.lost, -5), (self.kept, 1)))
        self.peak[self.cells == 0] = np.nan
        return self


class Survey(object):
    """Building share and height of the whole area on a grid of 2.5 m, packed in blocks of 10 x 10 km."""

    def __init__(self, epsg):
        self.epsg = epsg
        self.blocks = OrderedDict()         # (tile, block) -> packed layers
        self.scenes = {}                    # tile -> newest images
        self.days, self.places, self.device = set(), 0, ''

    @property
    def newest(self):
        return max(self.days) if self.days else None

    def keep(self, key, block, share, year, tall, known, flat, green, light, lost, kept):
        """Store a block. The height of a cell is taken together with that of the cells beside it, by their share."""
        soft = lambda v: ndimage.uniform_filter(v, 3)
        weight = np.maximum(share, year)
        tall = soft(weight * tall) / np.maximum(soft(weight), 1e-3)
        small = lambda v: np.where(known, np.round(np.clip(v, 0, 1) * LEVELS), UNKNOWN).astype(np.uint8)
        layers = (small(share), small(year), np.clip(np.round(np.sqrt(np.maximum(tall, 0)) * 12), 0, 255).astype(np.uint8),
                  np.packbits(flat), green, light, lost, kept)
        self.blocks[key, block] = tuple(zlib.compress(v.tobytes(), 1) for v in layers)

    def raw(self, key, block, layer):
        """One stored layer of a block as it was packed: 0 share now, 1 share over the year, 2 height."""
        n = BLOCK * vision.FINE
        return np.frombuffer(zlib.decompress(self.blocks[key, block][layer]), dtype=np.uint8).reshape(n, n)

    def read(self, key, block):
        """Share now, share over the year, known cells and bare ground of a block."""
        now, year = self.raw(key, block, 0), self.raw(key, block, 1)
        known = now != UNKNOWN
        fine = lambda v: v.repeat(vision.FINE, axis=0).repeat(vision.FINE, axis=1)
        now, year = (np.where(known, v, 0).astype(np.float32) / LEVELS for v in (now, year))
        sure, kept = self.change(key, block)
        razed = fine((sure > 0) & (kept < RAZED[0][0])) & (now < RAZED[0][1])
        return now, year, known, fine(self.flat(key, block)) | razed

    def flat(self, key, block):
        """Flat bare ground, one value per 10 m."""
        bits = np.frombuffer(zlib.decompress(self.blocks[key, block][3]), dtype=np.uint8)
        return np.unpackbits(bits).reshape(BLOCK, BLOCK).astype(bool)

    def ground(self, key, block):
        """Highest vegetation index of the year (0 to 1) and usual light (0 to 10000), one value per 10 m."""
        return self._coarse(key, block, 4) / 250.0, self._coarse(key, block, 5) * 16.0

    def change(self, key, block):
        """How sure it is that a place was razed in the last years, and the part of its contrast that is left."""
        return self._coarse(key, block, 6) / 20.0 - 5, self._coarse(key, block, 7) / 100.0

    def likeness(self, key, block):
        """How much a place looks as it did some years ago (-1 to 1), one value per 10 m. 0 where it got far more contrast, as land
        does on which something was built, and where no older image shows it."""
        sure, kept = self.change(key, block)
        like = (LOST[0] - np.log2(np.maximum(kept, 0.03)) - sure) / LOST[1]
        return np.where((sure > -5) & (kept < 2.5), like, 0).astype(np.float32)

    def _coarse(self, key, block, layer):
        return np.frombuffer(zlib.decompress(self.blocks[key, block][layer]), dtype=np.uint8).reshape(BLOCK, BLOCK)

    def grid(self, key, block):
        n = BLOCK * vision.FINE
        return _grid(key, block, (n, n))

    def around(self, key, block, shapes, boxes=None, margin=0.0):
        """Which shapes of the working coordinate system touch a block, and their corners in the system of its tile."""
        g = self.grid(key, block)
        west, south, east, north = g.west, g.north - g.rows * g.cell, g.west + g.cols * g.cell, g.north
        boxes = shapes.boxes() if boxes is None else boxes
        if key[1] != self.epsg:                                 # the block in the working system, with some room
            x = np.r_[np.linspace(west, east, 9), np.linspace(west, east, 9), np.full(9, west), np.full(9, east)]
            y = np.r_[np.full(9, south), np.full(9, north), np.linspace(south, north, 9), np.linspace(south, north, 9)]
            p = _moved(np.column_stack([x, y]), key[1], self.epsg)
            (west, south), (east, north) = p.min(axis=0) - 5, p.max(axis=0) + 5
        near = (boxes[:, 0] <= east + margin) & (boxes[:, 2] >= west - margin) & (boxes[:, 1] <= north + margin) & (
            boxes[:, 3] >= south - margin)
        part = shapes.select(near)
        return np.flatnonzero(near), _moved(part.xy, self.epsg, key[1]), part.ring_start, part.owner

    def line_up(self, *shapes):
        """Move the survey so that its buildings lie on the shapes: the images can lie some metres beside the land.

        Every square of 640 m gets the move with which its buildings fit best, and between the squares it changes little by little.
        The model learned from maps that were moved the same way. Returns the usual move in metres."""
        fits = {}
        for v in shapes:
            box = v.boxes()
            for key, block in self.blocks:
                near = self.around(key, block, v, box)
                if len(near[0]):
                    now, year = self.raw(key, block, 0), self.raw(key, block, 1)
                    share = np.where(now == UNKNOWN, UNKNOWN, np.maximum(now, year))
                    one, old = _fits(share, self.grid(key, block).cover(*near[1:])), fits.get((key, block))
                    fits[key, block] = one if old is None else old if one is None else tuple(x + y for x, y in zip(one, old))
        far = []
        for tile in {key for key, _ in fits}:
            mine = {k: v for k, v in fits.items() if k[0] == tile and v is not None}
            if not mine:
                continue
            common = _best(sum(v[0].sum(axis=(2, 3)) for v in mine.values()), (0, 0), STAY[0])
            for at in [k for k in self.blocks if k[0] == tile]:
                move = _moves(*mine[at], common) if at in mine else np.tile(common.reshape(2, 1, 1).astype(float), (1,) + (
                    BLOCK * vision.FINE // SQUARE,) * 2)
                if move.any():
                    self._shift(at, move)
                far += [np.abs(move).max(axis=0).mean()] * (at in mine)
        return float(np.mean(far)) * CELL if far else 0.0

    def _shift(self, at, move):
        """Move the packed layers of a block by whole cells."""
        n, squares = BLOCK * vision.FINE, move.shape[1]
        line = np.arange(n, dtype=np.int32)
        if (move == move[:, :1, :1]).all():
            down, across = move[:, 0, 0].astype(int)
            place = np.ix_(np.clip(line - down, 0, n - 1), np.clip(line - across, 0, n - 1))
        else:
            at_square = np.clip((np.arange(n) + 0.5) / SQUARE - 0.5, 0, squares - 1)
            low = np.minimum(at_square.astype(np.int64), squares - 2)
            part = (at_square - low).astype(np.float32)
            down, across = (np.round(_between(m.astype(np.float32), low, part)).astype(np.int32) for m in move)
            place = np.clip(line[:, None] - down, 0, n - 1), np.clip(line[None] - across, 0, n - 1)
        layers = list(self.blocks[at])
        for k in range(3):
            layers[k] = zlib.compress(self.raw(*at, layer=k)[place].tobytes(), 1)
        self.blocks[at] = tuple(layers)

    def measure(self, shapes, progress=lambda share: None):
        """What the images show of every shape."""
        out, boxes = Seen(shapes.n), shapes.boxes()
        for k, (key, block) in enumerate(self.blocks):
            who, xy, ring_start, owner = self.around(key, block, shapes, boxes)
            if len(who):
                grid = self.grid(key, block)
                o, at = grid.cells(xy, ring_start, owner)
                share = self.raw(key, block, 0)
                known = share.ravel()[at] != UNKNOWN
                o, at = o[known], at[known]
                now = share.ravel()[at]
                now = now.astype(np.float32) / LEVELS
                year = self.raw(key, block, 1).ravel()[at].astype(np.float32) / LEVELS
                tall = (self.raw(key, block, 2).ravel()[at].astype(np.float32) / 12) ** 2
                pixel = at // grid.cols // vision.FINE, at % grid.cols // vision.FINE
                weight = np.maximum(now, year)
                add = lambda v: np.bincount(o, weights=v, minlength=len(who))
                razed, kept = self.change(key, block)
                for name, v in (('cells', None), ('now', now), ('year', year), ('weight', weight), ('height', weight * tall),
                                ('flat', self.flat(key, block)[pixel]), ('green', self.ground(key, block)[0][pixel]),
                                ('lost', razed[pixel]), ('kept', kept[pixel]),
                                ('alike', self.likeness(key, block)[pixel])):
                    getattr(out, name)[who] += add(v)
                np.maximum.at(out.peak, who[o], now)
            progress((k + 1) / float(len(self.blocks)))
        return out.finish()


def _between(values, low, part):
    """Values of the squares at every cell, changing little by little from one square to the next."""
    rows = values[low] * (1 - part)[:, None] + values[low + 1] * part[:, None]
    return rows[:, low] * (1 - part) + rows[:, low + 1] * part


def _fits(share, there):
    """How well the packed share of each square lies on `there` after every move, and in which squares that tells anything.

    None when no square tells anything."""
    n, most = len(share) // SQUARE, 2 * SHIFT + 1
    # Squares with hardly any building, or with hardly any gap between them, tell nothing.
    part = lambda v: v.reshape(n, SQUARE, n, SQUARE).mean(axis=(1, 3))
    use = part(there)
    use = (use > 0.03) & (use < 0.97) & (part((share > SEEN * LEVELS) & (share != UNKNOWN)) > 0.03)
    if not use.any():
        return None
    value = np.clip(np.arange(256) / float(LEVELS), 1e-3, 1 - 1e-3)
    sure = np.clip(np.log(value / (1 - value)), -4, 4).astype(np.float32)
    sure[UNKNOWN] = 0
    wide = np.pad(there, SHIFT, mode='edge')
    fit = np.zeros((most, most, n, n), dtype=np.float32)
    for r, c in zip(*np.nonzero(use)):
        top, left = r * SQUARE, c * SQUARE
        mine = sure[share[top:top + SQUARE:2, left:left + SQUARE]]                      # every other row is enough
        beside = wide[top:top + SQUARE + 2 * SHIFT, left:left + SQUARE + 2 * SHIFT].astype(np.float32)
        for down in range(most):
            for across in range(most):
                fit[down, across, r, c] = (mine * beside[down:down + SQUARE:2, across:across + SQUARE]).sum()
    return fit / (SQUARE ** 2 / 2.0), use.astype(np.float32)


def _best(fit, common, cost):
    """The best of the moves of a (moves, moves, ...) array, when it costs something to lie away from the common one."""
    step = np.arange(2 * SHIFT + 1) - SHIFT
    price = cost * ((step[:, None] - common[0]) ** 2 + (step[None] - common[1]) ** 2)
    best = (fit - price.reshape(price.shape + (1,) * (fit.ndim - 2))).reshape((-1,) + fit.shape[2:]).argmax(axis=0)
    return np.array([best // len(step), best % len(step)]) - SHIFT


def _moves(fit, use, common):
    """Rows and columns by which each square of a block has to move: two (n, n) arrays."""
    # A square is judged together with those around it, so that one odd place does not move alone.
    around, many = (9 * ndimage.uniform_filter(v, size, mode='constant') for v, size in ((fit, (0, 0, 3, 3)), (use, 3)))
    move = _best(around / np.maximum(many, 1), common, STAY[1])
    return np.where(many > 0.5, move, np.reshape(common, (2, 1, 1))).astype(float)


def choose(pool, scenes, cores, look_at=6, most=60):
    """The newest images that are clear over the land, and one clear image from each of the three seasons before.

    Heights are read from shadows. The sun stands higher or lower in other seasons, so older images make heights much
    more accurate, while the newest ones decide what stands there now. `scenes` come newest first, and `cores` holds the
    first pixel of every square to look at.
    """
    cores = np.array(cores)
    (r0, c0), (r1, c1) = cores.min(axis=0), cores.max(axis=0) + CORE
    at = np.arange(8, CORE // 2, 16)
    rows, cols = ((cores[:, None, k] - first) // 2 + at for k, first in ((0, r0), (1, c0)))
    seen = {}

    def clear(part):
        new = [s for s in part if s not in seen]
        for s, sky in zip(new, sentinel.skies(pool, new, r0, r1, c0, c1)):
            seen[s] = float(sky[rows[:, :, None], cols[:, None, :]].mean())
        return [s for s in part if seen[s] >= CLEAR]

    now = []
    for i in range(0, min(len(scenes), most), look_at):
        now += clear(scenes[i:i + look_at])
        if len(now) >= NEWEST:
            break
    now = now[:NEWEST]
    if len(now) < NEWEST:                               # a cloudy place: the clearest of the others help
        rest = sorted((s for s in seen if s not in now and seen[s] > 0.2), key=lambda s: -seen[s])
        now = sorted(now + rest[:NEWEST - len(now)], key=lambda s: s.day, reverse=True)
    before = []
    for k in range(1, 4) if now else ():
        far = lambda s: abs(_number(now[0].day) - k * SEASON - _number(s.day))
        near = sorted((s for s in scenes if s not in now + before and far(s) <= SEASON / 2.0), key=far)
        for i in range(0, len(near), look_at):
            good = clear(near[i:i + look_at])
            if good:
                before.append(good[0])
                break
        else:
            best = max(near, key=seen.get) if near else None
            if best and seen[best] > 0.5:
                before.append(best)
    return now, before


def _bright(scenes):
    """The images with the sun high enough. In the winter of the far north and south that means images from autumn."""
    return [s for s in scenes if s.sun_height is None or s.sun_height >= LOW_SUN] or scenes


def _number(day):
    return datetime.datetime.strptime(day, '%Y-%m-%d').toordinal()


def look(land, epsg, progress, also=None, net=None):
    """Read the newest images over the land, given as shapes in the working coordinate system. Returns the survey.

    `also` holds more places to look at, such as buildings beside the land.
    """
    out = Survey(epsg)
    corners = _corners(land)
    if also is not None:
        corners = np.vstack([corners, also[np.isfinite(also).all(axis=1)]])
    lon, lat = geo.utm_to_lonlat(corners[:, 0], corners[:, 1], epsg)
    scenes = _bright(sentinel.search((lon.min(), lat.min(), lon.max(), lat.max()), days=400, cloud=60))
    if not scenes:
        raise SourceUnavailable('no clear satellite image was found')
    tiles, days = {}, set()
    for s in scenes:
        if (s.tile, s.day) not in days:                 # the archive holds some images twice
            days.add((s.tile, s.day))
            tiles.setdefault((s.tile, s.epsg, s.west, s.north), []).append(s)
    plan, left = [], np.ones(len(lon), dtype=bool)
    places = {}
    for key in tiles:
        x, y = geo.lonlat_to_utm(lon, lat, key[1])
        c, r = (x - key[2]) / 10, (key[3] - y) / 10
        places[key] = r, c, (np.minimum(r, c) > EDGE) & (np.maximum(r, c) < sentinel.SIDE - EDGE)
    while left.any():                                   # every piece of land goes to the tile that holds most of the rest
        key = max(places, key=lambda k: (places[k][2] & left).sum())
        r, c, inside = places[key]
        mine = inside & left
        if not mine.any():
            break
        left &= ~mine
        cores = np.unique(np.column_stack([r[mine] // CORE, c[mine] // CORE]).astype(np.int64), axis=0)
        blocks = {}
        for a, b in cores.tolist():
            blocks.setdefault((a * CORE // BLOCK, b * CORE // BLOCK), []).append((a * CORE, b * CORE))
        plan += [(key, block, sorted(cores)) for block, cores in sorted(blocks.items())]
    total, done = float(sum(len(p[2]) for p in plan)), 0
    chosen, lost = {}, None
    with engine.opened(net) as net, vision.one_thread(), ThreadPoolExecutor(12) as pool, closing(
            _ahead(lambda item: _images(pool, tiles, plan, chosen, item), plan)) as blocks:
        out.device = getattr(net, 'device', 'processor')
        for (key, block, cores), images in blocks:
            try:
                now, before, view, corner, old = images.result()
            except SourceUnavailable as e:
                lost = e
                done += len(cores)
                continue
            out.days |= {s.day for s in now}
            out.scenes[key] = now
            share, year, tall, known = _answer(net, view, now + before, len(now), cores, corner, block,
                                               lambda k: progress((done + k) / total))
            out.keep(key, block, share, year, tall, known, _place(bare(view[:len(now)]), corner, block),
                     *(_place(v, corner, block) for v in _ground(view) + _since(view[:len(now)], old)))
            done += len(cores)
            out.places += len(cores)
    if not out.places:
        raise lost or SourceUnavailable('no satellite image covers the area')
    return out


def _corners(land):
    """Points that show which squares of the images hold the land: all corners, and points inside large pieces."""
    boxes = land.boxes()
    size = CORE * 5.0
    wide = np.flatnonzero(np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) > size)
    points = [land.xy]
    if len(wide):
        big = np.zeros(land.n, dtype=bool)
        big[wide] = True
        part = land.select(big)
        x0, y0, x1, y1 = part.boxes()[:, 0].min(), part.boxes()[:, 1].min(), part.boxes()[:, 2].max(), part.boxes()[:, 3].max()
        grid = model.Grid.around(x0, y0, x1, y1, size / 4)
        r, c = np.nonzero(grid.cover(part.xy, part.ring_start, part.owner))
        points.append(np.column_stack([grid.west + (c + 0.5) * grid.cell, grid.north - (r + 0.5) * grid.cell]))
    return np.vstack(points)


def _ahead(work, items):
    """Every item with its work, which is done in the background: the next item is read while the model looks at this one."""
    coming = deque()
    with ThreadPoolExecutor(1) as reader:
        try:
            for item in items:
                coming.append((item, reader.submit(work, item)))
                if len(coming) > 1:
                    yield coming.popleft()
            while coming:
                yield coming.popleft()
        finally:
            for _, waiting in coming:
                waiting.cancel()


def _images(pool, tiles, plan, chosen, item):
    """The images of one block: the newest ones, those of the seasons before, what they show, and what older ones show."""
    key, _, cores = item
    if key not in chosen:
        every = [c for k, _, part in plan if k == key for c in part]
        now, before = choose(pool, tiles[key], every)
        try:
            old = _older(pool, key, now[0].day, every, CORE) if now else []
        except SourceUnavailable:
            old = []
        chosen[key] = now, before, old
    now, before, old = chosen[key]
    return (now, before) + _read(pool, now + before, cores) + (_read(pool, old, cores, some=4)[0] if old else [],)


def _older(pool, key, day, cores, size, many=1):
    """The clearest images of the squares from some years ago. The same season has the same shadows."""
    day, cores = _number(day) - 365 * PAST, np.array(cores)
    west, north = key[2] + cores[:, 1] * 10.0, key[3] - cores[:, 0] * 10.0
    lon, lat = geo.utm_to_lonlat(np.r_[west, west + size * 10], np.r_[north, north - size * 10], key[1])
    scenes = [s for s in _bright(sentinel.search((lon.min(), lat.min(), lon.max(), lat.max()), days=150, cloud=20,
                                                 until=datetime.datetime.fromordinal(day + 75))) if s.tile == key[0]]
    scenes.sort(key=lambda s: abs(_number(s.day) - day))
    (r0, c0), (r1, c1) = cores.min(axis=0), cores.max(axis=0) + size
    good = []
    for i in range(0, min(len(scenes), 18), 6):
        part = scenes[i:i + 6]
        for s, sky in zip(part, sentinel.skies(pool, part, r0, r1, c0, c1)):
            good.append((np.mean([sky[(a - r0) // 2:(a - r0 + size) // 2, (b - c0) // 2:(b - c0 + size) // 2].mean()
                                  for a, b in cores]), s))
        if sum(share > 0.97 for share, _ in good) >= many:
            break
    good.sort(key=lambda g: -g[0])
    # Where the clearest image has clouds, the next one helps.
    return [s for share, s in good[:many if good and good[0][0] > 0.97 else 2] if share > 0.5]


def _read(pool, scenes, cores, size=CORE, some=None):
    """Reflectance bands and the usable pixels around the squares to look at, for every image, and their first pixel."""
    cores = np.array(cores)
    r0, c0 = cores.min(axis=0) - EDGE
    r1, c1 = cores.max(axis=0) + size + EDGE
    wanted = sentinel.BANDS[:some] if some else sentinel.BANDS
    jobs = [(s, name, step) for s in scenes for name, step in wanted + (('scl', 2),)]
    got = list(pool.map(lambda j: sentinel.read_band(j[0], j[1], j[2], r0, r1, c0, c1), jobs))
    k = len(wanted) + 1
    out = []
    for i, s in enumerate(scenes):
        bands, sky = np.stack(got[i * k:i * k + k - 1]), got[i * k + k - 1]
        usable = ~np.isin(sky, sentinel.CLOUDY) & (bands[2] > 0)
        out.append((sentinel.without_offset(s, bands, usable), usable))
    return out, (r0, c0)


def _answer(net, view, scenes, newest, cores, corner, block, progress, size=CORE):
    """What the model sees on the fine grid of the block: building share now, share over the year, height, and a mask of
    the cells it has answered for. The first `newest` images tell what stands there now."""
    n = BLOCK * vision.FINE
    share, year, tall = (np.zeros((n, n), np.float32) for _ in range(3))
    known = np.zeros((n, n), dtype=bool)
    sun = [vision.shadow(s) for s in scenes]
    groups = [range(newest)] + ([range(len(scenes))] if len(scenes) > newest else [])
    f, e, m = vision.FINE, EDGE * vision.FINE, size * vision.FINE
    inner = slice(e, e + m), slice(e, e + m)
    for k, (r, c) in enumerate(cores):
        progress(k)
        a, b = r - EDGE - corner[0], c - EDGE - corner[1]
        part = slice(a, a + size + 2 * EDGE), slice(b, b + size + 2 * EDGE)
        usable = np.stack([u[part] for _, u in view])
        images = np.stack([vision.prepare(x[(slice(None),) + part], u[part], h) for (x, u), h in zip(view, sun)])
        got = net.run(images, usable, groups)
        (p, h), (q, g) = got[0], got[-1]
        a, b = (r - block[0] * BLOCK) * f, (c - block[1] * BLOCK) * f
        to = slice(a, a + m), slice(b, b + m)
        share[to], year[to] = p[inner], q[inner]
        tall[to] = np.where(q < 0.5 * p, h, g)[inner]          # a new building is not in the older images yet
        known[to] = usable[:newest].any(axis=0)[EDGE:EDGE + size, EDGE:EDGE + size].repeat(f, axis=0).repeat(f, axis=1)
    return share, year, tall, known


def contrast(bands):
    """How much the brightness of the ground changes within 50 m. Built land has edges and shadows, bare land has none."""
    light = bands[1:4].astype(np.float32).mean(axis=0)
    middle = ndimage.uniform_filter(light, 5)
    spread = np.sqrt(np.maximum(ndimage.uniform_filter(light * light, 5) - middle * middle, 0))
    return spread / np.maximum(middle, 1)


def bare(view):
    """Flat bare ground: no contrast in any of the newest images, and the ground of the same colours around it."""
    most, seen = 0, np.zeros(view[0][1].shape, dtype=bool)
    for bands, usable in view:
        most = np.maximum(most, np.where(usable, contrast(bands), 0))
        seen |= usable
    flat = (ndimage.maximum_filter(most, 9) < FLAT) & seen
    if not flat.any():
        return flat
    near = ndimage.uniform_filter(flat.astype(np.float32), 25)
    same = (near > 0.02) & seen
    for bands, usable in view:
        for v in bands[:4]:
            tone = ndimage.uniform_filter(np.where(flat, v, 0).astype(np.float32), 25) / np.maximum(near, 0.001)
            same &= (np.abs(v - tone) < TONE * tone) | ~usable
    return ndimage.binary_propagation(flat, mask=flat | same)


def _since(view, old):
    """What was razed since the older images, one byte per pixel of 10 m: how sure that is, and the contrast that is left.

    All of the newest images must show it, because haze or snow on one day takes the contrast away too.
    """
    shape = view[0][1].shape
    razed, kept, open_yet = np.zeros(shape, np.uint8), np.full(shape, 100, np.uint8), np.ones(shape, dtype=bool)
    for then, clear in old:
        least = np.full(shape, np.inf, np.float32)
        for now, usable in view:
            both = open_yet & usable & clear
            if both.any():
                like, left = change(now, then)
                sure = np.where(both, lost(like, left), np.inf)
                less = sure < least
                least[less] = sure[less]
                kept[less] = np.clip(np.round(left[less] * 100), 0, 250)
        seen = np.isfinite(least)
        razed[seen] = np.clip(np.round((least[seen] + 5) * 20), 0, 250)
        open_yet &= ~seen
    return razed, kept


def _ground(view):
    """Vegetation and light of the year, one byte per pixel of 10 m. Lawns are green in one season at least."""
    green, light = np.zeros(view[0][1].shape, np.float32), []
    for bands, usable in view:
        blue, leaf, red, near = (b.astype(np.float32) for b in bands[:4])
        np.maximum(green, np.where(usable, (near - red) / (near + red + 1), 0), out=green)
        light.append(np.where(usable, (blue + leaf + red) / 3, np.nan))
    with np.errstate(all='ignore'):
        light = np.nan_to_num(np.nanmedian(np.stack(light), axis=0)) if len(light) > 1 else np.nan_to_num(light[0])
    return np.round(np.clip(green, 0, 1) * 250).astype(np.uint8), np.clip(np.round(light / 16), 0, 255).astype(np.uint8)


def _place(values, corner, block):
    """What was found around some squares, put in its place in the block (one value per 10 m)."""
    out = np.zeros((BLOCK, BLOCK), dtype=values.dtype)
    r, c = corner[0] - block[0] * BLOCK, corner[1] - block[1] * BLOCK
    a, b = max(r, 0), max(c, 0)
    part = values[a - r:BLOCK - r, b - c:BLOCK - c]
    out[a:a + part.shape[0], b:b + part.shape[1]] = part
    return out


def _moved(points, epsg, other):
    """Points in another UTM zone."""
    if other == epsg or not len(points):
        return points
    return np.column_stack(geo.lonlat_to_utm(*geo.utm_to_lonlat(points[:, 0], points[:, 1], epsg), other))


def _grid(key, block, shape):
    return model.Grid(key[2] + block[1] * BLOCK * 10, key[3] - block[0] * BLOCK * 10, CELL, *shape)


def razed(seen, little, most, least):
    """Which places were razed in the last years: they lost their edges and shadows, and the newest images show hardly a building."""
    return (seen.lost > 0) & (seen.kept < LEFT) & (np.nan_to_num(seen.now) < np.where(seen.kept < little, most, least))


def gone(survey, shapes, seen, machine=False, net=None, progress=lambda share: None):
    """Which mapped buildings are not there any more. `seen`: what the survey shows of them, `machine`: drawn by a computer.

    Nothing stands on flat bare ground, nor on land that lost its edges and shadows in the last years, as whole districts of
    some cities did. Elsewhere a building that the newest images hardly show is not always gone, since the model never
    recognises some, such as a shed on a pier. It is gone when the model does see it in older images, and the place has changed
    or no image of the whole year shows anything. A place in the deep shadow of a tower tells nothing, so a building there
    stays. So does one that is only missing in the long shadows of winter.
    """
    out = (seen.flat > 0.8) & ~(seen.now > SEEN)
    out |= np.where(machine, razed(seen, *RAZED[0]), razed(seen, *RAZED[1]))
    left = ~out & (seen.now < HARDLY) & (seen.cells * CELL ** 2 > BIG)
    if not left.any():
        return out
    empty = seen.weight < NOTHING * seen.cells
    middle = np.column_stack([shapes.x, shapes.y])
    with engine.opened(net) as net, vision.one_thread(), ThreadPoolExecutor(12) as pool:
        for k, (key, newest) in enumerate(survey.scenes.items()):
            place = _moved(middle, survey.epsg, key[1])
            r, c = ((key[3] - place[:, 1]) / 10).astype(np.int64), ((place[:, 0] - key[2]) / 10).astype(np.int64)
            mine = left & (np.minimum(r, c) > EDGE) & (np.maximum(r, c) < sentinel.SIDE - EDGE - WINDOW)
            if not mine.any():
                continue
            left &= ~mine
            cores, which = np.unique(np.column_stack([r, c])[mine] // WINDOW, axis=0, return_inverse=True)
            built = np.bincount(np.ravel(which), weights=seen.cells[mine])
            cores = cores[np.argsort(-built)[:WINDOWS]] * WINDOW
            try:
                was, cells, same = _then(net, pool, key, cores, newest[0], shapes, np.flatnonzero(mine), empty, r, c,
                                         survey.epsg, lambda v: progress((k + v) / len(survey.scenes)))
            except SourceUnavailable:
                continue
            changed = same < ALIKE
            if min(90 if s.sun_height is None else s.sun_height for s in newest) < DIM:
                changed &= seen.weight < BEFORE * seen.cells
            out |= mine & (cells > 0.5 * seen.cells) & (
                changed & (was >= BEFORE * cells) | empty & (was >= SEEN * cells))
    return out


def _then(net, pool, key, cores, now, shapes, mine, empty, r, c, epsg, progress):
    """What clear images of some years ago show of the buildings `mine` in the squares `cores`.

    Returns the seen cells and all cells of every building, and how alike its place was in the old and the newest image.
    A building in deep shadow gets no cells.
    """
    old = _older(pool, key, now.day, cores, WINDOW, 2)
    if not old:
        raise SourceUnavailable('no older image')
    was, cells, same, dark = np.zeros(len(r)), np.zeros(len(r)), np.ones(len(r)), np.zeros(len(r), dtype=bool)
    blocks = {}
    for a, b in cores.tolist():
        blocks.setdefault((a // BLOCK, b // BLOCK), []).append((a, b))
    points = _moved(shapes.xy, epsg, key[1])
    for k, (block, part) in enumerate(sorted(blocks.items())):
        progress(k / len(blocks))
        inside = mine[(r[mine] // BLOCK == block[0]) & (c[mine] // BLOCK == block[1])]
        two, corner = _read(pool, [now, old[0]], part, WINDOW, 4)
        a, b = r[inside] - corner[0], c[inside] - corner[1]
        ok = (a >= 0) & (b >= 0) & (a < two[0][1].shape[0]) & (b < two[0][1].shape[1])
        same[inside[ok]] = alike(two[0][0][:3], two[1][0][:3])[a[ok], b[ok]]
        dark[inside[ok]] = ndimage.uniform_filter(two[0][0][3].astype(np.float32), 3)[a[ok], b[ok]] < SHADE
        for i, u, v in zip(inside[ok], a[ok], b[ok]):               # a new roof next door is no change of the place itself
            if same[i] < ALIKE and _own_change(two[0][0], two[1][0], u, v) < CHANGED:
                same[i] = 1
        doubt = inside[((same[inside] < ALIKE) | empty[inside]) & ~dark[inside]]
        doubt = set(map(tuple, (np.column_stack([r, c])[doubt] // WINDOW * WINDOW).tolist()))
        part = [p for p in part if p in doubt]
        if not part:
            continue
        view, corner = _read(pool, old, part, WINDOW)
        share, _, _, known = _answer(net, view, old, len(old), part, corner, block, lambda _: None, WINDOW)
        o, at = _grid(key, block, share.shape).cells(points, shapes.ring_start, shapes.owner)
        ok = known.ravel()[at]
        was += np.bincount(o[ok], weights=ndimage.uniform_filter(share, 3).ravel()[at[ok]], minlength=len(was))
        cells += np.bincount(o[ok], minlength=len(cells))
    cells[dark] = 0
    return was, cells, same


def alike(one, two, size=11):
    """Correlation of two images around every pixel."""
    mean = lambda v: ndimage.uniform_filter(v, size)
    both = first = second = 0
    for p, q in zip(one.astype(np.float64), two.astype(np.float64)):
        a, b = mean(p), mean(q)
        both, first, second = both + mean(p * q) - a * b, first + mean(p * p) - a * a, second + mean(q * q) - b * b
    return both / np.sqrt(np.maximum(first * second, 1))


def change(new, old):
    """What a place still has in common with an older image: how alike both are (-1 to 1), and the part of its contrast that is
    left. Demolished land loses its edges and shadows."""
    return alike(new[:3], old[:3]), np.maximum(contrast(new), 0.004) / np.maximum(contrast(old), 0.004)


def lost(likeness, kept):
    """How sure it is that the buildings of a place were taken down since the older image. Above 0 it is more likely than not.

    The line was fitted on 16,000 mapped buildings on razed land in Jeddah and Mecca and on 140,000 that stand in eight cities.
    """
    return LOST[0] - LOST[1] * likeness - np.log2(np.maximum(kept, 0.03))


def _own_change(new, old, r, c, half=30):
    """How much the 3 x 3 pixels at `r`, `c` changed between two images, as a part of the brightness within 300 m."""
    rows, cols = slice(max(r - half, 0), r + half + 1), slice(max(c - half, 0), c + half + 1)
    r, c, most = r - rows.start, c - cols.start, 0.0
    for p, q in zip(new, old):
        p, q = (ndimage.uniform_filter(v[rows, cols].astype(np.float64), 3) for v in (p, q))
        around = np.ones(p.shape, dtype=bool)
        around[max(r - 3, 0):r + 4, max(c - 3, 0):c + 4] = False
        use = around
        for _ in range(4):                              # fit a line between old and new values, without what changed
            x, y = q[use], p[use]
            slope = ((x - x.mean()) * (y - y.mean())).mean() / (x.var() + 1)
            off = p - y.mean() - slope * (q - x.mean())
            use = around & (np.abs(off) < 3.7 * np.median(np.abs(off[around])) + 1)
        most = max(most, np.abs(off[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]).mean() / (y.mean() + 1))
    return most


def grown(shapes, record, seen):
    """Buildings that stand much taller in the newest images than on the map: they grew or were replaced.

    A pixel of 10 m mixes a building with its neighbours, so only the tallest building of a place counts. Tested with the
    laser survey of San Francisco of 2023 (docs/VALIDATION.md). `record`: heights on the map, NaN where none is known.
    """
    out = np.zeros(shapes.n, dtype=bool)
    with np.errstate(invalid='ignore'):
        maybe = np.flatnonzero((shapes.area >= TALL) & (seen.now >= SEEN) & (seen.height > GREW[0] * record + GREW[1]))
    if not len(maybe):
        return out
    height = np.nan_to_num(np.where(np.isfinite(record), record, seen.height))      # what stands around, by map or by image
    at = np.column_stack([shapes.x, shapes.y])
    ok = np.flatnonzero(np.isfinite(at).all(axis=1))
    near = cKDTree(at[ok]).query_ball_point(at[maybe], AROUND)
    for k, others in zip(maybe.tolist(), near):
        around = ok[others]
        out[k] = seen.height[k] > height[around[around != k]].max(initial=0)
    return out


def unbuilt(survey, shapes, record, seen):
    """Buildings with a recorded height that they do not have, or not yet: the newest images show no shadow of such a tower.

    Maps hold the planned heights of towers that are still low, or were never built. The model sees very tall buildings too low,
    so its height alone tells little. But the sun throws a long shadow behind every tower. Of 500 towers from 150 m on in 20
    cities one failed this test, a building site. In images from all seasons of nine cities none of 406 real towers failed it.
    """
    out = np.zeros(shapes.n, dtype=bool)
    maybe = (record >= PLANNED[0]) & (shapes.area >= PLANNED[2]) & ~(seen.height >= PLANNED[1] * record)
    if not maybe.any():
        return out
    middle, ring = np.column_stack([shapes.x, shapes.y]), np.repeat(shapes.owner, np.diff(shapes.ring_start))
    left = maybe.copy()
    with ThreadPoolExecutor(8) as pool:
        for key, scenes in survey.scenes.items():
            place = _moved(middle, survey.epsg, key[1])
            r, c = (key[3] - place[:, 1]) / 10, (place[:, 0] - key[2]) / 10
            mine = np.flatnonzero(left & (np.minimum(r, c) > EDGE) & (np.maximum(r, c) < sentinel.SIDE - EDGE))
            left[mine] = False
            jobs = [(i, s) for i in mine.tolist() for s in scenes if s.sun_height is not None and s.sun_direction is not None]
            got = list(pool.map(lambda j: _shade(j[1], r[j[0]], c[j[0]], record[j[0]], shapes.xy[ring == j[0]] - middle[j[0]]), jobs))
            for i in mine.tolist():
                dark = [v for (k, _), v in zip(jobs, got) if k == i and v is not None]
                out[i] = len(dark) > 1 and max(dark) <= DARK[1]
    return out


def _shade(scene, r, c, height, corners):
    """How much of the outer shadow of a tower is dark, along the darkest line. None where the image cannot tell."""
    sun, up = np.radians(scene.sun_direction), np.radians(scene.sun_height)
    long = height / np.tan(up)
    if long < SHADOW[2]:
        return None
    reach = int(long / 10) // 2 * 2 + 20
    r0, c0 = (int(v) // 2 * 2 - reach for v in (r, c))
    window = r0, r0 + 2 * reach, c0, c0 + 2 * reach
    try:
        light = sentinel.read_band(scene, 'nir', 1, *window)
        kind = sentinel.read_band(scene, 'scl', 2, *window)
    except SourceUnavailable:
        return None
    clear = (light > 0) & ~np.isin(kind, HIDDEN)
    light = sentinel.without_offset(scene, light[None], clear)[0].astype(np.float32)
    land = clear & np.isin(kind, LAND)
    if land.mean() < 0.2:
        return None
    away, side = np.array([-np.sin(sun), -np.cos(sun)]), np.array([-np.cos(sun), np.sin(sun)])
    along, across = corners @ away, corners @ side
    t = along.max() + np.arange(SHADOW[0] * long, SHADOW[1] * long, 5.0)
    u = np.arange(across.min() + 5, across.max(), 10.0) if np.ptp(across) > 15 else np.array([across.max() + across.min()]) / 2
    p = t[:, None, None] * away + u[None, :, None] * side
    y, x = (np.floor(v).astype(np.int64) for v in (r - r0 - p[:, :, 1] / 10, c - c0 + p[:, :, 0] / 10))
    ok = (np.minimum(y, x) >= 0) & (np.maximum(y, x) < 2 * reach)
    y, x = np.clip(y, 0, 2 * reach - 1), np.clip(x, 0, 2 * reach - 1)
    ok &= clear[y, x]
    if ok.mean() < 0.8:
        return None
    dark = light[y, x] < DARK[0] * np.percentile(light[land], 60)
    return float((np.where(ok, dark, True)).mean(axis=0).max())


def date_text(day):
    """2026-12-23 as 23 December 2026."""
    d = datetime.datetime.strptime(day, '%Y-%m-%d')
    return '%d %s' % (d.day, d.strftime('%B %Y'))
