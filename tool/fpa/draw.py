"""Draws every building of the study area as exactly as its sources allow (numpy and scipy only).

Four things tell about a building: a map that people drew, a map that a computer drew from pictures, the satellite survey of
this run, and the lines of the land it stands on. Each has its own faults, so they are used together:

* An outline that a person drew keeps its form. A map is often drawn over a picture that was not quite in place, so all
  outlines of a neighbourhood stand a few metres beside their land. They are moved back together, by one common way. Only
  where many are still beside their land after that, each is moved into its own lot by the shortest way.
* An outline that a computer drew is only a hint: it misses corners, joins neighbours and stands a few metres off. On a small
  lot the building gets the sides of its lot, as far from the edge as the outline and the neighbourhood say.
* Where no map has a building but the satellite sees one, the distances come from the satellite survey.
* On large sites the outlines of the map stay, and missing buildings are traced from the survey with right angles.
* Some people drew the wall of a site as one building. Where the second map and the images show separate buildings inside it,
  those are used instead.
* What the map shows but the newest images do not is left out.
"""
import numpy as np
from scipy import ndimage, special
from scipy.spatial import cKDTree

from . import lots, model, scan, trace
from .shapes import Polygons, from_lists

# Where an outline comes from
PEOPLE, MACHINE, LOT, IMAGE, TRACED, OWN = range(1, 7)
NAMES = {PEOPLE: 'Building map', MACHINE: 'Building map (drawn by AI)', LOT: 'Building map and lot lines',
         IMAGE: 'Satellite image and lot lines', TRACED: 'Satellite image', OWN: 'Your building layer'}

TINY = 8.0, 20.0            # m2: a smaller outline is no building (drawn by people, by a computer)
FAINT = 0.45, 0.15, 0.40    # a computer's outline shows nothing real where the survey nowhere reaches this part of its usual
                            # highest share; least and highest value of that limit
EMPTY = 300.0, 0.10         # m2 and mean share: a larger outline by a computer in which the survey sees less roof, now or over the year,
                            # is no building
NEVER = 0.05                # the same for outlines of any size, over the year: the place was cleared, and something else is there now
SPARE = 60.0, 0.90          # m2: a smaller one adds nothing real where people drew this part of the buildings around
ROOF = 0.50                 # mean share from which an outline counts that the computer was not sure of
ONE = 1500.0, 3000.0        # m2: a lot up to the first size holds one building, up to the second when the map has only one there
NARROW = 3.5, 14.0          # metres and shape: thinner or longer pieces of land are no lots, but houses in a row can be this narrow
STRIP = 6.0, 6.0            # metres and shape: on thinner or longer lots the images alone must show a building clearly
SETTLED = 0.20              # part of a small lot under outlines by people from which nothing else is drawn on it
OWNED = 0.05, 40.0, 0.5     # from this part, or these m2, the images alone draw nothing more there: people saw what stands on it.
                            # A building counts on the lots that hold at least the last part of an equal share of it, so a row of
                            # houses drawn as one counts on all its lots, and the edge of the next house does not
LOOSE = 1.5, 2.0            # metres: the map is out of place where a quarter of its outlines must move more than this into their
                            # lots; the same after each neighbourhood was moved as one
MOVED = 0.5                 # part of a building inside its lot from which it can be moved
CUT = 0.8                   # a moved building with at least this part inside its lot ends at the lines of the lot
SHARP = 1.15                # a shape larger than this many times its lot comes from a corner that is too sharp
FAR = 8.0                   # metres, longest way a building is moved
ROOMY = 4.0                 # metres: buildings that have more room than this on both sides keep no usual distance from the lines
FULL = 0.50, 0.35           # part of the lot that a computer's outline covers: trusted, half trusted
TRUST = 0.7, 0.4            # weight of its distances from the edge, against those of the neighbourhood
PULLED = 1.0, 3.0           # metres by which the neighbourhood can move such a wall: least, and most where the map is far off
USUAL = 2.0                 # metres between a building and the edge of its lot where nothing else is known
LONG = 1.3                  # a lot this many times deeper than wide has ends, towards the street and the yard, with their own usual
                            # distance
THIN = 0.1, 0.35            # but not more than this part of the lot, at its sides and its ends: narrow houses stand wall to wall
VARY = 1.0, 6.0             # metres by which these distances vary around: least and most
UNSURE = 1.5, 4.0           # the same where nothing is known, at the sides and the ends
BUILT = 0.62, 0.47          # a lot is built up from this part of the usual share of built lots; share where none are known
WHOLE = 0.90, 0.97          # part of the lots that look built and have a building on the map: from the second value on the map
                            # is complete, and a new building must be seen clearly:
CLEARLY = 0.80, 0.70, 12.0  # share on its lot, the same without what comes from the buildings next door, width in metres
ROOFS = 0.78, 0.90          # the same where the lots cannot tell: part of the sure roofs in the survey that the map covers
PLAIN = 0.75, 0.55          # a lot that looks built without doubt, by both measures, when that part is counted
KEPT = 60.0, 0.15           # m2 and share from which a small outline on an empty looking lot stays
LONE = 40.0, 0.30           # the same for a computer's outline that stands on no lot
SIGMA = 4.0                 # metres, blur of the survey
PULL = 7.0                  # weight of a cell of 5 m in the survey, against the usual distances and how much they vary
HOLD = 2.0                  # a wall that the images show this many times farther off than usual is hardly held back
ROUNDS = 2                  # the buildings next door are part of what the images show, so they are fitted more than once
SLIM = 0.70, 0.60           # the same two shares for the better half of a narrow lot, with any map
SEVERAL = 0.15, 0.38, 50.0  # parts of several buildings on one lot: of the inner part of the building that it would get, the images show
                            # this part as open ground (a share below the second value), and two roofs of at least this size (m2)
NEW = 0.68, 0.62            # mean share now and over the year of a building that only the survey shows on a large site
NEWER = 0.80, 0.70          # the same where the map is complete
ALONE = 0.50, 0.50          # the same where there is no building map
LEAST = 200.0               # m2, smallest building traced from the survey
HOLE = 0.70, 0.50           # share seen, and most that the map explains, where a building is missing on the map
BROKEN = 0.15, 1000.0, 6e4  # a computer's outlines and the hole between them are one building when the hole is this part of it,
                            # the whole has this size (m2),
SOLID = 0.90, 0.15          # and it looks solid while the outlines are only small pieces of it,
HUGE = 0.85, 4000.0         # or it is as large as a mall (m2).
OLDER = 0.15                # The map is older than the images of the year, so they must show such a building at least this much
FALSE = 0.50, 0.50, 0.80    # A place that they show less than this, that is mostly (this part of it) not on the map, and that still
                            # looks as it did years ago (likeness), is a car park or a cemetery in the low sun of winter.
STILL = 0.40, 0.20, 0.70, 0.20  # The same for a lot without a building on the map: share over the year, how much more the newest images
                            # show, likeness, and highest vegetation index, because trees hide a roof for a part of the year.
LUSH = 0.25, 0.05           # vegetation index of a lot without a building; above that of nearly all built lots around by this
SAME = 0.5, 0.3, 0.1        # of two buildings that share more than this part, one stays: usually, for an outline by a computer
                            # beside another one, and beside one by people (tested: what is left over is hardly ever a building)
TOUCH = 2.0                 # m2: smaller overlaps are cut off
LEAN = 0.19, 26.0           # metres that the image of a building leans to the side for each metre of height, where the satellite looks
                            # from the side as far as it does, and the height (m) from which that can look like another building
ASIDE = 0.6                 # part of a new building that lies there from which it is only the tower next to it
SITE = 0.10, 0.60, 0.30     # an outline by people is the wall of a site when the outlines inside it cover at least the first and less
                            # than the second part of it, and the images show less than that, and not much more than those outlines
YARD = 8000.0, 0.30, 30.0   # An outline by people from this size (m2) is only a yard when the images show less than this part of it
                            # as built. From this height (m) it is a dark tower or one that is being built, and stays.
LAWN = 0.35                 # and so does a car park as green as this (vegetation index): a building with a lawn on its roof
TOWER = 0.8, 3.0            # a building inside another one is a tower when it is smaller than this part of it and this much higher (m)


class Drawn(object):
    """All buildings: `shapes`, `source` of the outline, `origin` (number on the map or -1), `lot` (or -1 when not from a lot)."""

    def __init__(self, shapes, source, origin, lot):
        self.shapes, self.source, self.origin, self.lot = shapes, source, origin, lot

    def select(self, keep):
        return Drawn(self.shapes.select(keep), self.source[keep], self.origin[keep], self.lot[keep])


def local(points, values, at, percent, many=150, least=25, reach=2500.0, step=400.0):
    """A percentile (or the mean, without one) of the values near each place, NaN where fewer than `least` are near."""
    out = np.full(len(at), np.nan)
    ok = np.isfinite(values) & np.isfinite(points).all(axis=1)
    points, values = points[ok], values[ok]
    if len(points) < least or not len(at):
        return out
    node, home = np.unique(np.floor(np.nan_to_num(at) / step).astype(np.int64), axis=0, return_inverse=True)
    many = min(many, len(points))
    far, which = cKDTree(points).query((node + 0.5) * step, k=many, distance_upper_bound=reach)
    far, which = far.reshape(len(node), many), which.reshape(len(node), many)
    found = np.isfinite(far)
    near = np.where(found, np.r_[values, np.nan][np.where(found, which, len(values))], np.nan)
    enough = found.sum(axis=1) >= least
    best = np.full(len(node), np.nan)
    if enough.any():
        best[enough] = np.nanmean(near[enough], axis=1) if percent is None else np.nanpercentile(near[enough], percent, axis=1)
    return best[np.ravel(home)]


def _fallback(values, default):
    """Unknown places take the usual value of the city, or the default."""
    known = np.isfinite(values)
    return np.where(known, values, np.median(values[known]) if known.any() else default)


def _corners(shapes, which):
    """Outer corners of some polygons, first corner of each, and those of `which` that have any."""
    pick = np.zeros(shapes.n, dtype=bool)
    pick[which] = True
    part = shapes.select(pick)
    xy, start, there = part.outer()
    return xy, start, np.flatnonzero(pick)[there]


def draw(land, maps, survey, overlay, minus, open_land=None, gone=None, progress=lambda share: None):
    """Every building of the area.

    land       lots in the working coordinate system, each place only once
    maps       overture.Buildings with shapes in the same system, or None
    survey     scan.Survey, or None when no image can be read
    overlay    function(a, b): the common parts of two sets of polygons as (number in a, number in b, Polygons)
    minus      function(shapes, which, others): the shapes `which` without the parts under their others, as (kept, Polygons)
    open_land  lots that hold no buildings by their use, such as parks and streets
    gone       function(shapes, seen, machine): outlines of the map that are not there any more
    """
    sides = lots.read(land.xy, land.ring_start, land.owner, land.n)
    centre = np.column_stack([land.x, land.y])
    open_land = np.zeros(land.n, dtype=bool) if open_land is None else open_land
    lot_seen = survey.measure(land) if survey else scan.Seen(land.n).finish()
    progress(0.15)
    done, taken = [], np.zeros(land.n, dtype=bool)                  # taken: nothing more is drawn on these lots
    depth = lots.width(sides, np.arange(land.n))                    # of the lot behind each of its sides
    depth = np.where(np.isfinite(depth), depth, 1e9)
    wide = depth.min(axis=1)
    single = (sides.count >= 3) & (land.area <= ONE[1]) & (wide >= NARROW[0]) & (land.area <= NARROW[1] * wide ** 2)
    cover, by_people = np.zeros((2, land.n))
    owned = np.zeros(land.n, dtype=bool)                            # people drew a building of this lot
    back = np.full((land.n, lots.MOST), np.nan)
    first = np.full(land.n, -1)                                     # outline of the map that a lot shape goes back to
    parts = np.zeros(land.n, dtype=np.int64)
    shared = np.zeros(land.n, dtype=bool)                           # an outline over several lots stands on the lot
    void = np.zeros(land.n, dtype=bool)                             # it does, but the images show nothing on this lot
    blobs = None
    amiss = np.zeros(land.n)                                        # metres that the map is out of place around the lot
    learn = np.full((land.n, lots.MOST), np.nan)                    # distances of the buildings that people drew
    mapped = high = np.full(1, np.nan)                              # heights on the map, and those of the images where it has none;
                                                                    # the last one is for buildings that no map has
    inside = np.zeros(1, dtype=bool)                                # buildings inside the wall of a site
    ground = Polygons.empty()                                       # yards that the map shows as buildings

    # ---- the map
    if maps is not None and maps.shapes.n:
        shapes, machine = maps.shapes, maps.machine
        seen = survey.measure(shapes) if survey else scan.Seen(shapes.n).finish()
        progress(0.3)
        mapped = np.r_[np.where(maps.height > 0, maps.height, maps.floors * model.USUAL_FLOOR), np.nan]
        high = np.where(np.isfinite(mapped), mapped, np.r_[seen.height, np.nan])
        ok = clean(shapes, machine, seen, maps.doubt)
        if gone is not None and survey:
            ok &= ~gone(shapes, seen, machine)
        plain = ~machine & ~(maps.height > 0) & ~(maps.floors > 0)          # drawn by people, who did not know a height
        yard = ok & plain & yards(shapes, maps.kind, seen)
        wall = yard | sites(shapes, np.where(ok, maps.within, -1), seen)
        ok &= ~wall & ((maps.within < 0) | wall[maps.within])       # the site or the buildings inside it, never both
        inside = np.r_[maps.within >= 0, False]
        ground = shapes.select(yard)
        progress(0.4)
        p, b, piece, home, most = _homes(land, shapes, ok, overlay)
        progress(0.55)
        place = np.column_stack([shapes.x, shapes.y])
        _, need = _ways(shapes, sides, home, most, ok, single, machine, False)
        amiss = _amiss(place, need, machine & (shapes.area > 60), centre)
        lot_loose = amiss > LOOSE[0]
        # The outlines of a neighbourhood move together, those by people and those by a computer each for themselves ...
        way = _common(shapes, sides, home, most, ok, single, machine)
        far = np.hypot(way[:, 0], way[:, 1]) > 3
        if survey and far.any():                                    # a long way must also fit what the satellite sees
            there = survey.measure(shapes.only(far).moved(np.where(far[:, None], way, 0)))
            worse = local(place[far], (there.now - seen.now)[far], place, None, 40, 6)
            way[far & (worse < -0.05)] = 0
        if way.any():
            shapes = shapes.moved(way)
            p, b, piece, home, most = _homes(land, shapes, ok, overlay)
            place = np.column_stack([shapes.x, shapes.y])
        progress(0.65)
        # ... and one by one only where many are still beside their land.
        move, need = _ways(shapes, sides, home, most, ok, single, machine, True)
        loose = np.zeros(shapes.n, dtype=bool)
        for kind in (False, True):
            loose |= (machine == kind) & (_amiss(place, need, (machine == kind) & (shapes.area > 60), place) > LOOSE[1])
        shift = loose & (np.nan_to_num(need) > 0.3)
        if shift.any():
            # Where a moved building still crosses the line of its lot, it was drawn too large: it ends at the line.
            shapes = shapes.moved(np.where(shift[:, None], move, 0))
            p, b, piece = overlay(land, shapes.only(ok))
            size = piece.area / np.maximum(shapes.area[b], 1e-6)
            cut = shift[b] & (p == home[b]) & (size >= CUT) & (size < 0.999)
            shapes = shapes.replaced(b[cut], piece.select(cut))
        progress(0.7)

        # 1. Outlines by people stay
        own = piece.area                                                            # part on each lot after the move
        drawn_by = lambda kind: np.bincount(p, weights=own * (machine[b] == kind), minlength=land.n) / land.area
        by_people = drawn_by(False)
        size = own / np.maximum(shapes.area[b], 1e-6)
        shared_by = np.bincount(b, weights=size >= 0.05, minlength=shapes.n)
        its_own = ~machine[b] & (size * np.maximum(shared_by[b], 1) >= OWNED[2])
        owned = np.bincount(p, weights=own * its_own, minlength=land.n) >= np.minimum(OWNED[0] * land.area, OWNED[1])
        keep = ok & ~machine
        done.append(Drawn(shapes.select(keep), np.full(keep.sum(), PEOPLE, np.int8), np.flatnonzero(keep),
                          np.full(keep.sum(), -1)))
        taken |= (by_people >= SETTLED) & (land.area <= ONE[1])
        main = np.flatnonzero(keep & (most >= 0.8) & (home >= 0) & (shapes.area >= 40))
        main = main[np.argsort(shapes.area[main], kind='stable')]
        largest = np.full(land.n, -1)
        largest[home[main]] = main
        with_one = np.flatnonzero((largest >= 0) & single)
        order = np.argsort(largest[with_one])
        _nearest(learn, sides, shapes, largest[with_one[order]], with_one[order])

        # 2. Outlines by a computer on small lots: only their distances from the edge of the lot are used
        cover = drawn_by(True)
        redraw = single & ~taken & lot_loose
        whole = machine & ok & (most >= 0.6) & (home >= 0)
        use = redraw[p] & machine[b] & (own >= np.minimum(40, 0.12 * land.area[p]))
        entire = use & whole[b] & (p == home[b])                    # the whole outline counts, moved into its lot
        cut = use & ~whole[b]                                       # of an outline over several lots, the part on this lot
        _nearest(back, sides, shapes, b[entire], p[entire])
        _nearest(back, sides, piece, np.flatnonzero(cut), p[cut])
        shared[p[cut & ~(np.nan_to_num(seen.now[b]) < KEPT[1])]] = True
        void = (land.area >= EMPTY[0]) & (np.fmax(lot_seen.now, lot_seen.year) < EMPTY[1])
        void &= np.bincount(p[entire], minlength=land.n) == 0
        used = entire | cut
        parts += np.bincount(p[used], minlength=land.n)
        order = np.argsort(own * used, kind='stable')
        order = order[used[order]]
        first[p[order]] = b[order]
        # Two or more large outlines far apart on a lot of more than the usual size are several buildings.
        several = redraw & (land.area > ONE[0]) & (parts > 1)
        redraw &= ~several
        blobs = shapes, machine & ok, home, most, redraw, shift, loose
        use = b[redraw[p] & machine[b]]
        gone_into = np.bincount(use, weights=(own / np.maximum(shapes.area[b], 1e-6))[redraw[p] & machine[b]], minlength=shapes.n)
    else:
        redraw = single.copy()
    progress(0.75)

    # 3. How far buildings usually stand from the edge of their lot, and how built lots look in the survey
    box = _area(sides, np.arange(land.n), np.nan_to_num(back)) / np.maximum(land.area, 1e-6)
    have = redraw & (parts > 0) & np.isfinite(box) & ~void
    sure = have & (box >= FULL[0])
    typical, vary = _habits(np.where(sure[:, None], back, learn), depth, wide, centre)
    built_before = (np.maximum(cover, 0) >= FULL[1]) | taken
    limit = _fallback(BUILT[0] * local(centre[built_before], lot_seen.now[built_before], centre, 50), BUILT[1])
    limit = np.clip(limit, 0.25, 0.60)
    built = np.nan_to_num(lot_seen.now) >= np.where(open_land, NEW[0], limit)
    lush = _fallback(local(centre[built_before], lot_seen.green[built_before], centre, 97, 400), LUSH[0] - LUSH[1]) + LUSH[1]
    built &= lot_seen.green <= np.maximum(lush, LUSH[0])                        # a lawn can look like a roof
    built &= ~scan.razed(lot_seen, *scan.RAZED[0])
    built &= ~((lot_seen.year < np.minimum(STILL[0], lot_seen.now - STILL[1])) & (lot_seen.alike >= STILL[2])
               & (lot_seen.green < STILL[3]))
    slim = (wide < STRIP[0]) | (land.area > STRIP[1] * wide ** 2)
    full = np.zeros(land.n)                                         # 1 where the map has all buildings, 0 where many are missing
    clearly = ~slim
    if maps is not None and survey and maps.shapes.n:
        known = [d.shapes for d in done] + [blobs[0].only(blobs[1])]
        try_these = single & (land.area <= ONE[0]) & (np.nan_to_num(lot_seen.now) >= np.where(slim, 0.2, 0.4))
        share, own = _alone(survey, land.only(try_these), known, [high[d.origin] for d in done] + [high[:-1]], slim)
        has = np.maximum(by_people, cover) >= 0.1
        sure = try_these & ~slim & (share >= PLAIN[0]) & (has | (own >= PLAIN[1]))
        there = local(centre[sure], has[sure].astype(float), centre, None)
        full = np.clip((there - WHOLE[0]) / (WHOLE[1] - WHOLE[0]), 0, 1)
        unknown = np.isnan(there)
        if unknown.any():                                           # large blocks and no small lots
            told = _told(survey, known, land.only(unknown))
            full[unknown] = np.nan_to_num(np.clip((told[unknown] - ROOFS[0]) / (ROOFS[1] - ROOFS[0]), 0, 1))
        clearly = (share >= np.where(slim, SLIM[0], full * CLEARLY[0])) & (own >= np.where(slim, SLIM[1], full * CLEARLY[1]))
        clearly &= (wide >= full * CLEARLY[2]) | _in_a_row(centre, wide, clearly & single & (parts == 0) & ~taken)
        built &= clearly | ~try_these & (full < 0.5)

    # 4. One building with the sides of the lot
    weight = np.where(box >= FULL[0], TRUST[0], TRUST[1])[:, None]
    from_map = have & (box >= FULL[1])
    missing = single & ~taken & ~from_map & built & (~slim | clearly) & (land.area >= 40) & ((land.area <= ONE[0]) | (parts == 0))
    missing &= ~owned
    if maps is not None:                    # on lots where the map is in place and has a building, that building stays
        missing &= redraw | (cover < 0.05)
    # Of houses in a row that the map has as one, each lot keeps its part, also when it is small.
    from_map |= have & ~missing & ~taken & shared & (box * land.area >= KEPT[0])
    pulled = np.clip(amiss, *PULLED)[:, None]
    ways = np.where(from_map[:, None], back + (1 - weight) * np.clip(typical - back, -pulled, pulled), typical)
    crossed = None
    if missing.any():
        for _ in range(ROUNDS):
            near = _boxes(sides, from_map | missing, ways)
            ways[missing] = _fit(sides, np.flatnonzero(missing), typical[missing], vary[missing], ways[missing], survey,
                                 [d.shapes for d in done] + [near.shapes], land)
        crossed = _boxes(sides, missing, ways)                      # more than one building: the images alone draw them (6)
        crossed = crossed.select(_several(survey, crossed.shapes))
        missing[crossed.lot] = False
    lot_shape = _boxes(sides, from_map | missing, ways)
    lot_shape.source = np.where(from_map[lot_shape.lot], LOT, IMAGE).astype(np.int8)
    lot_shape.origin = np.where(from_map[lot_shape.lot], first[lot_shape.lot], -1)
    done.append(lot_shape)
    taken[lot_shape.lot] = True
    progress(0.85)

    # 5. The other outlines by a computer
    if blobs is not None:
        shapes, machine, home, most, redraw, shift, loose = blobs
        used_up = gone_into >= 0.5
        on_lot = home >= 0
        small = on_lot & redraw[home] & ~taken[home] & machine                  # a small outline on a lot that looks empty
        small &= (shapes.area >= KEPT[0]) & ~(seen.now < KEPT[1]) & (most > 0.5)
        off = machine & (most < 0.5) & ~used_up & (shapes.area >= LONE[0]) & ~(seen.now < LONE[1])
        rest = machine & on_lot & (most >= 0.5) & ~redraw[home] & ~taken[home]
        keep = small | off | rest
        # The lots show how far the map of the neighbourhood stands off; what stands on no small lot goes along.
        moved = from_map & have & (box >= FULL[0]) & (first >= 0)
        at = np.flatnonzero(moved)
        now_at = _boxes(sides, moved, ways)
        there = np.isin(at, now_at.lot)
        way = np.column_stack([now_at.shapes.x, now_at.shapes.y]) - np.column_stack([shapes.x, shapes.y])[first[at[there]]]
        place = np.column_stack([shapes.x, shapes.y])
        way = np.column_stack([local(centre[at[there]], way[:, k], place, 50) for k in (0, 1)])
        shapes = shapes.moved(np.where((keep & ~shift & loose)[:, None], np.nan_to_num(way) * 0.75, 0))
        done.append(Drawn(shapes.select(keep), np.full(keep.sum(), MACHINE, np.int8), np.flatnonzero(keep),
                          np.full(keep.sum(), -1)))
    out = join(done)

    # 6. What only the survey shows, on large sites and between the lots
    if survey:
        closed = taken | (single & (owned | ~built) & (land.area <= ONE[0]))
        more, replaced = traced(land, out, survey, closed, maps is not None, full, high[out.origin], ground)
        if crossed is not None and crossed.shapes.n:                # where they drew less than half of it, the one building stays
            a, _, piece = overlay(crossed.shapes, more.shapes)
            there = np.bincount(a, weights=piece.area, minlength=crossed.shapes.n) >= 0.4 * crossed.shapes.area
            crossed.source[:] = IMAGE
            more = join([more, crossed.select(~there)])
        out = join([out.select(~replaced), more])
    progress(0.95)
    return tidy(out, overlay, minus, mapped[out.origin], inside[out.origin])


def tidy(drawn, overlay, minus, tall, inside):
    """No two buildings on the same ground. The better source stays whole; of two alike, the larger one.

    `tall` holds the heights on the map. A tower that people drew on the outline of its lower floors stays, and is cut out
    of them. `inside`: buildings inside the wall of a site. The site next door may lie a little over them, and they stay.
    """
    a, b, piece = overlay(drawn.shapes, drawn.shapes)
    pair = (a < b) & (piece.area > TOUCH)
    a, b, common = a[pair], b[pair], piece.area[pair]
    size = drawn.shapes.area
    rank = np.array([0, 1, 5, 2, 3, 4, 0])[drawn.source]
    swap = (rank[a] > rank[b]) | ((rank[a] == rank[b]) & (size[a] < size[b]))
    a, b = np.where(swap, b, a), np.where(swap, a, b)                       # now b gives way to a
    computer, people = drawn.source[b] == MACHINE, drawn.source[a] == PEOPLE
    lost = common / np.maximum(size[b], 1e-6) > np.where(computer & people & ~inside[b], SAME[2],
                                                         np.where(computer, SAME[1], SAME[0]))
    tower = lost & (drawn.source[a] == PEOPLE) & (drawn.source[b] == PEOPLE) & (size[b] < TOWER[0] * size[a]) & np.isfinite(
        tall[b]) & ~(tall[b] < tall[a] + TOWER[1])
    a, b, lost = np.where(tower, b, a), np.where(tower, a, b), lost & ~tower
    keep = np.ones(len(size), dtype=bool)
    order = np.lexsort((-size[a], rank[a]))
    for i in order.tolist():                                                # decided from the best building down
        if lost[i] and keep[a[i]]:
            keep[b[i]] = False
    cut = ~lost & keep[a] & keep[b]
    who, others = np.unique(b[cut]), {}
    for i in np.flatnonzero(cut).tolist():
        others.setdefault(int(b[i]), []).append(int(a[i]))
    if len(who):
        whole = np.zeros(len(size), dtype=bool)
        whole[np.concatenate([a[cut], who])] = True
        number = np.cumsum(whole) - 1
        good, new = minus(drawn.shapes.select(whole), number[who], [[number[j] for j in others[int(k)]] for k in who])
        keep[who[~good]] = False
        drawn = Drawn(drawn.shapes.replaced(who[good], new.select(good)), drawn.source, drawn.origin, drawn.lot)
    return drawn.select(keep)


def join(sets):
    return Drawn(Polygons.join([d.shapes for d in sets]), *(np.concatenate([getattr(d, k) for d in sets])
                                                            for k in ('source', 'origin', 'lot')))


def sites(shapes, within, seen):
    """Outlines by people that show the wall of a site, not a building. `within`: the outline that holds each one, or -1."""
    inner = within >= 0
    full = np.bincount(within[inner], weights=shapes.area[inner], minlength=shapes.n) / np.maximum(shapes.area, 1e-6)
    built = np.fmax(seen.now, seen.year)
    with np.errstate(invalid='ignore'):
        return (full >= SITE[0]) & (full < SITE[1]) & (built < np.minimum(SITE[1], full + SITE[2]))


def yards(shapes, kind, seen):
    """Very large outlines where the images show hardly any building: container yards, parade grounds, gardens of palaces."""
    with np.errstate(invalid='ignore'):
        lawn = np.isin(kind, ('parking', 'garage', 'garages')) & (seen.green >= LAWN)
        return (shapes.area >= YARD[0]) & (np.fmax(seen.now, seen.year) < YARD[1]) & ~(seen.height >= YARD[2]) & ~lawn


def clean(shapes, machine, seen, doubt=False):
    """Which outlines of the map can be buildings. `doubt`: those the computer was not sure of."""
    ok = shapes.area >= np.where(machine, TINY[1], TINY[0])
    group = model.equal_rows(np.nan_to_num(shapes.area), np.nan_to_num(shapes.x), np.nan_to_num(shapes.y))
    once = np.zeros(shapes.n, dtype=bool)
    once[np.unique(group, return_index=True)[1]] = True
    place = np.column_stack([shapes.x, shapes.y])
    real = machine & ok & (seen.peak >= FAINT[2])               # a neighbourhood that was pulled down does not count
    usual = _fallback(local(place[real], seen.peak[real], place, 50), 0.85)             # trees hide more in some places
    with np.errstate(invalid='ignore'):
        nothing = seen.peak < np.clip(FAINT[0] * usual, FAINT[1], FAINT[2])
        nothing |= (shapes.area >= EMPTY[0]) & (np.fmin(seen.now, seen.year) < EMPTY[1]) | (seen.year < NEVER)
        by_people = (local(place[ok], np.where(machine, 0, shapes.area)[ok], place, None)
                     / local(place[ok], shapes.area[ok], place, None))
        nothing |= (shapes.area < SPARE[0]) & (by_people >= SPARE[1])
        nothing |= doubt & ~(seen.now >= ROOF)
    return ok & once & ~(machine & nothing)


def _homes(land, shapes, ok, overlay):
    """The common parts of lots and outlines, the lot that holds most of each outline (or -1), and how much of it."""
    p, b, piece = overlay(land, shapes.only(ok))
    inside = piece.area / np.maximum(shapes.area[b], 1e-6)
    home, most = np.full(shapes.n, -1), np.zeros(shapes.n)
    order = np.lexsort((-land.area[p], np.round(inside, 2)))
    home[b[order]], most[b[order]] = p[order], inside[order]
    return p, b, piece, home, most


def _amiss(place, need, these, at):
    """The way that a quarter of the outlines around must move at least, in metres."""
    these = these & np.isfinite(need)
    return np.nan_to_num(_fallback(local(place[these], need[these], at, 75), 0.0))


def _beside(shapes, sides, home, most, ok):
    """Outlines that can be compared with their lots, and the distance of each from every side of its lot."""
    which = np.flatnonzero(ok & (home >= 0) & (most > MOVED))
    which = which[sides.count[home[which]] >= 3]
    if not len(which):
        return which, np.zeros((0, lots.MOST))
    xy, start, which = _corners(shapes, which)
    return which, lots.edges(sides, home[which], xy, start)


def _usual(shapes, sides, home, small, machine, which, edge):
    """How far the buildings around usually keep from the lines of small lots: half of the room at their narrow sides."""
    out, half = np.zeros(len(which)), np.maximum(lots.room(sides, home[which], edge), 0)
    half = np.where(half > ROOMY, 0, half)
    half[~small[home[which]] | (shapes.area[which] <= 60)] = np.nan
    place = np.column_stack([shapes.x, shapes.y])[which]
    for kind in (False, True):
        these = machine[which] == kind
        if these.any():
            out[these] = _fallback(local(place[these], half[these], place[these], 50), 0)
    return out


def _common(shapes, sides, home, most, ok, small, machine):
    """The way that brings the outlines of every neighbourhood back to their land, all together. Only small lots tell it."""
    out = np.zeros((shapes.n, 2))
    which, edge = _beside(shapes, sides, home, most, ok & small[home] & (shapes.area > 60))
    if len(which):
        edge = edge - _usual(shapes, sides, home, small, machine, which, edge)[:, None]
        place = np.column_stack([shapes.x, shapes.y])
        for kind in (False, True):
            these, mine = machine[which] == kind, machine == kind
            out[mine] = lots.common_way(sides, home[which[these]], edge[these], place[which[these]], place[mine])
    return out


def _ways(shapes, sides, home, most, ok, small, machine, usual):
    """The shortest way of every outline into its lot, and its length. NaN where it has no lot or the way is too long.

    `usual`: it shall also keep the usual distance from the lines.
    """
    move, need = np.zeros((shapes.n, 2)), np.full(shapes.n, np.nan)
    which, edge = _beside(shapes, sides, home, most, ok)
    if len(which):
        slack = _usual(shapes, sides, home, small, machine, which, edge) if usual else 0.5
        way, good = lots.smallest_move(sides, home[which], edge, slack, FAR)
        move[which], need[which] = way, np.where(good, np.hypot(way[:, 0], way[:, 1]), np.nan)
    return move, need


def _nearest(back, sides, shapes, which, lot):
    """Bring the distances of lots down to those of the shapes `which` that stand on them."""
    if not len(which):
        return
    size = np.diff(shapes.ring_start)
    ring = shapes.ring_area >= 0
    first = np.searchsorted(shapes.owner, which)
    last = np.searchsorted(shapes.owner, which, side='right')
    pick = np.repeat(np.arange(len(which)), last - first)
    at = np.repeat(first - np.r_[0, np.cumsum(last - first)[:-1]], last - first) + np.arange(len(pick))
    at, pick = at[ring[at]], pick[ring[at]]
    n = size[at]
    corner = np.repeat(shapes.ring_start[at] - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
    who = lot[np.repeat(pick, n)]
    d = np.maximum(sides.distance(who, shapes.xy[corner]), 0)
    order = np.argsort(who, kind='stable')
    who, d = who[order], d[order]
    start = np.flatnonzero(np.r_[True, who[1:] != who[:-1]])
    back[who[start]] = np.fmin(back[who[start]], np.fmin.reduceat(d, start, axis=0))


def _habits(back, depth, wide, centre):
    """How far the buildings around stand from the lines of their lots, and by how much that varies, for every side of the lots.

    The ends of a long lot, towards the street and the yard, have other habits than its sides."""
    end = (depth < 1e8) & (depth > LONG * wide[:, None])
    usual, vary = np.zeros(back.shape), np.zeros(back.shape)
    for kind in (0, 1):
        i, j = np.nonzero(np.isfinite(back) & (end == bool(kind)) & (depth < 1e8))
        low, mid, high = (local(centre[i], back[i, j], centre, p, 200) for p in (25, 50, 75))
        mid = np.minimum(np.clip(_fallback(mid, USUAL), 0.5, 6.0 if not kind else 12.0)[:, None], THIN[kind] * depth)
        far = np.clip(np.where(np.isfinite(low), (high - low) / 1.35, UNSURE[kind]), *VARY)[:, None]
        usual, vary = np.where(end == bool(kind), mid, usual), np.where(end == bool(kind), far, vary)
    return usual, vary


def _area(sides, lot, back):
    """Area of the lots with their sides moved inwards, NaN where nothing is left."""
    corner, used, ok = sides.shape(lot, back)
    n = np.maximum(sides.count[lot], 1)
    nxt = (np.arange(lots.MOST)[None] + 1) % n[:, None]
    q = corner[np.arange(len(lot))[:, None], nxt]
    base = np.where(used[:, :1, None], corner[:, :1], 0)
    p, q = corner - base, q - base
    cross = np.where(used, p[:, :, 0] * q[:, :, 1] - q[:, :, 0] * p[:, :, 1], 0)
    return np.where(ok, cross.sum(axis=1) / 2, np.nan)


def _boxes(sides, chosen, ways):
    """Shapes of the chosen lots with every side moved inwards. Ways that leave nothing are made shorter."""
    lot = np.flatnonzero(chosen)
    way = np.nan_to_num(ways[lot])
    corner, used, ok = sides.shape(lot, way)
    for _ in range(4):
        bad = np.flatnonzero(~ok)
        if not len(bad):
            break
        way[bad] *= 0.5
        corner[bad], used[bad], ok[bad] = sides.shape(lot[bad], way[bad])
    size = _area(sides, lot, way)
    good = ok & (size >= TINY[1]) & (size <= SHARP * _area(sides, lot, np.zeros_like(way)))
    lot, corner, used = lot[good], corner[good], used[good]
    count = used.sum(axis=1)
    shapes = Polygons(corner[used], np.r_[0, np.cumsum(count)], np.arange(len(lot)), len(lot))
    return Drawn(shapes, np.zeros(len(lot), np.int8), np.full(len(lot), -1), lot)


# ---------------------------------------------------------------- distances from the satellite survey

def _several(survey, shapes):
    """Shapes through which open ground runs: there stand parts of two or more buildings, like the halls of a market that is
    divided the other way."""
    boxes, (count, bare, roofs) = shapes.boxes(), np.zeros((3, shapes.n))
    for key, block in survey.blocks:
        near, xy, ring_start, owner = survey.around(key, block, shapes, boxes)
        if not len(near):
            continue
        grid, share = survey.grid(key, block), survey.raw(key, block, 0)
        number = np.full(grid.rows * grid.cols, -1, np.int32)
        o, at = grid.cells(xy, ring_start, owner)
        number[at] = near[o]
        number = number.reshape(grid.shape)
        inner = (number >= 0) & (share != scan.UNKNOWN)
        for most in (ndimage.maximum_filter, ndimage.minimum_filter):       # two cells away from the walls and the next lot
            inner &= most(number, 5) == number
        roof = inner & (share >= SEVERAL[1] * scan.LEVELS)
        count += np.bincount(number[inner], minlength=shapes.n)
        bare += np.bincount(number[inner & ~roof], minlength=shapes.n)
        label, n = ndimage.label(roof)
        whose = np.zeros(n + 1, dtype=np.int64)
        whose[label[roof]] = number[roof]
        large = np.flatnonzero(np.bincount(label[roof], minlength=n + 1) * grid.cell ** 2 >= SEVERAL[2])
        roofs = np.maximum(roofs, np.bincount(whose[large], minlength=shapes.n))
    return (bare >= SEVERAL[0] * np.maximum(count, 1)) & (roofs >= 2)


def _blur(survey, key, block, sets, boxes):
    """How the drawn buildings would look in the survey: their share of every cell, blurred like the images."""
    grid = survey.grid(key, block)
    cover = np.zeros(grid.shape, dtype=np.float32)
    for shapes, box in zip(sets, boxes):
        _, xy, ring_start, owner = survey.around(key, block, shapes, box)
        if len(owner):
            cover[grid.cover(xy, ring_start, owner)] = 1
    return ndimage.gaussian_filter(cover, SIGMA / grid.cell, truncate=3)


def _aside(survey, key, block, sets, boxes, heights):
    """Cells beside tall buildings, where the images can show the wall and the roof of the building instead of the ground: the
    satellite looks at it from the east or the west. `heights`: metres for every building of the sets."""
    grid = survey.grid(key, block)
    top = np.zeros(grid.rows * grid.cols, dtype=np.float32)
    for shapes, box, height in zip(sets, boxes, heights):
        who, xy, ring_start, owner = survey.around(key, block, shapes.only(np.nan_to_num(height) >= LEAN[1]), box)
        if len(owner):
            o, at = grid.cells(xy, ring_start, owner)
            np.maximum.at(top, at, height[who[o]].astype(np.float32))
    top = np.minimum(top.reshape(grid.shape) * LEAN[0], 200) / grid.cell
    out = np.zeros(grid.shape, dtype=bool)
    for step in range(1, int(top.max()) + 1):
        far = top >= step
        out[:, step:] |= far[:, :-step]
        out[:, :-step] |= far[:, step:]
    return out & (top == 0)


def _levels(low, high):
    """Share that the survey gives to open ground and to roofs: models and regions show them a little brighter or darker."""
    low, high = np.concatenate(low), np.concatenate(high)
    empty = float(np.median(low)) / scan.LEVELS if len(low) > 200 else 0.10
    full = float(np.median(high)) / scan.LEVELS if len(high) > 200 else 0.90
    return min(max(empty, 0.0), 0.25), min(max(full, 0.75), 1.0)


def _in_a_row(centre, wide, these, least=3):
    """Narrow lots that stand side by side with others of `these`: together they are as wide as a building that can be seen."""
    out = np.zeros(len(these), dtype=bool)
    at = np.flatnonzero(these)
    if len(at) >= least:
        far, _ = cKDTree(centre[at]).query(centre[at], k=least)
        out[at] = far[:, -1] <= least * wide[at]
    return out


def _told(survey, sets, land, size=32, least=40):
    """Part of the roofs which the survey is sure of that the outlines cover, around every piece of land. NaN where too few are near."""
    box, set_boxes, at, part, weight = land.boxes(), [s.boxes() for s in sets], [], [], []
    for key, block in survey.blocks:
        if not len(survey.around(key, block, land, box, margin=1000)[0]):
            continue
        now, year, known, _ = survey.read(key, block)
        grid = survey.grid(key, block)
        sure = ndimage.binary_erosion((now >= 0.9) & (year >= 0.8) & known)
        cover = np.zeros(grid.shape, dtype=bool)
        for shapes, b in zip(sets, set_boxes):
            _, xy, ring_start, owner = survey.around(key, block, shapes, b)
            if len(owner):
                cover |= grid.cover(xy, ring_start, owner)
        square = lambda v: v.reshape(grid.rows // size, size, -1, size).sum(axis=(1, 3))
        roofs, told = square(sure), square(sure & cover)
        r, c = np.nonzero(roofs >= least)
        at.append(scan._moved(np.column_stack([grid.west + (c + 0.5) * size * grid.cell, grid.north - (r + 0.5) * size * grid.cell]),
                              key[1], survey.epsg))
        part.append(told[r, c])
        weight.append(roofs[r, c])
    if not at:
        return np.full(land.n, np.nan)
    at, part, weight = (np.concatenate(v).astype(np.float64) for v in (at, part, weight))
    centre = np.column_stack([land.x, land.y])
    return local(at, part, centre, None) / local(at, weight, centre, None)


def _alone(survey, part, sets, heights, slim):
    """Mean share on every polygon of `part`, and the same without the light from the buildings around it, for lots that have
    no building themselves. Both are 0 where nothing is known, and 1 on a full roof. Of the `slim` ones only the half that looks
    most like a roof counts: the house stands at one end of its lot, and the rest is a yard. `heights`: of the buildings in
    the sets."""
    boxes, set_boxes = part.boxes(), [s.boxes() for s in sets]
    count, seen, told = np.zeros((3, part.n))
    low, high = [], []
    for key, block in survey.blocks:
        near, xy, ring_start, owner = survey.around(key, block, part, boxes)
        if not len(near):
            continue
        share = survey.raw(key, block, 0).ravel()
        there = _blur(survey, key, block, sets, set_boxes)
        there = np.maximum(there, _aside(survey, key, block, sets, set_boxes, heights)).ravel()
        o, at = survey.grid(key, block).cells(xy, ring_start, owner)
        known = share[at] != scan.UNKNOWN
        o, at = near[o[known]], at[known]
        if slim[near].any():
            order = np.lexsort((-share[at].astype(np.int32), o))
            o, at = o[order], at[order]
            first = np.flatnonzero(np.r_[True, o[1:] != o[:-1]])
            size = np.repeat(np.diff(np.r_[first, len(o)]), np.diff(np.r_[first, len(o)]))
            keep = ~slim[o] | (np.arange(len(o)) - np.repeat(first, size[first]) < (size + 1) // 2)
            o, at = o[keep], at[keep]
        count += np.bincount(o, minlength=part.n)
        seen += np.bincount(o, weights=share[at], minlength=part.n)
        told += np.bincount(o, weights=there[at], minlength=part.n)
        v, w = share[::37], there[::37]
        low.append(v[(w > 0.02) & (w < 0.10) & (v != scan.UNKNOWN)])
        high.append(v[(w > 0.85) & (v != scan.UNKNOWN)])
    if not low:
        return np.zeros((2, part.n))
    empty, full = _levels(low, high)
    count = np.maximum(count, 1)
    seen, told = np.clip((seen / count / scan.LEVELS - empty) / (full - empty), 0, 1), told / count
    return seen, (seen - told) / (1 - np.clip(told, 0, 0.9))


def _fit(sides, lot, typical, vary, first, survey, sets, land, turns=8, most=40000):
    """Distances from the sides of the lots at which a building explains best what the survey shows there.

    Every wall is pulled towards the usual distance `typical`, the less the more it varies around. The buildings next door are
    part of the picture, so their share is taken off first. `sets`: all buildings known so far, and those of the lots with the
    walls at `first`.
    """
    chosen = np.zeros(land.n, dtype=bool)
    chosen[lot] = True
    part = land.only(chosen)
    boxes, set_boxes = part.boxes(), [s.boxes() for s in sets]
    number = np.full(land.n, -1)
    number[lot] = np.arange(len(lot))
    who, place, now, blur, low, high = [], [], [], [], [], []
    for key, block in survey.blocks:
        near, xy, ring_start, owner = survey.around(key, block, part, boxes)
        if not len(near):
            continue
        grid = survey.grid(key, block)
        share = survey.raw(key, block, 0).ravel()
        there = _blur(survey, key, block, sets, set_boxes).ravel()
        o, at = grid.cells(xy, ring_start, owner)
        r, c = at // grid.cols, at % grid.cols
        known = (share[at] != scan.UNKNOWN) & (r % 2 == 0) & (c % 2 == 0)     # the images have pixels of 10 m: 5 m will do
        o, at, r, c = o[known], at[known], r[known], c[known]
        who.append(number[near[o]])
        place.append(scan._moved(np.column_stack([grid.west + (c + 0.5) * grid.cell, grid.north - (r + 0.5) * grid.cell]),
                                 key[1], survey.epsg))
        now.append(share[at].astype(np.float32) / scan.LEVELS)
        blur.append(there[at])
        v, w = share[::37], there[::37]
        low.append(v[(w > 0.02) & (w < 0.10) & (v != scan.UNKNOWN)])
        high.append(v[(w > 0.85) & (v != scan.UNKNOWN)])
    out = first.copy()
    if not who:
        return out
    who, place, now, blur = (np.concatenate(v) for v in (who, place, now, blur))
    empty, full = _levels(low, high)
    order = np.argsort(who, kind='stable')
    who, place, values = who[order], place[order], np.column_stack([(now - empty) / (full - empty), blur])[order]
    for k in range(0, len(lot), most):
        n = min(most, len(lot) - k)
        a, b = np.searchsorted(who, [k, k + n])
        for m in np.unique(sides.count[lot[k:k + n]]).tolist():             # lots with the same number of sides together
            mine = np.flatnonzero(sides.count[lot[k:k + n]] == m)
            place_of = np.full(n, -1)
            place_of[mine] = np.arange(len(mine))
            row = place_of[who[a:b] - k]
            use = row >= 0
            if use.any():
                out[k + mine, :m] = _solve(sides, lot[k + mine], row[use], place[a:b][use], values[a:b][use],
                                           typical[k + mine, :m], vary[k + mine, :m], first[k + mine, :m], turns)
    return out


def _solve(sides, lot, who, place, values, usual, vary, first, turns):
    """Least squares for many lots at once (Gauss-Newton), all with as many sides as `first` has columns."""
    n, m = first.shape
    d = ((place[:, None, :] - sides.point[lot, :m][who]) * sides.normal[lot, :m][who]).sum(axis=2)
    each = lambda way: np.maximum(special.ndtr((d - way[who]) / SIGMA), 1e-6)
    target = values[:, 0] - np.clip(values[:, 1] - each(first).prod(axis=1), 0, 1)              # without the neighbours
    way = first.copy()
    for _ in range(turns):
        part = each(way)
        whole = part.prod(axis=1)
        slope = -(whole[:, None] / part) * np.exp(-0.5 * ((d - way[who]) / SIGMA) ** 2) / (SIGMA * 2.5066)
        rest = target - whole
        hold = 1 / (vary ** 2 + ((way - usual) / HOLD) ** 2)
        matrix, right = np.empty((n, m, m)), np.empty((n, m))
        for i in range(m):
            right[:, i] = PULL * np.bincount(who, weights=slope[:, i] * rest, minlength=n) - hold[:, i] * (way - usual)[:, i]
            for j in range(i, m):
                matrix[:, i, j] = matrix[:, j, i] = PULL * np.bincount(who, weights=slope[:, i] * slope[:, j], minlength=n)
        matrix[:, np.arange(m), np.arange(m)] += np.maximum(hold, 0.01)
        step = np.clip(np.linalg.solve(matrix, right[:, :, None])[:, :, 0], -2, 2)
        way = np.clip(way + step, 0, 40)
        if np.abs(step).max() < 0.05:
            break
    return way


# ---------------------------------------------------------------- outlines from the survey alone

def traced(land, drawn, survey, closed, with_map, full, height, ground):
    """Buildings that only the survey shows, away from the lots that are `closed` because they are drawn or empty.

    `full` says for every lot how complete the map is around it, `height` how high the drawn buildings are. On the yards
    `ground` the map had one large outline and not the buildings, so there it is not complete. Returns the new buildings, and
    the outlines by a computer that they replace, because these showed only parts of the building.
    """
    boxes, drawn_boxes, ground_boxes = land.boxes(), drawn.shapes.boxes(), ground.boxes()
    turns, drawn_turns = trace.directions(land), trace.directions(drawn.shapes)
    shut, weak = land.only(closed), drawn.shapes.only(drawn.source == MACHINE)
    out, replaced = [], np.zeros(len(drawn.source), dtype=bool)
    fine = lambda v: v.repeat(scan.vision.FINE, axis=0).repeat(scan.vision.FINE, axis=1)
    for key, block in survey.blocks:
        now, year, known, flat = survey.read(key, block)
        grid, alike = survey.grid(key, block), fine(survey.likeness(key, block))

        def cells(shapes, box, value=None):
            who, xy, ring_start, owner = survey.around(key, block, shapes, box)
            cover = np.full(grid.rows * grid.cols, -1, np.int32)
            if len(owner):
                o, at = grid.cells(xy, ring_start, owner)
                cover[at] = who[o]
            return cover.reshape(grid.shape)
        there, number = cells(drawn.shapes, drawn_boxes) >= 0, cells(weak, drawn_boxes)
        lot, yard = cells(land, boxes), cells(ground, ground_boxes) >= 0
        free = ((lot >= 0) | yard) & (cells(shut, boxes) < 0) & known & ~flat
        level = np.clip((now - 0.1) / 0.8, 0, 1)

        def draw_one(near, own):
            place = model.Grid(grid.west + near[1].start * grid.cell, grid.north - near[0].start * grid.cell, grid.cell, *own.shape)
            angle = _walls(((boxes, turns), (drawn_boxes, drawn_turns)), level[near], own, place, key, survey.epsg)
            for polygon in trace.building(level[near], own, place, angle):
                out.append([[scan._moved(ring, key[1], survey.epsg) for ring in polygon]])

        # Outlines by a computer that show only parts of a building
        if (number >= 0).any():
            told = ndimage.gaussian_filter(there.astype(np.float32), SIGMA / grid.cell, truncate=3)
            hole = ndimage.binary_opening((level >= HOLE[0]) & (told < HOLE[1]) & free)
            for parts, holes, near in _groups(hole, number, grid.cell):
                missing = holes.sum() * grid.cell ** 2
                whole = missing + drawn.shapes.area[parts].sum()
                if missing < BROKEN[0] * whole or not BROKEN[1] <= whole <= BROKEN[2] or year[near][holes].mean() < OLDER:
                    continue
                old = np.isin(number[near], parts)
                own = ndimage.binary_closing(holes | old, iterations=3) | holes | old
                core = ndimage.binary_erosion(own, iterations=4)
                core = core if core.sum() >= 20 else own
                inside = level[near][core].mean()
                if (year[near][core].mean() < FALSE[0] and missing > FALSE[1] * whole
                        and alike[near][holes].mean() >= FALSE[2]):
                    continue
                pieces = np.median(drawn.shapes.area[parts]) <= SOLID[1] * whole
                if (inside >= SOLID[0] and pieces) or (inside >= HUGE[0] and whole >= HUGE[1]):
                    draw_one(near, _grow(own, 2) & ~(there[near] & ~old))
                    there[near] |= own
                    replaced[parts] = True

        # Buildings that the map does not have
        label, count = ndimage.label(ndimage.binary_opening((now > scan.SEEN) & free & ~_grow(there, 2)))
        if not count:
            continue
        found = ndimage.find_objects(label)
        size = np.bincount(label.ravel(), minlength=count + 1)[1:]
        aside = _aside(survey, key, block, [drawn.shapes], [drawn_boxes], [height])
        for k in np.flatnonzero(size * grid.cell ** 2 >= LEAST).tolist():
            box = found[k]
            mine = label[box] == k + 1
            # Yards, sports fields and shadows can look like a roof in the newest images, but not over the whole year.
            limit = np.array(NEW if with_map else ALONE)
            limit += (np.array(NEWER) - limit) * np.median(np.where(yard[box], 0, full[lot[box]])[mine])
            if now[box][mine].mean() < limit[0] or year[box][mine].mean() < limit[1]:
                continue
            near = _window(box[0].start, box[1].start, box[0].stop, box[1].stop, 4)
            each = trace.split(level[near], label[near] == k + 1, grid.cell)
            for i, part in enumerate(ndimage.find_objects(each), 1):
                part = _window(part[0].start, part[1].start, part[0].stop, part[1].stop, 4)
                own, other = each[part] == i, (each[part] > 0) & (each[part] != i)
                at = tuple(slice(n.start + p.start, min(n.start + p.stop, n.stop)) for n, p in zip(near, part))
                if own.sum() * grid.cell ** 2 >= LEAST / 2 and aside[at][own].mean() < ASIDE:
                    draw_one(at, _grow(own, 2) & ~there[at] & ~_grow(other, 1))
    shapes = from_lists(out) if out else Polygons.empty()
    return Drawn(shapes, np.full(shapes.n, TRACED, np.int8), np.full(shapes.n, -1), np.full(shapes.n, -1)), replaced


def _grow(cells, by):
    return ndimage.binary_dilation(cells, iterations=by)


def _groups(hole, number, cell, least=100.0):
    """Holes and the outlines that touch them, joined into groups: numbers of the outlines, cells of the holes, window."""
    label, count = ndimage.label(hole)
    if not count:
        return
    size = np.bincount(label.ravel(), minlength=count + 1) * cell ** 2
    big = np.flatnonzero(size >= least)
    big = big[big > 0]
    reach = ndimage.grey_dilation(np.where(np.isin(label, big), label, 0), size=(5, 5))
    touch = (reach > 0) & (number >= 0)
    pairs = np.unique(np.column_stack([reach[touch], number[touch]]), axis=0)
    lead = {}

    def find(v):
        while lead.setdefault(v, v) != v:
            lead[v] = lead[lead[v]]
            v = lead[v]
        return v
    for h, n in pairs.tolist():
        lead[find(('hole', h))] = find(('part', n))
    groups = {}
    for v in list(lead):
        groups.setdefault(find(v), []).append(v)
    boxes = ndimage.find_objects(label)
    shifted = ndimage.find_objects(number + 1)
    for members in groups.values():
        holes, parts = [v for k, v in members if k == 'hole'], [v for k, v in members if k == 'part']
        spans = [boxes[h - 1] for h in holes] + [shifted[p] for p in parts]
        near = _window(min(s[0].start for s in spans), min(s[1].start for s in spans),
                       max(s[0].stop for s in spans), max(s[1].stop for s in spans), 5)
        yield np.array(parts), np.isin(label[near], holes), near


def _window(r0, c0, r1, c1, room):
    return slice(max(int(r0) - room, 0), int(r1) + room), slice(max(int(c0) - room, 0), int(c1) + room)


def _walls(around, share, own, grid, key, epsg, reach=60.0):
    """Direction of the walls of a new building: as the survey shows them, and as the land and the buildings around it run."""
    r, c = np.nonzero(own)
    middle = np.array([[grid.west + (c.mean() + 0.5) * grid.cell, grid.north - (r.mean() + 0.5) * grid.cell]])
    (x, y), (x1, y1) = scan._moved(np.vstack([middle, middle + [100, 0]]), key[1], epsg)
    turn = np.exp(-4j * np.arctan2(y1 - y, x1 - x))                         # from the system of the land to that of the images
    hint = 0j
    for boxes, (runs, length) in around:
        near = np.flatnonzero((boxes[:, 0] <= x + reach) & (boxes[:, 2] >= x - reach) & (boxes[:, 1] <= y + reach) & (
            boxes[:, 3] >= y - reach))
        hint += runs[near].sum() / max(length[near].sum(), 1) * turn / len(around)
    return trace.walls(share, own, grid.cell, hint)
