"""Writes the report of one run: a single HTML file in simple English, with its maps inside."""
import base64
import html
import io

import numpy as np
from scipy import ndimage

from . import classify, geo, model, more, overture, scan, sentinel
from .layers import DENSITY_BREAKS, DENSITY_COLORS, INDEX_BREAKS, NAVY, QUIET, RAMP, TEAL

MAP_PIXELS = 1500
LISTED = 20                    # zones in the table, and numbered on the main map


def rounded(v, figures=3):
    """Number with only the digits the estimate can support."""
    v = float(v)
    if v <= 0:
        return '0'
    k = max(int(np.floor(np.log10(v))) - figures + 1, 0)
    return format(int(round(v / 10 ** k) * 10 ** k), ',')


def percent(v, digits=0):
    """A share that is too small for the digits shown is not written as nothing."""
    least = 10.0 ** -digits
    return '%s%.*f%%' % (('under ', digits, least) if 0 < 100 * v < least / 2 else ('', digits, 100 * v))


# ---------------------------------------------------------------- maps

def _hex(colors):
    return np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in colors], dtype=float) / 255


class Canvas(object):
    """City blocks drawn from the parcels, on which every map of the report is painted."""

    def __init__(self, grid, mask, shown, parcels, pixels):
        r, c = np.nonzero(shown)
        margin = int(400 / grid.cell) + 1
        r0, r1 = max(r.min() - margin, 0), min(r.max() + margin, grid.rows - 1)
        c0, c1 = max(c.min() - margin, 0), min(c.max() + margin, grid.cols - 1)
        west, north = grid.west + c0 * grid.cell, grid.north - r0 * grid.cell
        width, height = (c1 - c0 + 1) * grid.cell, (r1 - r0 + 1) * grid.cell
        step = max(width / float(pixels), height / float(pixels * 1.15))
        self.fine = model.Grid(west, north, step, int(height / step), int(width / step))
        self.blocks = self.fine.cover(parcels.xy, parcels.ring_start, parcels.owner)
        rows = (np.arange(self.fine.rows) + 0.5) * step / grid.cell + r0 - 0.5
        cols = (np.arange(self.fine.cols) + 0.5) * step / grid.cell + c0 - 0.5
        self.at = np.meshgrid(rows, cols, indexing='ij')
        self.mask = self.sample(mask.astype(float)) > 0.5

    def sample(self, values):
        return ndimage.map_coordinates(values, self.at, order=1, mode='nearest')

    def paint(self, values, breaks, colors, clear_first=False):
        """Colour the classes on the blocks and a lighter tint of them on the streets."""
        v = self.sample(values)
        k = np.clip(np.searchsorted(breaks, v, side='left'), 0, len(colors) - 1)
        image = _hex(colors)[k]
        ground = np.array([0.925, 0.935, 0.945])
        empty = (v <= 0) | ((k == 0) if clear_first else False)
        image[empty] = ground
        streets = ~self.blocks
        image[streets] = image[streets] * 0.45 + 0.55
        image[~self.mask] = 1.0
        return image

    def draw(self, image, zones=(), numbers=0, line=1.0):
        """PNG of a painted map with zone outlines, zone numbers and a scale bar."""
        import matplotlib
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib import patheffects
        g = self.fine
        fig = Figure(figsize=(g.cols / 100.0, g.rows / 100.0), dpi=100)
        FigureCanvasAgg(fig)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        ax.imshow(image, interpolation='nearest', extent=(0, g.cols, g.rows, 0), aspect='auto')
        style = {model.PRIMARY: (NAVY, 3.0, '-'), model.SECONDARY: (NAVY, 1.5, '-'),
                 model.SPECIALISED: (TEAL, 1.6, (0, (4, 2.4)))}
        for z in zones:
            color, width, dash = style[z['kind']]
            for polygon in z['rings']:
                for ring in polygon:
                    p = np.vstack([ring, ring[:1]])
                    ax.plot((p[:, 0] - g.west) / g.cell, (g.north - p[:, 1]) / g.cell, color=color, linestyle=dash,
                            linewidth=width * line, solid_joinstyle='round')
        taken = []
        for z in list(zones)[:numbers]:
            ring = max((p[0] for p in z['rings']), key=len)
            x, y = (ring[:, 0].mean() - g.west) / g.cell, (g.north - ring[:, 1].mean()) / g.cell
            # A number that would touch an earlier one moves to the first free place around its zone.
            side = max(np.ptp(ring[:, 0]), np.ptp(ring[:, 1])) / 2 / g.cell + 14
            places = [(x, y)] + [(x + side * a, y + side * b) for a, b in (
                (1, 0), (-1, 0), (0, 1), (0, -1), (0.8, 0.8), (-0.8, 0.8), (0.8, -0.8), (-0.8, -0.8))]
            x, y = next((p for p in places if all(abs(p[0] - q[0]) > 30 or abs(p[1] - q[1]) > 22 for q in taken)),
                        (x, y))
            taken.append((x, y))
            ax.text(x, y, str(z['no']), color=NAVY, fontsize=15 if z['kind'] == model.PRIMARY else 11,
                    fontweight='bold', ha='center', va='center', family='DejaVu Sans',
                    path_effects=[patheffects.withStroke(linewidth=3.5, foreground='white')])
        self._scale(ax, patheffects)
        ax.set_xlim(0, g.cols)
        ax.set_ylim(g.rows, 0)
        out = io.BytesIO()
        fig.savefig(out, format='png', dpi=100)
        matplotlib.rcParams.update({})
        return base64.b64encode(out.getvalue()).decode('ascii')

    def _scale(self, ax, patheffects):
        g = self.fine
        room = g.cols * g.cell * 0.22
        length = next(v for v in (50000, 20000, 10000, 5000, 2000, 1000, 500, 200, 100, 50) if v <= room or v == 50)
        x0, y0, w = g.cols * 0.03, g.rows * 0.965, length / g.cell
        halo = [patheffects.withStroke(linewidth=5, foreground='white')]
        ax.plot([x0, x0 + w], [y0, y0], color=NAVY, linewidth=2.5, solid_capstyle='butt', path_effects=halo)
        text = '%g km' % (length / 1000.0) if length >= 1000 else '%d m' % length
        ax.text(x0, y0 - g.rows * 0.008, text, color=NAVY, fontsize=11, ha='left', va='bottom', family='DejaVu Sans',
                path_effects=halo)


# ---------------------------------------------------------------- buildings in 3D

class Scene(object):
    """Buildings with their height and use, for the 3D picture. The use -1 stands for buildings without jobs."""

    def __init__(self, shapes, height, use):
        self.shapes, self.height, self.use, self.x, self.y = shapes, height, use, shapes.x, shapes.y

    def draw(self, x, y, width, colors, pixels=1500):
        """Bird's-eye picture of the buildings around a point, `width` metres across. None where there are too few."""
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.collections import PolyCollection
        from matplotlib.figure import Figure
        turn, tilt, deep = np.radians(28), np.radians(38), 0.78
        cos, sin = np.cos(turn), np.sin(turn)
        dx, dy = np.asarray(self.x) - x, np.asarray(self.y) - y
        across, back = dx * cos - dy * sin, dx * sin + dy * cos
        near = np.flatnonzero((np.abs(across) < width * 0.53) & (np.abs(back) < width * 0.53 * deep))
        if len(near) < 5:
            return None
        light = np.array([-0.55, -0.83])                    # sun from the front left
        faces, paint, top = [], [], 0.0
        near = near[np.argsort(-back[near])]                # far buildings first
        part = self.shapes.select_many(near)
        rings = [[] for _ in near]
        for k in np.flatnonzero(part.ring_area >= 0).tolist():
            rings[part.owner[k]].append(part.xy[part.ring_start[k]:part.ring_start[k + 1]])
        for i, outlines in zip(near.tolist(), rings):
            base = np.array([int((colors[self.use[i]] if self.use[i] >= 0 else QUIET[0])[k:k + 2], 16) for k in (1, 3, 5)]) / 255.0
            rise = float(self.height[i]) * np.cos(tilt)
            for polygon in outlines:
                px, py = polygon[:, 0] - x, polygon[:, 1] - y
                u, v = px * cos - py * sin, (px * sin + py * cos)
                area = float((u * np.roll(v, -1) - np.roll(u, -1) * v).sum())
                if area < 0:
                    u, v = u[::-1], v[::-1]                 # corners run anticlockwise
                u2, v2 = np.roll(u, -1), np.roll(v, -1)
                length = np.hypot(u2 - u, v2 - v) + 1e-9
                facing = (u2 - u) / length                  # walls that look towards the viewer
                s0, s1 = v * np.sin(tilt), v2 * np.sin(tilt)
                walls = np.flatnonzero(facing > 0)
                for k in walls[np.argsort(-(v + v2)[walls])].tolist():
                    normal = np.array([(v2 - v)[k], -(u2 - u)[k]]) / length[k]
                    shade = 0.56 + 0.30 * max(float(normal.dot(light)), 0)
                    faces.append(((u[k], s0[k]), (u2[k], s1[k]), (u2[k], s1[k] + rise), (u[k], s0[k] + rise)))
                    paint.append(base * shade)
                faces.append(np.column_stack([u, v * np.sin(tilt) + rise]))
                paint.append(base * 0.72 + 0.28)
                top = max(top, float((v * np.sin(tilt)).max()) + rise)
        half = width / 2.0
        bottom, top = -half * deep * np.sin(tilt) * 1.02, max(top + width * 0.015, half * deep * np.sin(tilt))
        fig = Figure(figsize=(pixels / 100.0, pixels / 100.0 * (top - bottom) / width), dpi=100)
        FigureCanvasAgg(fig)
        fig.patch.set_facecolor('#EEF1F4')
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        paint = np.array(paint)
        ax.add_collection(PolyCollection(faces, facecolors=paint, edgecolors=paint * 0.86, linewidths=0.3))
        ax.set_xlim(-half, half)
        ax.set_ylim(bottom, top)
        out = io.BytesIO()
        fig.savefig(out, format='png', dpi=100, facecolor=fig.get_facecolor())
        return base64.b64encode(out.getvalue()).decode('ascii')


# ---------------------------------------------------------------- page

def _table(head, rows, numeric):
    """Table with number columns aligned to the end."""
    cls = lambda i: ' class="n"' if i in numeric else ''
    return '<div class="scroll"><table><thead><tr>%s</tr></thead><tbody>%s</tbody></table></div>' % (
        ''.join('<th%s>%s</th>' % (cls(i), h) for i, h in enumerate(head)),
        ''.join('<tr>%s</tr>' % ''.join('<td%s>%s</td>' % (cls(i), v) for i, v in enumerate(row)) for row in rows))


def _bar(value, top, text):
    return '<span class="share"><span class="bar"><i style="width:%.1f%%"></i></span><b>%s</b></span>' % (
        100.0 * value / top if top else 0, text)


def _legend(colors, labels, title=''):
    first = '<li><b>%s</b></li>' % title if title else ''
    return '<ul class="key">%s%s</ul>' % (first, ''.join('<li><i style="background:%s"></i>%s</li>' % p
                                                         for p in zip(colors, labels)))


def _zone_key():
    line = '<li><svg width="30" height="12" aria-hidden="true"><line x1="1" y1="6" x2="29" y2="6" stroke="%s" ' \
           'stroke-width="%s"%s/></svg>%s</li>'
    return '<ul class="key">%s</ul>' % ''.join(line % row for row in (
        (NAVY, 4, '', 'Primary zone'), (NAVY, 2, '', 'Secondary zone'),
        (TEAL, 2, ' stroke-dasharray="5 3"', 'Specialised zone')))


def _figure(alt, png, caption=''):
    return '<figure><img alt="%s" src="data:image/png;base64,%s">%s</figure>' % (
        html.escape(alt), png, '<figcaption>%s</figcaption>' % caption if caption else '')


def write(r, index, total_density, mask, grid, parcels, scene, path):
    """Write the report. `r` is the result of the run."""
    zones = r['zones']
    canvas = Canvas(grid, mask, mask & (index > 0), parcels, MAP_PIXELS)
    heat = canvas.draw(canvas.paint(total_density, DENSITY_BREAKS, DENSITY_COLORS, True), zones, LISTED)
    small = Canvas(grid, mask, mask & (index > 0), parcels, 1000)
    rank = small.draw(small.paint(index, INDEX_BREAKS, RAMP), zones, 0, 0.8)
    order = [j for j in np.argsort(-r['sector_jobs']) if r['sector_jobs'][j] > 0]
    page = _PAGE
    for key, value in {
            'HEAD': _head(r), 'CARDS': _cards(r, zones),
            'HEAT': _figure('Heat map of jobs with the zones', heat),
            'JOB_KEY': _legend(DENSITY_COLORS[1:], ['1-10', '10-25', '25-50', '50-100', '100-250', '250-500', '> 500'],
                               'Jobs per hectare'),
            'ZONE_KEY': _zone_key(), 'ZONES': _zones(zones), 'SCENE': _scene(r, zones, total_density, grid, scene, order),
            'USES': _uses(r, order), 'INDEX': _figure('Map of the pressure index', rank),
            'INDEX_KEY': _legend(RAMP, ['0-20', '20-40', '40-60', '60-80', '80-100'], 'Pressure index'),
            'BUILDINGS': _buildings(r), 'CHECK': _check(r), 'NAMES': _names(r), 'HOW': _how(r), 'LIMITS': _limits(r), 'TESTS': _tests(r),
            'SOURCES': _sources(r)}.items():
        page = page.replace('{{%s}}' % key, value)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(page)
    return path


def _head(r):
    return '<p class="soft">Layer: %s. Field: %s. %s.</p>' % (
        html.escape(r['landuse']), html.escape(r['field']), scan.date_text(r['date'].strftime('%Y-%m-%d')))


def _cards(r, zones):
    first = [z for z in zones if z['kind'] == model.PRIMARY]
    share = sum(z['jobs_share'] for z in first)
    land = sum(z['area_ha'] for z in first)
    note = 'made to fit the total you entered' if r['known_total'] else 'if every building is full. With the average ' \
        'space use of US buildings: about %s' % rounded(r['other_total'])
    cards = [
        (rounded(r['jobs']), 'jobs (estimate)', note),
        (format(r['all_buildings'], ','), 'buildings, each with its height',
         '%s of them have jobs' % format(r['buildings'], ',')),
        (percent(share), 'of all jobs are in the primary %s' % ('zone' if len(first) == 1 else 'zones'),
         '%d primary %s, %s hectares' % (len(first), 'zone' if len(first) == 1 else 'zones', format(int(round(land)), ','))),
        (percent(r['coverage']), 'of the land with jobs has buildings', 'no jobs are counted on the rest')]
    return ''.join('<div class="card"><strong>%s</strong><span>%s</span><small>%s</small></div>' % c for c in cards)


def _zones(zones):
    if not zones:
        return '<p>No place is busy enough and large enough to be a zone.</p>'
    top = max(z['jobs_share'] for z in zones)
    rows = [('<b>%d</b>' % z['no'], z['kind'], rounded(z['jobs']), _bar(z['jobs_share'], top, percent(z['jobs_share'], 1)),
             format(int(round(z['area_ha'])), ','), rounded(z['jobs'] / z['area_ha']),
             '%s <span class="soft">%s</span>' % (z['lead'].name, percent(z['lead_share'])), z['quality'])
            for z in zones[:LISTED]]
    more = '' if len(zones) <= LISTED else '<p class="soft">The first %d of %d zones. All of them are in the layer ' \
        'Functional pressure zones.</p>' % (LISTED, len(zones))
    return _table(['Zone', 'Kind', 'Jobs', 'Share of all jobs', 'Hectares', 'Jobs per hectare', 'Use with most jobs',
                   'Building data'], rows, {2, 4, 5}) + more


def _scene(r, zones, density, grid, scene, order):
    """3D picture of the busiest place in the first zone."""
    inside = density
    if zones:
        around = zones[0]['rings'][0][0]
        row, col, ok = grid.locate(around[:, 0], around[:, 1])
        box = np.zeros(density.shape, dtype=bool)
        box[max(row.min(), 0):row.max() + 1, max(col.min(), 0):col.max() + 1] = True
        inside = np.where(box, density, 0)
    y, x = np.unravel_index(int(inside.argmax()), inside.shape)
    width = 1500.0 if r['radius'] <= 400 else 2200.0
    colors = [s.color for s in r['sectors']]
    png = scene.draw(grid.west + (x + 0.5) * grid.cell, grid.north - (y + 0.5) * grid.cell, width, colors)
    if png is None:
        return ''
    shown = order[:8]
    return '<h2>The buildings in the busiest place</h2><p>Each building with its height and its use. The picture is %s km ' \
        'wide and looks to the north-west.</p>%s<div class="keys">%s</div>' % (
            '%.1f' % (width / 1000), _figure('3D picture of the buildings', png),
            _legend([colors[j] for j in shown] + [QUIET[0]], [r['sectors'][j].name for j in shown] + ['No jobs']))


def _uses(r, order):
    top = r['sector_jobs'].max() / r['jobs']
    rows = [('<span class="dot" style="background:%s"></span>%s' % (r['sectors'][j].color, r['sectors'][j].name),
             rounded(r['gfa'][j]), '%g' % r['sectors'][j].m2_per_job, rounded(r['sector_jobs'][j]),
             _bar(r['sector_jobs'][j] / r['jobs'], top, percent(r['sector_jobs'][j] / r['jobs'], 1))) for j in order]
    return _table(['Use', 'Floor area (m²)', 'Floor area for one job (m²)', 'Jobs', 'Share'], rows, {1, 2, 3})


def _buildings(r):
    """Where the outlines and the heights come from."""
    drawn = {'Building map': 'Outline from the building map, drawn by people',
             'Building map (drawn by AI)': 'Outline from the building map, drawn by a computer',
             'Building map and lot lines': 'Drawn by the tool from the building map and the lines of your land',
             'Satellite image and lot lines': 'Missing on the map: drawn from the satellite images and the lines of your land',
             'Satellite image': 'Missing on the map: drawn from the satellite images',
             'Your building layer': 'Your buildings layer'}
    total = float(sum(r['drawn_by'].values()))
    share = lambda counts, names: [(names.get(k, k), format(n, ','), _bar(n, max(counts.values()), percent(n / total, 1)))
                                   for k, n in counts.most_common()]
    lines = []
    if r['own']:
        lines.append('The buildings are those of your layer %s.' % html.escape(r['own']))
    elif r['release']:
        lines.append('The building map is of %s.' % scan.date_text(r['release'][:10]))
    else:
        lines.append('The building map could not be read in this run, so all buildings come from the satellite images. Small '
                     'buildings are missing, and buildings close together look like one.')
    if r['image']:
        lines.append('The newest satellite image is of %s.' % scan.date_text(r['image']))
    elif not r['own']:
        lines.append('The satellite images could not be read in this run.')
    if r['gone'] == 1:
        lines.append('One building of the map is not there any more, so the tool left it out.')
    elif r['gone']:
        lines.append('%s buildings of the map are not there any more, so the tool left them out.' % format(r['gone'], ','))
    for word, key in (('taller', 'grown'), ('lower', 'lower')):
        if r[key] == 1:
            lines.append('One is much %s now than on the map, so it has a new height.' % word)
        elif r[key]:
            lines.append('%s are much %s now than on the map, so they have a new height.' % (format(r[key], ','), word))
    one = r['unknown_parcels'] == 1
    left = '' if not r['unknown_parcels'] else '<p>%s (%.1f km²) %s no jobs in this result, because %s name is not known.</p>' % (
        'One piece of land' if one else '%s pieces of land' % format(r['unknown_parcels'], ','), r['unknown_km2'],
        'has' if one else 'have', 'its' if one else 'their')
    return '<p>%s</p>' % ' '.join(lines) + _table(['Where the outline comes from', 'Buildings', 'Share'],
                                                  share(r['drawn_by'], drawn), {1}) + _table(
        ['Where the height comes from', 'Buildings', 'Share'], share(r['height_from'], {
            'Building map: floors': 'Number of floors written on the building map',
            'Building map: height': 'Height written on the building map',
            'Satellite image': 'Measured by the tool in the newest satellite images',
            'Usual height for this use': 'Not found: the usual number of floors for this use',
            'Buildings around it': 'Not found: the usual height of the buildings around it'}), {1}) + (
        '<p class="soft">Building data of a zone is High when most of its jobs (60%) are in buildings with a written height or '
        'number of floors, and buildings stand on 80% of its job land. It is Low when most heights are only the usual ones, or '
        'buildings stand on less than half of the land. Otherwise it is Medium.</p>') + left


def _check(r):
    """Buildings on land that the layer calls empty: a sign that the layer is out of date there."""
    if not r['built']:
        return ''
    rows = []
    for b in r['built'][:8]:
        lon, lat = geo.utm_to_lonlat(np.array([b['x']]), np.array([b['y']]), r['epsg'])
        rows.append(('<bdi>%s</bdi>' % html.escape(b['name']), format(b['buildings'], ','), rounded(b['floor_area']),
                     '%d m high, at %.5f, %.5f' % (round(b['height']), lat[0], lon[0])))
    return '<h2>Worth checking in your layer</h2><p>Your layer calls this land empty or open, but large buildings stand on it. ' \
        'They have no jobs in this result. If your layer is out of date there, give the land its new use and run the tool ' \
        'again.</p>' + _table(['Name in your layer', 'Large buildings', 'Floor area (m²)', 'The largest one'], rows, {1, 2})


def _names(r):
    """How each name of the layer was read, folded so it does not slow the reading down."""
    uses = classify.load_uses()
    found = sorted(r['classes'].items(), key=lambda c: -c[1])
    rows = [('<bdi>%s</bdi>' % html.escape(name) if name else '(empty)', uses[code].name, format(n, ','))
            for (name, code), n in found[:80]]
    more = '' if len(found) <= 80 else '<p class="soft">The first 80 of %d names.</p>' % len(found)
    return '<details><summary>How each land use name was read</summary>%s%s</details>' % (
        _table(['Name in your layer', 'Read as', 'Pieces of land'], rows, {2}), more)


def _items(lines):
    return '<ul>%s</ul>' % ''.join('<li>%s</li>' % t for t in lines)


def _how(r):
    return '<ol>%s</ol>' % ''.join('<li>%s</li>' % t for t in (
        'It reads the land use names and finds which ones have jobs. Homes, open land and roads have none.',
        'It takes the buildings from your layer and looks only for missing heights.' if r['own'] else
        'It draws all buildings, with and without jobs. The newest building map, the lines of your land and the newest '
        'satellite images together give the outline.',
        'It finds the height of each building and turns it into floors.',
        'Each building takes the use of the land it stands on. Floor area = building area × floors with jobs.',
        'Jobs = floor area ÷ the floor area that one job needs in this use.',
        'The heat map shows the jobs per hectare around each place, within %g m.' % r['radius'],
        'The pressure index ranks each place from 0 to 100 for every use, then joins the ranks. Uses with more jobs count '
        'more. A place with many jobs of many uses gets a high index.',
        'The zones are the top %s of the index (%.0f and more). Pieces smaller than %g hectares are dropped.' % (
            percent(r['share']), r['threshold'], r['min_ha']),
        'A primary zone has at least %s of the jobs of the busiest zone. The others are secondary. A specialised zone has as '
        'many jobs per hectare, but mostly of one kind, such as a hospital area.' % percent(r['primary_share'])))


def _limits(r):
    return _items([
        'The jobs are an estimate from the buildings, not a count of workers. Use them to compare places. If you know the '
        'total number of jobs, enter it in Options.',
        'In tests against counted jobs in San Francisco and Washington, the estimate was about twice the count, but the '
        'busy places were the same.',
        'A new or changed building shows after the next clear satellite image or map update, not on the same day.',
        'Heights from satellite images are less exact than written ones, and very tall towers look lower than they are.',
        'Where your land has small lots, the outlines are most exact. On large pieces of land, small buildings that the map '
        'does not have can be missed.',
        'The zones are a result of this method. They are not an official border and do not measure traffic.',
        'Jobs outside your layer are not known, so places near its edge can look less busy than they are.'])


def _tests(r):
    name = {'base': lambda v: 'This run', 'share': lambda v: 'Top %s of the index' % percent(v),
            'radius': lambda v: 'Heat map within %d m' % v, 'weights': lambda v: 'Same weight for every use'}
    rows = [(name[t['case']](t['value']), str(t['zones']), format(int(round(t['area_ha'])), ','),
             percent(t['jobs_share']), percent(t['overlap'])) for t in r['sensitivity']]
    return '<details><summary>What if the settings were different?</summary><p>Each row changes one setting.</p>%s' \
        '</details>' % _table(['Setting', 'Zones', 'Hectares', 'Jobs inside', 'Same area as this run'], rows, {1, 2, 3, 4})


def _sources(r):
    lines = ['Building map: Overture Maps, release %s. %s.' % (r['release'], overture.ATTRIBUTION)] if r['release'] else []
    if r['second']:
        lines.append('Second building map: %s.' % more.ATTRIBUTION)
    if r['image']:
        lines.append('Satellite images: %s. Dates: %s.' % (sentinel.ATTRIBUTION, ', '.join(r['images'])))
    lines.append('Floor area for one job: Employment Density Guide, 3rd edition, Homes and Communities Agency, 2015. For '
                 'education, health, worship, community and other uses: Commercial Buildings Energy Consumption Survey 2018, '
                 'US Energy Information Administration.')
    lines.append('Coordinates: %s (EPSG:%d). Tool version %s.' % (r['crs'], r['epsg'], r['version']))
    return _items(lines)


_PAGE = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Functional pressure report</title>
<style>
:root{--ink:#0B1F3A;--soft:#5C6879;--line:#DDE2E8;--gold:#C9A227;--fill:#2C5C94;--wash:#F5F7F9}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#fff;font:16px/1.6 "Segoe UI",Tahoma,Arial,sans-serif}
header{border-bottom:3px solid var(--gold)}
header>div,main{max-width:1120px;margin:0 auto;padding:0 24px}
header>div{padding-block:28px 18px}
h1{font-size:30px;line-height:1.25;margin:0 0 4px;font-weight:600}
h2{font-size:21px;line-height:1.35;margin:44px 0 6px;font-weight:600}
p{margin:0 0 12px;max-width:78ch}
header p{margin:0}
.soft{color:var(--soft)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:0;margin-top:26px;
border-block:1px solid var(--line)}
.card{padding:16px 18px;border-inline-start:1px solid var(--line)}
.card:first-child{border-inline-start:0;padding-inline-start:0}
.card strong{display:block;font-size:32px;line-height:1.2;font-weight:600}
.card span{display:inline}
.card small{display:block;color:var(--soft);font-size:14px;line-height:1.5;margin-top:4px}
figure{margin:14px 0 0}
img{display:block;width:100%;height:auto;border:1px solid var(--line)}
figcaption{font-size:15px;margin-top:6px}
.keys{display:flex;flex-wrap:wrap;gap:6px 34px;margin-top:10px;font-size:14px}
.key{display:flex;flex-wrap:wrap;gap:4px 14px;list-style:none;margin:0;padding:0;max-width:none}
.key li{display:flex;align-items:center;gap:6px}
.key i{width:22px;height:12px;border:1px solid rgba(11,31,58,.25)}
.dot{display:inline-block;width:11px;height:11px;border-radius:2px;margin-inline-end:8px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:15px;margin-top:8px}
th{text-align:start;font-weight:600;border-bottom:2px solid var(--ink);padding:8px 14px;vertical-align:bottom}
td{border-bottom:1px solid var(--line);padding:8px 14px;vertical-align:top}
th:first-child,td:first-child{padding-inline-start:0}
th:last-child,td:last-child{padding-inline-end:0}
.n{text-align:end;font-variant-numeric:tabular-nums}
.share{white-space:nowrap}
.bar{display:inline-block;width:90px;height:9px;margin-inline-end:8px;vertical-align:middle;background:var(--wash)}
.bar i{display:block;height:100%;background:var(--fill);border-start-end-radius:4px;border-end-end-radius:4px}
td b{font-weight:600;font-variant-numeric:tabular-nums}
ul,ol{margin:8px 0 0;padding-inline-start:20px;max-width:86ch}
li{margin-bottom:6px}
.key li{margin:0}
details{margin-top:14px}
summary{cursor:pointer;font-weight:600}
main{padding-bottom:60px}
@media print{details{display:none}h2{break-after:avoid}figure,table{break-inside:avoid}}
</style>
</head>
<body>
<header><div><h1>Functional pressure report</h1>{{HEAD}}</div></header>
<main>
<div class="cards">{{CARDS}}</div>

<h2>Job heat map and pressure zones</h2>
<p>Darker places have more jobs per hectare. The lines are the functional pressure zones. The numbers are the zone numbers in
the table below.</p>
{{HEAT}}
<div class="keys">{{JOB_KEY}}{{ZONE_KEY}}</div>

<h2>The zones</h2>
{{ZONES}}

{{SCENE}}

<h2>Jobs by use</h2>
{{USES}}

<h2>Why these places are zones</h2>
<p>The pressure index is high where many jobs of many uses come together. The zones follow the darkest places.</p>
{{INDEX}}
<div class="keys">{{INDEX_KEY}}{{ZONE_KEY}}</div>

<h2>The buildings</h2>
{{BUILDINGS}}
{{CHECK}}
{{NAMES}}

<h2>How it works</h2>
{{HOW}}

<h2>What to keep in mind</h2>
{{LIMITS}}
{{TESTS}}

<h2>Sources</h2>
{{SOURCES}}
</main>
</body>
</html>
'''
