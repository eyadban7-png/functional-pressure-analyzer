"""Runs the analysis in ArcGIS Pro: finds the buildings and their heights, counts jobs, maps the pressure and saves it all."""
import datetime
import json
import os
import time
import traceback
import warnings
from collections import Counter, OrderedDict

import arcpy
import numpy as np

from . import __version__, city, classify, draw, gis, inputs, layers, model, net, report, sentinel, windows
from .shapes import rings_to_wkb

STEPS = (5, 13, 40, 18, 7, 6, 11)           # share of the progress bar for each step
# Where the height of a building comes from: text in the results, quality.
FLOOR_SOURCE = {
    model.FLOORS_RECORDED: ('Building map: floors', 'High'),
    model.FLOORS_FROM_HEIGHT: ('Building map: height', 'High'),
    model.FLOORS_FROM_SATELLITE: ('Satellite image', 'Medium'),
    model.FLOORS_DEFAULT: ('Usual height for this use', 'Low'),
}
OWN, NEARBY = 'Your buildings layer', 'Buildings around it'
# What a building is used for when it has no jobs
NO_JOBS, NOT_KNOWN, OUTSIDE = 'Homes and others without jobs', 'Use not known', 'Not in your layer'
# Environment settings of the open project that would clip, move or reproject the intermediate layers.
NEUTRAL = {'extent': None, 'mask': None, 'snapRaster': None, 'cellSize': None, 'outputCoordinateSystem': None,
           'geographicTransformations': None, 'XYResolution': None, 'XYTolerance': None, 'XYDomain': None,
           'outputZFlag': 'Disabled', 'outputMFlag': 'Disabled', 'addOutputsToMap': False, 'overwriteOutput': True}

# Fields of the results: name, type, alias, text length, decimals shown in pop-ups.
BUILDING_FIELDS = (
    ('USE', 'TEXT', 'Use', 60, None), ('LAND_USE', 'TEXT', 'Name in your layer', 255, None),
    ('HEIGHT_M', 'DOUBLE', 'Height (m)', None, 1), ('FLOORS', 'DOUBLE', 'Floors', None, 0),
    ('JOBS', 'DOUBLE', 'Jobs (estimate)', None, 0), ('AREA_M2', 'DOUBLE', 'Building area (m2)', None, 0),
    ('FLOOR_M2', 'DOUBLE', 'Floor area with jobs (m2)', None, 0),
    ('HEIGHT_FROM', 'TEXT', 'Height comes from', 40, None), ('SHAPE_FROM', 'TEXT', 'Outline comes from', 40, None),
    ('QUALITY', 'TEXT', 'Height quality', 10, None), ('BUILDING_ID', 'TEXT', 'Building id', 50, None))
LANDUSE_FIELDS = (
    ('LAND_USE', 'TEXT', 'Name in your layer', 255, None), ('READ_AS', 'TEXT', 'Read as', 60, None),
    ('STATUS', 'TEXT', 'Status', 40, None), ('AREA_M2', 'DOUBLE', 'Land area (m2)', None, 0),
    ('BUILDINGS', 'LONG', 'Buildings', None, 0), ('FLOOR_M2', 'DOUBLE', 'Floor area with jobs (m2)', None, 0),
    ('JOBS', 'DOUBLE', 'Jobs (estimate)', None, 0), ('JOBS_HA', 'DOUBLE', 'Jobs per hectare', None, 0),
    ('SOURCE_OID', 'LONG', 'Id in your layer', None, 0))
ZONE_FIELDS = (
    ('ZONE_NO', 'LONG', 'Zone', None, 0), ('ZONE_CLASS', 'TEXT', 'Kind of zone', 15, None),
    ('JOBS', 'DOUBLE', 'Jobs (estimate)', None, 0), ('JOBS_PCT', 'DOUBLE', 'Share of all jobs (%)', None, 1),
    ('AREA_HA', 'DOUBLE', 'Area (hectares)', None, 0), ('JOBS_HA', 'DOUBLE', 'Jobs per hectare', None, 0),
    ('MAIN_USE', 'TEXT', 'Use with most jobs', 60, None), ('MAIN_PCT', 'DOUBLE', 'Share of that use (%)', None, 0),
    ('USES', 'LONG', 'Uses with more than 5% of the jobs', None, 0), ('MIX', 'DOUBLE', 'Mix of uses (0 to 1)', None, 2),
    ('COVER_PCT', 'DOUBLE', 'Job land with buildings (%)', None, 0),
    ('RECORD_PCT', 'DOUBLE', 'Jobs in buildings with a recorded height (%)', None, 0),
    ('QUALITY', 'TEXT', 'Data quality', 10, None), ('LABEL', 'TEXT', 'Label', 60, None))


class Settings(object):
    """Everything one run needs. Only the first four have no default; the form offers the ones that matter.

    `buildings` is a layer of buildings that the user has. Without it the tool draws them.
    """

    def __init__(self, landuse, class_field, uses, folder, radius=None, cell=None, share=0.10, min_area_ha=None,
                 primary_share=0.5, specialised=True, sectors=None, densities=classify.HCA, known_jobs=None,
                 known_total=None, occupancy=1.0, equal_weights=False, images=True, buildings=None, height_field=None,
                 height_unit=inputs.METRES):
        self.landuse, self.class_field, self.uses, self.folder = landuse, class_field, uses, folder
        self.radius, self.cell, self.share, self.min_area_ha = radius, cell, share, min_area_ha
        self.primary_share, self.specialised = primary_share, specialised
        self.densities = densities
        self.sectors = sectors or classify.load_sectors(densities)
        self.known_jobs, self.known_total = known_jobs or {}, known_total
        self.occupancy, self.equal_weights, self.images = occupancy, equal_weights, images
        self.buildings, self.height_field, self.height_unit = buildings, height_field, height_unit


# ---------------------------------------------------------------- the run

def run(s, say, step):
    """Run the analysis. `say(text)` reports a line, `step(n, text)` starts step n and returns a progress call."""
    started, made = time.time(), []
    try:
        # A harmless notice from a Python library would make ArcGIS Pro report the whole run as failed.
        with windows.full_speed(), arcpy.EnvManager(**NEUTRAL), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = _run(s, say, step, made)
        result['seconds'] = time.time() - started
        return result
    except BaseException as fault:
        traceback.clear_frames(fault.__traceback__)         # a cursor that is still in there keeps the results locked
        for folder in made:                                 # unfinished results would look like finished ones
            gis.remove(folder, 'Results.gdb')
        raise
    finally:
        sentinel.forget()
        net.close()


def _run(s, say, step, made):
    uses = list(classify.load_uses().values())
    codes = [u.code for u in uses]
    sectors = list(s.sectors.values())

    # 1. Land use
    progress = step(1, 'Reading the land use')
    sr, transform = inputs.working_crs(s.landuse)
    oid, text, use, parcels = inputs.read_landuse(s.landuse, s.class_field, s.uses, sr, transform, progress)
    keep, times = model.once(use, parcels.area, parcels.x, parcels.y)
    if not keep.all():
        say('%s of others, so left out.' % city.number((~keep).sum(), 'piece of land is a copy', 'pieces of land are copies'))
        text = [v for v, k in zip(text, keep) if k]
        oid, use, times, parcels = oid[keep], use[keep], times[keep], parcels.select(keep)
    has_jobs = np.array([bool(u.parts) for u in uses])[use]
    if not has_jobs.any():
        raise inputs.ToolError('No land use with jobs was found. Choose another field, or open Options and set "Read as".')
    unknown = use == codes.index('UNKNOWN')
    say('%s pieces of land read. %s of them have jobs.' % (format(len(use), ','), format(int(has_jobs.sum()), ',')))
    if unknown.any():
        names = ', '.join(n or '(empty)' for n, _ in Counter(np.array(text, dtype=object)[unknown]).most_common(5))
        say('%s no jobs in this result, because the name is not known: %s.' % (
            city.number(unknown.sum(), 'piece has', 'pieces have'), names))
    absent = sorted(set(s.uses) - set(text) - {''})
    if absent:
        say('Names in the table but not in the layer, so not used: %s.' % ', '.join(absent[:8]))

    # 2. to 4. All buildings of the area, with or without jobs
    with gis.Workbench(sr) as bench:
        town = _buildings(s, parcels, text, use == codes.index('NONE'), bench, say, step)

        # 5. Use, floors and jobs
        progress = step(5, 'Finding the use and the jobs of every building')
        p, b, piece = bench.overlay(parcels, town.shapes)
    progress(0.6)
    land = parcels.select(has_jobs)
    working = has_jobs[p] & ~town.empty[b]
    if not working.any():
        raise inputs.ToolError('No building stands on land with jobs. Check the coordinate system of the layer.')
    edge = town.shapes.edge()
    jobs = _jobs(s, uses, use, times, town, edge, p[working], b[working], piece.select(working))
    order = list(s.sectors)
    jobs.count, factor = model.calibrate(jobs.count, {order.index(c): n for c, n in s.known_jobs.items()}, s.known_total)
    per_piece = jobs.count.sum(axis=1)
    if per_piece.sum() <= 0:
        raise inputs.ToolError('The estimate is zero jobs. Open Options and check "How each land use is read".')
    table = _table_of_buildings(s, uses, use, text, town, p, b, piece.area, jobs)
    with_jobs = table['jobs'] > 0
    say('About %s jobs in %s buildings. The other %s buildings have no jobs.' % (
        report.rounded(per_piece.sum()), format(int(with_jobs.sum()), ','), format(int((~with_jobs).sum()), ',')))

    # 6. Density, index and zones
    step(6, 'Making the heat map and the pressure zones')
    boxes = land.boxes()
    radius = float(s.radius or model.choose_radius(parcels.area.sum() / 1e6))
    x0, y0 = boxes[:, :2].min(axis=0)
    x1, y1 = boxes[:, 2:].max(axis=0)
    cell = float(s.cell or model.choose_cell(radius, x1 - x0, y1 - y0))
    grid = model.Grid.around(x0 - radius, y0 - radius, x1 + radius, y1 + radius, cell)
    mask = model.study_mask(grid.cover(parcels.xy, parcels.ring_start, parcels.owner), grid)
    row, col, who = _spread(grid, jobs.pieces)
    cells = model.job_grid(grid, row, col, jobs.count[who[0]] * who[1][:, None])
    mask |= cells.sum(axis=0) > 0
    density = model.job_density(cells, grid, radius)
    total_density = density.sum(axis=0)
    share_of_jobs = jobs.count.sum(axis=0) / jobs.count.sum()
    weights = (share_of_jobs > 0).astype(float) if s.equal_weights else share_of_jobs
    index = model.pressure_index(density, mask, weights)
    min_ha = s.min_area_ha if s.min_area_ha is not None else float(round(np.pi * (radius / 100.0) ** 2 / 8))
    min_cells = max(int(round(min_ha / grid.cell_ha)), 1)
    zones = model.find_zones(index, total_density, cells, mask, grid.cell_ha, s.share, min_cells, s.primary_share,
                             s.specialised)
    if not len(zones):
        say('No place is busy enough and large enough to be a zone.')
    tests = model.sensitivity(cells, grid, mask, weights, radius, s.share, min_cells, s.primary_share,
                              s.specialised, zones)

    # 7. Results
    progress = step(7, 'Saving the results')
    folder = _new_folder(os.path.join(s.folder, 'FunctionalPressure_' +
                                      datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S')))
    made.append(folder)
    os.mkdir(os.path.join(folder, 'Rasters'))
    gdb = arcpy.management.CreateFileGDB(folder, 'Results.gdb')[0]
    out = OrderedDict()
    out['buildings'] = _write_buildings(gdb, sr, town, table, lambda v: progress(0.5 * v))
    progress(0.5)
    out['landuse'] = _write_landuse(gdb, sr, uses, oid, text, use, parcels, jobs)
    progress(0.6)
    out['density'] = _write_raster(folder, 'Job_Heat_Map', total_density, mask, grid, sr)
    out['index'] = _write_raster(folder, 'Pressure_Index', index, mask & (index > 0), grid, sr)
    out['sector_density'] = OrderedDict(
        (x.code, _write_raster(folder, 'Jobs_' + x.code.title(), density[j], mask, grid, sr))
        for j, x in enumerate(sectors) if share_of_jobs[j] > 0)
    progress(0.7)
    built = np.zeros(parcels.n, dtype=bool)
    built[jobs.p] = True
    built = built[has_jobs]
    piece_zone = zones.label[grid.locate(jobs.pieces.x, jobs.pieces.y)[:2]]
    has_land = grid.cover(land.xy, land.ring_start, land.owner)
    with_building = land.select(built)
    has_building = grid.cover(with_building.xy, with_building.ring_start, with_building.owner)
    rows = _zone_rows(zones, sectors, grid, per_piece, jobs.source, piece_zone, has_land, has_building)
    out['zones'], rows = _write_zones(gdb, sr, zones, rows, grid)
    out['borders'] = _write_borders(gdb, sr, rows)
    drawn_by = Counter(draw.NAMES[k] for k in town.source.tolist())
    result = {
        'version': __version__, 'date': datetime.datetime.now(), 'folder': folder, 'gdb': gdb, 'layers': out,
        'fields': {'buildings': BUILDING_FIELDS, 'landuse': LANDUSE_FIELDS, 'zones': ZONE_FIELDS},
        'extent': [float(v) for v in (x0, y0, x1, y1)], 'crs': sr.name.replace('_', ' '), 'epsg': sr.factoryCode, 'transform': transform,
        'landuse': arcpy.Describe(s.landuse).name, 'field': s.class_field, 'release': town.release, 'second': town.second,
        'own': arcpy.Describe(s.buildings).name if s.buildings else None,
        'image': town.survey.newest if town.survey else None, 'images': sorted(town.survey.days) if town.survey else [],
        'drawn_by': drawn_by, 'gone': town.gone, 'grown': town.grown, 'lower': town.lower,
        'parcels': len(use), 'job_parcels': int(has_jobs.sum()),
        'unknown_parcels': int(unknown.sum()), 'unknown_km2': parcels.area[unknown].sum() / 1e6,
        'buildings': int(with_jobs.sum()), 'all_buildings': town.shapes.n, 'jobs': per_piece.sum(),
        'gfa': jobs.floor_area.sum(axis=0), 'sector_jobs': jobs.count.sum(axis=0),
        'sectors': sectors, 'factor': factor, 'weights': np.asarray(weights) / np.sum(weights),
        'coverage': float(land.area[built].sum() / land.area.sum()), 'radius': radius, 'cell': cell,
        'share': s.share, 'threshold': zones.threshold, 'min_ha': min_ha, 'primary_share': s.primary_share,
        'densities': s.densities, 'other_total': jobs.other_total, 'occupancy': s.occupancy,
        'known_total': s.known_total, 'known_jobs': s.known_jobs,
        'floor_source': {k: float(per_piece[jobs.source == k].sum() / per_piece.sum()) for k in FLOOR_SOURCE},
        'height_from': Counter(table['height_from']),
        'zones': rows, 'sensitivity': tests, 'positive_km2': (mask & (index > 0)).sum() * grid.cell_ha / 100.0,
        'classes': Counter((t, uses[u].code) for t, u in zip(text, use.tolist())),
        'uses': [x.name for x in sectors] + [NO_JOBS, NOT_KNOWN, OUTSIDE], 'built': _on_open_land(text, town, table),
    }
    _write_tables(gdb, result)
    progress(0.8)
    result['layer_file'] = layers.write(result, os.path.join(folder, 'Functional Pressure.lyrx'))
    result['scene_file'] = layers.write_scene(result, os.path.join(folder, 'City in 3D.mapx'))
    scene = report.Scene(town.shapes, table['height'], np.where(with_jobs, table['sector'], -1))
    result['report'] = report.write(result, index, total_density, mask, grid, parcels, scene,
                                    os.path.join(folder, 'Report.html'))
    return result


def _buildings(s, parcels, text, no_jobs, bench, say, step):
    """All buildings of the area with their heights: from the layer of the user, or drawn by the tool."""
    epsg = bench.sr.factoryCode
    area = city.Area(parcels)
    group = model.equal_rows(parcels.area, parcels.x, parcels.y)            # land of two uses is one place
    first = np.unique(group, return_index=True)[1]
    lots = parcels.select(np.isin(np.arange(parcels.n), first))
    if s.buildings:
        progress = step(2, 'Reading your buildings')
        oid, shapes, height, floors = inputs.read_buildings(s.buildings, s.height_field, s.height_unit, bench.sr, progress)
        shapes = bench.mended(shapes)
        near = area.holds(shapes)
        around = area.around(shapes.select(near)) if near.any() else None
        near = (near if around is None else area.grow(shapes, around)) & (shapes.area > 0)
        if not near.any():
            raise inputs.ToolError('Your buildings and your land use are not in the same place. Check the coordinate systems.')
        shapes, height, floors = shapes.select(near), height[near], floors[near]
        floors, part = city.towers(height, floors, np.full(shapes.n, np.nan), shapes.area)
        town = city.City(shapes, [str(i) for i, k in zip(oid, near) if k], np.full(shapes.n, draw.OWN, np.int8), height, floors, part)
        lost = int((~np.isfinite(town.recorded())).sum())
        say('%s read from your layer.%s' % (
            city.number(town.shapes.n, 'building', 'buildings'),
            ' All have a height.' if not lost else ' %s no height, so the tool looks for it.' % city.number(lost, 'has', 'have')))
        progress = step(3, 'Looking at the newest satellite images')
        survey = city.look(lots, town, epsg, False, say, progress) if s.images and lost > city.FEW * town.shapes.n else None
        progress = step(4, 'Measuring heights')
        if survey:
            town.survey, town.seen = survey, survey.measure(town.shapes, progress)
        return town
    maps = city.read_map(area, epsg, s.images, bench, say, step(2, 'Reading the building map'))
    progress = step(3, 'Looking at the newest satellite images')
    survey = city.look(lots, maps, epsg, maps is None, say, progress) if s.images else None
    progress = step(4, 'Drawing every building and measuring its height')
    kind = {t: classify.is_open(t) for t in {t for t, k in zip(text, no_jobs.tolist()) if k}}
    open_land = np.ones(int(group.max()) + 1, dtype=bool)
    np.logical_and.at(open_land, group, np.array([kind.get(t, False) for t in text]))       # open for all of its uses
    town = city.drawn(lots, open_land[group[np.isin(np.arange(parcels.n), first)]], maps, survey, bench, epsg, say,
                      lambda v: progress(0.95 * v))
    city.measured(town, survey, say)
    return town


class _Jobs(object):
    """Jobs of the pieces of buildings that stand on land with jobs, one column for every sector."""


def _jobs(s, uses, use, times, town, edge, p, b, piece):
    """Floor area and jobs of every building on every piece of land."""
    out = _Jobs()
    size = town.shapes.area
    area, keep, entire = model.counted_area(b, piece.area, piece.edge(), piece.x, piece.y, times[p], size, edge)
    out.p, out.b, area = p[keep], b[keep], area[keep]
    # A building that counts in full is spread over its whole outline, not cut at the edge of the land.
    whole = np.flatnonzero(entire[keep])
    out.pieces = piece.select(keep).replaced(whole, town.shapes.select_many(out.b[whole]))
    seen = town.seen.height if town.seen else np.full(town.shapes.n, np.nan)
    piece_use, b = use[out.p], out.b
    out.floors, out.source = model.estimate_floors(piece_use, uses, s.sectors, town.mean_floors()[b],
                                                   (town.height * town.part)[b], seen[b])
    out.floor_area, out.count = model.estimate_jobs(piece_use, uses, s.sectors, area, out.floors, s.occupancy, size[b])
    other = classify.load_sectors(classify.HCA if s.densities == classify.SURVEY else classify.SURVEY)
    out.other_total = float(model.estimate_jobs(piece_use, uses, other, area, out.floors, s.occupancy, size[b])[1].sum())
    return out


def _table_of_buildings(s, uses, use, text, town, p, b, area, jobs):
    """One value for every building: its use, height, floors and jobs."""
    n = town.shapes.n
    total, by = jobs.count.sum(axis=1), np.zeros((n, jobs.count.shape[1]))
    np.add.at(by, jobs.b, jobs.count)
    # The land that a building belongs to: where most of its jobs are, or else where most of it stands
    home = np.full(n, -1)
    order = np.argsort(area, kind='stable')
    home[b[order]] = p[order]
    order = np.argsort(total, kind='stable')
    order = order[total[order] > 0]
    home[jobs.b[order]] = jobs.p[order]
    count = by.sum(axis=1)
    sector = by.argmax(axis=1)
    on = home >= 0
    codes = [u.code for u in uses]
    home_use = np.where(on, use[home], codes.index('NONE'))
    home_use = np.where((count > 0) | (home_use == codes.index('UNKNOWN')), home_use, codes.index('NONE'))
    seen = town.seen.height if town.seen else np.full(n, np.nan)
    floors, source = model.estimate_floors(home_use, uses, s.sectors, town.mean_floors(), town.height * town.part, seen)
    storey = np.array([s.sectors[u.parts[-1][0]].floor_height if u.parts else model.USUAL_FLOOR for u in uses])[home_use]
    satellite = source == model.FLOORS_FROM_SATELLITE
    floors = np.where(town.floors > 0, town.floors, np.where(satellite, floors, np.maximum(np.floor(floors / town.part + 0.5), 1)))
    height = np.where(town.height > 0, town.height, np.where(satellite, seen, floors * storey))
    around = (source == model.FLOORS_DEFAULT) & (count <= 0)                # homes: as high as the buildings next to them
    if around.any():
        height[around] = np.nan_to_num(city.nearby(town, np.where(around, np.nan, height))[around], nan=model.USUAL_FLOOR)
        floors[around] = np.maximum(np.floor(height[around] / model.USUAL_FLOOR), 1)
    names = [x.name for x in s.sectors.values()]
    own = town.source == draw.OWN
    recorded = np.isin(source, (model.FLOORS_RECORDED, model.FLOORS_FROM_HEIGHT))
    return {
        'home': home, 'jobs': count, 'sector': sector, 'height': height, 'floors': floors,
        'use': [names[k] if c > 0 else OUTSIDE if not o else NOT_KNOWN if u == codes.index('UNKNOWN') else NO_JOBS
                for k, c, o, u in zip(sector.tolist(), count.tolist(), on.tolist(), home_use.tolist())],
        'land_use': [text[h] if h >= 0 else '' for h in home.tolist()],
        'floor_area': np.bincount(jobs.b, weights=jobs.floor_area.sum(axis=1), minlength=n),
        'height_from': [OWN if o and r else NEARBY if a else FLOOR_SOURCE[k][0] for o, r, a, k in zip(
            own.tolist(), recorded.tolist(), around.tolist(), source.tolist())],
        'quality': [FLOOR_SOURCE[k][1] for k in source.tolist()]}


def _on_open_land(text, town, table):
    """Large buildings on land that the layer calls empty or open: the layer may be out of date there. One record per name."""
    floor_area = town.shapes.area * table['floors'] * town.part
    large = (table['home'] >= 0) & (table['jobs'] <= 0) & ~town.empty & (town.shapes.area >= 200) & (floor_area >= 500)
    of = np.array([text[h] if ok else '' for h, ok in zip(table['home'].tolist(), large.tolist())], dtype=object)
    rows = []
    for name in {v for v in of.tolist() if v}:
        if classify.guess_use(name) == 'NONE' and classify.is_open(name):
            mine = np.flatnonzero(of == name)
            top = mine[floor_area[mine].argmax()]
            rows.append({'name': name, 'buildings': len(mine), 'floor_area': float(floor_area[mine].sum()),
                         'height': float(table['height'][top]), 'x': float(town.shapes.x[top]), 'y': float(town.shapes.y[top])})
    return sorted(rows, key=lambda r: -r['floor_area'])


def _spread(grid, pieces):
    """Cell of every building piece. Footprints larger than four cells are spread over the cells they cover."""
    row, col, _ = grid.locate(pieces.x, pieces.y)
    who, part = np.arange(pieces.n), np.ones(pieces.n)
    big = pieces.area > 4 * grid.cell ** 2
    if big.any():
        index = np.flatnonzero(big)
        chosen = pieces.select(big)
        o, r, c0, c1 = grid.spans(chosen.xy, chosen.ring_start, chosen.owner)
        n = c1 - c0
        size = np.bincount(o, weights=n, minlength=len(index))
        small = ~big
        small[index[size == 0]] = True
        o, r, c = np.repeat(o, n), np.repeat(r, n), np.repeat(c0 - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
        row, col = np.r_[row[small], r], np.r_[col[small], c]
        who, part = np.r_[who[small], index[o]], np.r_[part[small], 1.0 / size[o]]
    return row, col, (who, part)


# ---------------------------------------------------------------- writing

def _new_folder(path):
    """Create the folder. Two runs that end in the same second get different names."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for n in range(1, 100):
        name = path if n == 1 else '%s_%d' % (path, n)
        try:
            os.mkdir(name)
            return name
        except FileExistsError:
            pass
    raise inputs.ToolError('No new folder could be made in ' + os.path.dirname(path))


def make_features(gdb, name, fields, sr, shape='Polygon'):
    """Create an empty feature class with these fields in the geodatabase and return its path.

    Saving a schema once takes half the time of Create Feature Class followed by Add Fields.
    """
    kind = {'TEXT': 'esriFieldTypeString', 'LONG': 'esriFieldTypeInteger', 'DOUBLE': 'esriFieldTypeDouble'}
    schema = [{'name': 'OBJECTID', 'type': 'esriFieldTypeOID', 'alias': 'OBJECTID'}]
    for field, form, alias, length in (f[:4] for f in fields):
        schema.append(dict({'name': field, 'type': kind[form], 'alias': alias}, **({'length': length} if length else {})))
    path = os.path.join(gdb, name)
    arcpy.FeatureSet(json.dumps({'geometryType': 'esriGeometry' + shape, 'spatialReference': {'wkid': sr.factoryCode},
                                 'fields': schema, 'features': []})).save(path)
    return path


def _write_buildings(gdb, sr, town, t, progress):
    """All buildings of the area, one row each."""
    path = make_features(gdb, 'Buildings', BUILDING_FIELDS, sr)
    n = float(town.shapes.n)
    columns = [t['use'], [v[:255] for v in t['land_use']], np.round(t['height'], 1).tolist(), np.round(t['floors'], 1).tolist(),
               t['jobs'].tolist(), np.round(town.shapes.area, 1).tolist(), t['floor_area'].tolist(), t['height_from'],
               [draw.NAMES[k] for k in town.source.tolist()], t['quality'], [i[:50] for i in town.id]]
    with arcpy.da.InsertCursor(path, ['SHAPE@WKB'] + [f[0] for f in BUILDING_FIELDS]) as rows:
        for i, row in enumerate(zip(town.shapes.to_wkb(), *columns)):
            rows.insertRow(row)
            if i % 20000 == 0:
                progress(i / n)
    return path


def _write_landuse(gdb, sr, uses, oid, text, use, parcels, jobs):
    """Parcels with jobs and parcels with an unknown name. A parcel without a building has no estimate, not zero."""
    path = make_features(gdb, 'Land_Use_Jobs', LANDUSE_FIELDS, sr)
    count = lambda w=None: np.bincount(jobs.p, weights=w, minlength=len(use))
    n, total, floor_area = count(), count(jobs.count.sum(axis=1)), count(jobs.floor_area.sum(axis=1))
    unknown = use == [u.code for u in uses].index('UNKNOWN')
    shown = np.flatnonzero(unknown | np.array([bool(u.parts) for u in uses])[use]).tolist()
    shapes, area = parcels.to_wkb(), parcels.area
    with arcpy.da.InsertCursor(path, ['SHAPE@WKB'] + [f[0] for f in LANDUSE_FIELDS]) as rows:
        for q in shown:
            if unknown[q]:
                tail = ('Name not known', area[q], None, None, None, None)
            elif not n[q]:
                tail = ('No building found', area[q], 0, None, None, None)
            else:
                tail = ('Counted', area[q], int(n[q]), floor_area[q], total[q], total[q] / area[q] * 1e4)
            rows.insertRow((shapes[q], text[q][:255], uses[use[q]].name) + tail + (int(oid[q]),))
    return path


def _write_raster(folder, name, values, valid, grid, sr):
    data = np.where(valid, values, -1).astype(np.float32)
    corner = arcpy.Point(grid.west, grid.north - grid.rows * grid.cell)
    path = os.path.join(folder, 'Rasters', name + '.tif')
    with arcpy.EnvManager(outputCoordinateSystem=sr, compression='LZW', pyramid='NONE'):
        arcpy.NumPyArrayToRaster(data, corner, grid.cell, grid.cell, -1).save(path)
    return path


def _zone_rows(zones, sectors, grid, per_piece, source, piece_zone, has_land, has_building):
    """One record per zone, before its outline is drawn."""
    n = len(zones)
    recorded = np.isin(source, (model.FLOORS_RECORDED, model.FLOORS_FROM_HEIGHT))
    not_default = source != model.FLOORS_DEFAULT
    count = lambda w, z: np.bincount(z, weights=w, minlength=n + 1)[1:]
    jobs = count(per_piece, piece_zone)
    with np.errstate(divide='ignore', invalid='ignore'):
        by_record = count(per_piece * recorded, piece_zone) / jobs
        by_any = count(per_piece * not_default, piece_zone) / jobs
        coverage = count(None, zones.label[has_building]) / count(None, zones.label[has_land])
    mix = model.diversity(zones.jobs)
    all_jobs = per_piece.sum()
    rows = []
    for i in range(n):
        mine = zones.jobs[i]
        share = mine / mine.sum() if mine.sum() > 0 else mine
        cover = coverage[i] if coverage[i] == coverage[i] else 0.0
        level = 'High' if by_record[i] >= 0.6 and cover >= 0.8 else 'Medium' if by_any[i] >= 0.6 and cover >= 0.5 \
            else 'Low'
        lead = int(share.argmax())
        rows.append({'no': i + 1, 'kind': zones.kind[i], 'jobs': float(mine.sum()),
                     'jobs_share': float(mine.sum() / all_jobs), 'lead': sectors[lead], 'lead_share': float(share[lead]),
                     'sectors': int((share >= 0.05).sum()), 'mix': float(mix[i]), 'coverage': float(cover),
                     'recorded': float(np.nan_to_num(by_record[i])), 'quality': level, 'by_sector': mine,
                     'cells_ha': float((zones.label == i + 1).sum() * grid.cell_ha)})
    return rows


def _write_zones(gdb, sr, zones, rows, grid):
    path = make_features(gdb, 'Pressure_Zones', ZONE_FIELDS, sr)
    with arcpy.da.InsertCursor(path, ['SHAPE@WKB'] + [f[0] for f in ZONE_FIELDS]) as cursor:
        for z in rows:
            shape = model.zone_outline(zones.label == z['no'], grid)
            z['rings'] = shape
            z['area_ha'] = z.pop('cells_ha')
            cursor.insertRow((rings_to_wkb(shape), z['no'], z['kind'], z['jobs'], 100 * z['jobs_share'], z['area_ha'],
                              z['jobs'] / z['area_ha'], z['lead'].name, 100 * z['lead_share'], z['sectors'], z['mix'],
                              100 * z['coverage'], 100 * z['recorded'], z['quality'], '%s jobs' % report.rounded(z['jobs'])))
    return path, rows


def _write_borders(gdb, sr, zones):
    """The borders of the zones as lines, for the map only: they lie above the buildings."""
    path = make_features(gdb, 'Zone_Borders', ZONE_FIELDS[:2], sr, 'Polyline')
    with arcpy.da.InsertCursor(path, ['SHAPE@'] + [f[0] for f in ZONE_FIELDS[:2]]) as cursor:
        for z in zones:
            lines = arcpy.Array([arcpy.Array([arcpy.Point(*p) for p in ring]) for part in z['rings'] for ring in part])
            cursor.insertRow((arcpy.Polyline(lines, sr), z['no'], z['kind']))
    return path


def _table(gdb, name, fields, rows):
    """Write a small table. `fields` are (name, numpy type)."""
    arcpy.da.NumPyArrayToTable(np.array([tuple(r) for r in rows], dtype=list(fields)), os.path.join(gdb, name))


def _write_tables(gdb, r):
    text, number, whole = 'U60', 'f8', 'i4'
    uses = classify.load_uses()
    _table(gdb, 'Land_Use_Names', [('NAME', 'U255'), ('READ_AS', text), ('PIECES_OF_LAND', whole)],
           [(name[:255], uses[code].name, n) for (name, code), n in r['classes'].most_common()])
    _table(gdb, 'Zone_Uses', [('ZONE_NO', whole), ('USE', text), ('JOBS', number), ('PCT_OF_ZONE', number)],
           [(z['no'], x.name, v, 100.0 * v / z['jobs']) for z in r['zones']
            for x, v in zip(r['sectors'], z['by_sector']) if v > 0] or [(0, '', 0, 0)])
    _table(gdb, 'Use_Summary', [
        ('USE', text), ('FLOOR_AREA_M2', number), ('M2_PER_JOB', number), ('MEASURED_AS', 'U5'), ('JOBS', number),
        ('PCT_OF_JOBS', number), ('INDEX_WEIGHT', number), ('CALIBRATION', number), ('SOURCE', 'U255')],
        [(x.name, g, x.m2_per_job, x.basis, j, 100.0 * j / r['jobs'], w, f, x.source[:255])
         for x, g, j, w, f in zip(r['sectors'], r['gfa'], r['sector_jobs'], r['weights'], r['factor']) if j > 0])
    names = {'base': 'This run', 'share': 'Busiest part marked as zones', 'radius': 'Smoothing distance (m)',
             'weights': 'Same weight for every use'}
    _table(gdb, 'Tests', [
        ('SETTING_CHANGED', text), ('VALUE', number), ('ZONES', whole), ('PRIMARY_ZONES', whole), ('AREA_HA', number),
        ('PCT_OF_JOBS', number), ('OVERLAP_0_1', number), ('PRIMARY_KEPT_0_1', number)],
        [(names[t['case']], np.nan if t['value'] is None else t['value'], t['zones'], t['primary'], t['area_ha'],
          100 * t['jobs_share'], t['overlap'], t['primary_kept']) for t in r['sensitivity']])
    _table(gdb, 'Run_Settings', [('SETTING', text), ('VALUE', 'U255')], [(k, str(v)[:255]) for k, v in (
        ('Tool version', r['version']), ('Date', r['date'].strftime('%Y-%m-%d %H:%M')), ('Land use layer', r['landuse']),
        ('Land use field', r['field']), ('Coordinate system', '%s (EPSG:%d)' % (r['crs'], r['epsg'])),
        ('Datum transformation', r['transform'] or 'none'),
        ('Buildings layer', r['own'] or 'none, the tool drew the buildings'),
        ('Building map', 'Overture Maps ' + r['release'] if r['release'] else 'not used'),
        ('Satellite images', ', '.join(r['images']) or 'not used'),
        ('All buildings', r['all_buildings']), ('Buildings with jobs', r['buildings']),
        ('Outlines come from', '; '.join('%s: %d' % v for v in r['drawn_by'].most_common())),
        ('Heights come from', '; '.join('%s: %d' % v for v in r['height_from'].most_common())),
        ('Buildings no longer there', r['gone']), ('Buildings much taller than on the map', r['grown']),
        ('Buildings much lower than on the map', r['lower']),
        ('Smoothing distance (m)', r['radius']), ('Cell size (m)', r['cell']),
        ('Busiest part marked as zones', r['share']), ('Index threshold', round(r['threshold'], 2)),
        ('Floor area per job from', 'HCA Employment Density Guide 2015' if r['densities'] == classify.HCA else
         'CBECS 2018 (US EIA)'), ('Smallest zone (ha)', r['min_ha']), ('Primary share', r['primary_share']),
        ('Occupancy', r['occupancy']), ('Known total jobs', r['known_total'] or 'none'))])
