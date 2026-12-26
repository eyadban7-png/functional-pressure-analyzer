"""Runs the analysis in ArcGIS Pro: reads the land use, draws the buildings, finds their heights, writes the results."""
import datetime
import json
import os
import shutil
import struct
import time
import warnings
from collections import Counter, OrderedDict

import arcpy
import numpy as np

from . import __version__, classify, geo, layers, model, overture, report, scan
from .net import SourceUnavailable, TooLarge

STEPS = (6, 20, 42, 8, 3, 8, 13)            # share of the progress bar for each step
# Where the number of floors of a building comes from: text in the results, quality.
FLOOR_SOURCE = {
    model.FLOORS_RECORDED: ('Building map: floors', 'High'),
    model.FLOORS_FROM_HEIGHT: ('Building map: height', 'High'),
    model.FLOORS_FROM_SATELLITE: ('Satellite image', 'Medium'),
    model.FLOORS_DEFAULT: ('Usual height for this use', 'Low'),
}
ON_MAP, FROM_IMAGE = 'Building map', 'Satellite image'
MAX_CLASSES = 400
CURVE = 0.05                                # metres between a curved edge and the short lines that stand for it
WORK = 'memory'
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
    ('QUALITY', 'TEXT', 'Data quality', 10, None), ('SOURCE_ID', 'TEXT', 'Building id', 50, None))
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


class ToolError(Exception):
    """A problem the user can fix."""


class Settings(object):
    """Everything one run needs. Only the first four have no default; the form offers the ones that matter."""

    def __init__(self, landuse, class_field, uses, folder, radius=None, cell=None, share=0.10, min_area_ha=None,
                 primary_share=0.5, specialised=True, sectors=None, densities=classify.HCA, known_jobs=None,
                 known_total=None, occupancy=1.0, equal_weights=False, images=True):
        self.landuse, self.class_field, self.uses, self.folder = landuse, class_field, uses, folder
        self.radius, self.cell, self.share, self.min_area_ha = radius, cell, share, min_area_ha
        self.primary_share, self.specialised = primary_share, specialised
        self.densities = densities
        self.sectors = sectors or classify.load_sectors(densities)
        self.known_jobs, self.known_total = known_jobs or {}, known_total
        self.occupancy, self.equal_weights, self.images = occupancy, equal_weights, images


# ---------------------------------------------------------------- reading

def coded_names(layer):
    """{field: {code: name}} for the fields that hold codes and keep the names in a domain or in subtypes."""
    out = {}

    def add(field, code, name):
        # With subtypes, one code can stand for two uses. Then the code itself is shown, and the user can say what it is.
        known = out.setdefault(field, {})
        known[code] = name if known.get(code, name) == name else str(code)
    try:
        kinds, table = arcpy.da.ListSubtypes(layer), ''
        if not kinds:                                           # a layer with a joined table does not tell them
            path = arcpy.Describe(layer).catalogPath
            kinds, table = arcpy.da.ListSubtypes(path), os.path.basename(path) + '.'
        for code, kind in kinds.items():
            if kind['SubtypeField']:
                add(table + kind['SubtypeField'], code, kind['Name'])
            for field, (_, domain) in kind['FieldValues'].items():
                for value, name in (domain.codedValues or {}).items() if domain else ():
                    add(table + field, value, name)
    except Exception:                                           # not every kind of layer can hold domains
        pass
    try:
        rest = {f.name: f.domain for f in arcpy.ListFields(layer) if f.domain and f.name not in out}
        if rest:                                                # fields of a joined table
            place = os.path.dirname(arcpy.Describe(layer).catalogPath)
            while place and arcpy.Describe(place).dataType != 'Workspace':
                place = os.path.dirname(place)
            domains = {d.name: d.codedValues for d in arcpy.da.ListDomains(place) if d.codedValues}
            out.update((field, domains[name]) for field, name in rest.items() if name in domains)
    except Exception:
        pass
    return out


def class_text(value, names):
    if value is None:
        return ''
    value = names.get(value, value)
    return str(int(value) if isinstance(value, float) and value.is_integer() else value).strip()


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
    raise ToolError('No new folder could be made in ' + os.path.dirname(path))


def class_values(layer, field):
    """Class names with their number of polygons, most frequent first."""
    names = coded_names(layer).get(field, {})
    raw = Counter()
    with arcpy.da.SearchCursor(layer, [field]) as rows:
        for (value,) in rows:
            raw[value] += 1
    out = Counter()
    for value, n in raw.items():
        out[class_text(value, names)] += n
    return out.most_common()


def working_crs(layer):
    """UTM zone of the study area, and the datum transformation needed to get there ('' when none)."""
    about = arcpy.Describe(layer)
    sr, box = about.spatialReference, about.extent
    if sr is None or sr.name in ('', 'Unknown'):
        raise ToolError('The land use layer has no coordinate system. Set it with the tool Define Projection.')
    if box is None or box.XMin != box.XMin:
        raise ToolError('The land use layer is empty.')
    centre = arcpy.PointGeometry(arcpy.Point((box.XMin + box.XMax) / 2, (box.YMin + box.YMax) / 2), sr)
    p = centre.projectAs(arcpy.SpatialReference(4326)).firstPoint
    out = arcpy.SpatialReference(geo.utm_epsg(p.X, p.Y))
    names = arcpy.ListTransformations(sr, out, box)
    return out, names[0] if names else ''


def landuse_field(layer):
    """The field that holds the land use names, found by reading a sample of every field."""
    try:
        fields = [f for f in arcpy.ListFields(layer) if f.type in ('String', 'SmallInteger', 'Integer')][:60]
        coded = coded_names(layer)
        fields = [f for f in fields if f.type == 'String' or f.name in coded]
        if not fields:
            return None
        seen = [Counter() for _ in fields]
        with arcpy.da.SearchCursor(layer, [f.name for f in fields]) as rows:
            for i, row in enumerate(rows):
                if i >= 20000:
                    break
                if i < 1000 or i % 10 == 0:
                    for count, value, f in zip(seen, row, fields):
                        count[class_text(value, coded.get(f.name, {}))] += 1
    except (OSError, RuntimeError):
        return None
    best = (0.0, None)
    for f, count in zip(fields, seen):
        n = sum(count.values())
        if n and len(count) <= min(MAX_CLASSES, max(n * 0.5, 12)):              # not names of streets, owners, parcels
            best = max(best, (classify.field_score(f.name + ' ' + f.aliasName, count), f.name), key=lambda b: b[0])
    return best[1]


class Polygons(object):
    """Polygons as flat arrays: vertices, first vertex of each ring, polygon index of each ring."""

    def __init__(self, xy, ring_start, owner, n):
        self.xy, self.ring_start, self.owner, self.n = xy, ring_start, owner, n
        area, centre = geo.ring_measures(xy, ring_start)
        signed = np.bincount(owner, weights=area, minlength=n)
        self.area = np.abs(signed)
        with np.errstate(divide='ignore', invalid='ignore'):
            self.x, self.y = (np.bincount(owner, weights=area * centre[:, k], minlength=n) / signed for k in (0, 1))

    @classmethod
    def from_wkb(cls, shapes):
        coords, size, owner = [], [], []
        for i, shape in enumerate(shapes):
            for ring in _rings(shape):
                coords.append(ring)
                size.append(len(ring) // 16)
                owner.append(i)
        xy = np.frombuffer(b''.join(coords), dtype='<f8').reshape(-1, 2)
        return cls(xy, np.r_[0, np.cumsum(np.array(size, dtype=np.int64))], np.array(owner, dtype=np.int64),
                   len(shapes))

    def edge(self):
        """Length of the edges of every polygon, holes included."""
        return np.bincount(self.owner, weights=geo.ring_lengths(self.xy, self.ring_start), minlength=self.n)

    def boxes(self):
        """Bounding box of every polygon: xmin, ymin, xmax, ymax."""
        first = self.ring_start[:-1]
        lo, hi = np.minimum.reduceat(self.xy, first, axis=0), np.maximum.reduceat(self.xy, first, axis=0)
        out = np.full((self.n, 4), np.nan)
        out[:, :2], out[:, 2:] = np.inf, -np.inf
        for k in (0, 1):
            np.minimum.at(out[:, k], self.owner, lo[:, k])
            np.maximum.at(out[:, 2 + k], self.owner, hi[:, k])
        return out

    def select(self, keep):
        """The polygons flagged in `keep`, renumbered."""
        ring = keep[self.owner]
        size = np.diff(self.ring_start)
        return Polygons(self.xy[np.repeat(ring, size)], np.r_[0, np.cumsum(size[ring])],
                        (np.cumsum(keep) - 1)[self.owner[ring]], int(keep.sum()))


def _rings(wkb):
    """Coordinates of every ring of a 2D polygon or multipolygon, as bytes."""
    kind, count = struct.unpack_from('<II', wkb, 1)
    pos, parts = 9, 1
    if kind == 6:
        parts = count
    out = []
    for _ in range(parts):
        if kind == 6:
            count = struct.unpack_from('<I', wkb, pos + 5)[0]
            pos += 9
        for _ in range(count):
            n = struct.unpack_from('<I', wkb, pos)[0]
            out.append(bytes(wkb[pos + 4:pos + 4 + 16 * n]))
            pos += 4 + 16 * n
    return out


def read_landuse(s, sr, transform, progress):
    """All parcels as arrays, with the use of each one."""
    names = coded_names(s.landuse).get(s.class_field, {})
    codes = {c: i for i, c in enumerate(classify.load_uses())}
    unknown = codes['UNKNOWN']
    oid, text, use, shapes, area = [], [], [], [], []
    total = int(arcpy.management.GetCount(s.landuse)[0])
    view = {'spatial_reference': sr, 'datum_transformation': transform or None}
    with arcpy.da.SearchCursor(s.landuse, ['OID@', s.class_field, 'SHAPE@WKB', 'SHAPE@AREA'], **view) as rows:
        for i, (k, value, shape, size) in enumerate(rows):
            if not size:                                  # no shape
                continue
            name = class_text(value, names)
            oid.append(k)
            text.append(name)
            use.append(codes.get(s.uses.get(name), unknown))
            shapes.append(shape)
            area.append(abs(size))
            if i % 20000 == 0:
                progress(i / float(max(total, 1)))
    if not shapes:
        raise ToolError('The land use layer has no polygons to read.')
    parcels = Polygons.from_wkb(shapes)
    area = np.array(area)
    curved = {oid[i]: i for i in np.flatnonzero(np.abs(parcels.area - area) > 0.1 + 1e-4 * area).tolist()}
    if curved:                      # WKB knows no curves and draws one straight line instead, so these are read again
        with arcpy.da.SearchCursor(s.landuse, ['OID@', 'SHAPE@'], **view) as rows:
            for k, shape in rows:
                if k in curved:
                    shapes[curved[k]] = shape.densify('DISTANCE', 1e6, CURVE).WKB
        parcels = Polygons.from_wkb(shapes)
    return np.array(oid, dtype=np.int64), text, np.array(use), shapes, parcels


def make_polygons(gdb, name, fields, sr):
    """Create an empty polygon feature class with these fields in the geodatabase and return its path.

    Saving a schema once takes half the time of Create Feature Class followed by Add Fields.
    """
    kind = {'TEXT': 'esriFieldTypeString', 'LONG': 'esriFieldTypeInteger', 'DOUBLE': 'esriFieldTypeDouble'}
    schema = [{'name': 'OBJECTID', 'type': 'esriFieldTypeOID', 'alias': 'OBJECTID'}]
    for field, form, alias, length in (f[:4] for f in fields):
        schema.append(dict({'name': field, 'type': kind[form], 'alias': alias}, **({'length': length} if length else {})))
    path = os.path.join(gdb, name)
    arcpy.FeatureSet(json.dumps({'geometryType': 'esriGeometryPolygon', 'spatialReference': {'wkid': sr.factoryCode},
                                 'fields': schema, 'features': []})).save(path)
    return path


def footprints_to_wkb(xy, ring_start, owner, n):
    """WKB for tile footprints: rings are closed and turned round so that outlines run counter-clockwise."""
    size = np.diff(ring_start)
    new = np.r_[0, np.cumsum(size + 1)]
    ring = np.repeat(np.arange(len(size)), size + 1)
    step = np.arange(new[-1]) - new[ring]
    raw = xy[ring_start[1:][ring] - 1 - step % size[ring]].astype('<f8').tobytes()
    outline = geo.ring_measures(xy, ring_start)[0] < 0       # tile outlines run clockwise, holes the other way
    parts = [[] for _ in range(n)]
    for r, (o, m, a, out) in enumerate(zip(owner.tolist(), (size + 1).tolist(), new.tolist(), outline.tolist())):
        if m < 4:
            continue
        piece = struct.pack('<I', m) + raw[16 * a:16 * (a + m)]
        if out or not parts[o]:
            parts[o].append([piece])
        else:
            parts[o][-1].append(piece)
    shapes = []
    for polygons in parts:
        body = [struct.pack('<BII', 1, 3, len(p)) + b''.join(p) for p in polygons]
        shapes.append(None if not body else body[0] if len(body) == 1 else
                      struct.pack('<BII', 1, 6, len(body)) + b''.join(body))
    return shapes


def online_buildings(boxes, near, sr, images, say, progress):
    """Outlines from the newest open building map near the land with jobs. Without the map the images must do."""
    lon, lat = geo.utm_to_lonlat(boxes[:, [0, 2, 0, 2]], boxes[:, [1, 1, 3, 3]], sr.factoryCode)
    try:
        b = overture.fetch(np.column_stack([lon.min(1), lat.min(1), lon.max(1), lat.max(1)]),
                           lambda k, n, _: progress(k / float(n)))
    except TooLarge as e:
        raise ToolError(str(e))
    except SourceUnavailable as e:
        if not images:
            raise
        say('The building map cannot be read now (%s). The tool draws all buildings from the satellite images.' %
            str(e).rstrip('.'))
        return [], [], np.zeros(0), np.zeros(0), None
    if not len(b):
        return [], [], np.zeros(0), np.zeros(0), b.release
    x, y = geo.lonlat_to_utm(b.lon, b.lat, sr.factoryCode)
    xy = np.column_stack([x, y])
    first = b.ring_start[:-1]
    lo, hi = np.minimum.reduceat(xy, first, axis=0), np.maximum.reduceat(xy, first, axis=0)
    keep = np.zeros(len(b), dtype=bool)
    keep[b.ring_owner[near(lo, hi)]] = True
    ring = keep[b.ring_owner]
    size = np.diff(b.ring_start)
    shapes = footprints_to_wkb(xy[np.repeat(ring, size)], np.r_[0, np.cumsum(size[ring])],
                               (np.cumsum(keep) - 1)[b.ring_owner[ring]], int(keep.sum()))
    at = [i for i, w in zip(np.flatnonzero(keep).tolist(), shapes) if w is not None]
    shapes = [w for w in shapes if w is not None]
    say('%s buildings found on and near this land (building map of %s).' % (
        format(len(at), ','), scan.date_text(b.release[:10])))
    return shapes, [b.id[i] for i in at], b.floors[at], b.height[at], b.release


def _some(n, one, many):
    return '1 ' + one if n == 1 else '%s %s' % (format(n, ','), many)


def look_at_images(land, o, record, sr, say, progress):
    """Compare the outlines of the building map with the newest satellite images. None when the images cannot be read now."""
    try:
        seen = scan.look(land, o.xy if o else np.zeros((0, 2)), o.ring_start if o else np.zeros(1, dtype=np.int64),
                         o.owner if o else np.zeros(0, dtype=np.int64), len(record), sr.factoryCode, progress)
    except SourceUnavailable as e:
        if o is None:
            raise
        say('The satellite images cannot be read now (%s). The tool goes on with the building map and usual heights.' %
            str(e).rstrip('.'))
        return None
    say('Newest image: %s. The tool measured the height of %s buildings in it.' % (
        scan.date_text(seen.newest), format(int(np.isfinite(seen.height).sum()) + len(seen.shapes), ',')))
    if len(seen.shapes) and o:
        say(_some(len(seen.shapes), 'building was missing on the map. The tool drew it from the image.',
                  'buildings were missing on the map. The tool drew them from the image.'))
    if seen.gone.any():
        say(_some(int(seen.gone.sum()), 'building on the map is gone in the newest images, so it was left out.',
                  'buildings on the map are gone in the newest images, so they were left out.'))
    if o:
        seen.grown = scan.grown(o.area, o.x, o.y, record, seen)
        if seen.grown.any():
            say(_some(int(seen.grown.sum()), 'building is', 'buildings are') +
                ' much taller in the newest images than on the map. The tool used the new height.')
    return seen


def overlay(parcel_shapes, building_shapes, sr):
    """Pieces of buildings inside parcels: parcel index, building index, geometry."""
    names = {}
    for name, field, shapes in (('fpa_parcels', 'P', parcel_shapes), ('fpa_buildings', 'B', building_shapes)):
        names[name] = arcpy.management.CreateFeatureclass(WORK, name, 'POLYGON', spatial_reference=sr)[0]
        arcpy.management.AddField(names[name], field, 'LONG')
        with arcpy.da.InsertCursor(names[name], [field, 'SHAPE@WKB']) as rows:
            for i, shape in enumerate(shapes):
                if shape is not None:
                    rows.insertRow((i, shape))
    out = WORK + '/fpa_pieces'
    arcpy.analysis.PairwiseIntersect([names['fpa_parcels'], names['fpa_buildings']], out, 'ALL', None, 'INPUT')
    p, b, shapes = [], [], []
    with arcpy.da.SearchCursor(out, ['P', 'B', 'SHAPE@WKB']) as rows:
        for i, j, shape in rows:
            if shape is not None and len(shape) >= 41:
                p.append(i)
                b.append(j)
                shapes.append(shape)
    return np.array(p, dtype=np.int64), np.array(b, dtype=np.int64), shapes


# ---------------------------------------------------------------- the run

def run(s, say, step):
    """Run the analysis. `say(text)` reports a line, `step(n, text)` starts step n and returns a progress call."""
    started, made = time.time(), []
    try:
        # A harmless notice from a Python library would make ArcGIS Pro report the whole run as failed.
        with arcpy.EnvManager(**NEUTRAL), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = _run(s, say, step, made)
        result['seconds'] = time.time() - started
        return result
    except BaseException:
        for folder in made:                 # unfinished results would look like finished ones
            gdb = os.path.join(folder, 'Results.gdb')
            if arcpy.Exists(gdb):
                arcpy.management.Delete(gdb)
            shutil.rmtree(folder, ignore_errors=True)
        raise
    finally:
        for name in ('fpa_parcels', 'fpa_buildings', 'fpa_pieces', 'fpa_zones'):
            if arcpy.Exists(WORK + '/' + name):
                arcpy.management.Delete(WORK + '/' + name)


def _run(s, say, step, made):
    uses = list(classify.load_uses().values())
    codes = [u.code for u in uses]
    sectors = list(s.sectors.values())

    # 1. Land use
    progress = step(1, 'Reading the land use')
    sr, transform = working_crs(s.landuse)
    oid, text, use, shapes, parcels = read_landuse(s, sr, transform, progress)
    keep, times = model.once(use, parcels.area, parcels.x, parcels.y)
    if not keep.all():
        say(_some(int((~keep).sum()), 'piece of land is a copy of another, so it was left out.',
                  'pieces of land are copies of others, so they were left out.'))
        oid, text, shapes = ([v for v, k in zip(values, keep) if k] for values in (oid, text, shapes))
        use, times, parcels = use[keep], times[keep], parcels.select(keep)
    has_jobs = np.array([bool(u.parts) for u in uses])[use]
    if not has_jobs.any():
        raise ToolError('No land use with jobs was found. Choose another field, or open Options and set "Read as".')
    unknown = use == codes.index('UNKNOWN')
    say('%s pieces of land read. %s of them have jobs.' % (format(len(use), ','), format(int(has_jobs.sum()), ',')))
    if unknown.any():
        names = ', '.join(n or '(empty)' for n, _ in Counter(np.array(text, dtype=object)[unknown]).most_common(5))
        say('%s left out because the name is not known: %s.' % (
            _some(int(unknown.sum()), 'piece was', 'pieces were'), names))
    absent = sorted(set(s.uses) - set(text) - {''})
    if absent:
        say('Names in the table but not in the layer, so not used: %s.' % ', '.join(absent[:8]))
    job = np.flatnonzero(has_jobs)
    land = parcels.select(has_jobs)
    boxes = land.boxes()
    radius = float(s.radius or model.choose_radius(parcels.area.sum() / 1e6))
    x0, y0 = boxes[:, :2].min(axis=0)
    x1, y1 = boxes[:, 2:].max(axis=0)
    cell = float(s.cell or model.choose_cell(radius, x1 - x0, y1 - y0))
    grid = model.Grid.around(x0 - radius, y0 - radius, x1 + radius, y1 + radius, cell)

    # 2. Buildings
    progress = step(2, 'Drawing the buildings')
    b_shapes, b_id, b_floors, b_height, release = online_buildings(boxes, _near(grid, land), sr, s.images, say, progress)
    b_height = model.fitting_heights(b_height, b_floors)
    b_outlines = Polygons.from_wkb(b_shapes) if b_shapes else None
    b_area, b_edge = (b_outlines.area, b_outlines.edge()) if b_shapes else np.zeros((2, 0))

    # 3. The newest images
    progress = step(3, 'Checking the newest satellite images and measuring heights')
    recorded = np.where(b_height > 0, b_height, np.where(b_floors > 0, b_floors * model.USUAL_FLOOR, np.nan))
    seen = look_at_images(land, b_outlines, recorded, sr, say, progress) if s.images else None
    gone, taller = (seen.gone, seen.grown) if seen else np.zeros((2, len(b_shapes)), dtype=bool)
    b_floors, b_height = (np.where(taller, np.nan, v) for v in (b_floors, b_height))
    added = [rings_to_wkb([p]) for p in seen.shapes] if seen else []
    b_seen = np.r_[seen.height, seen.tall] if seen else np.full(len(b_shapes), np.nan)
    b_new = np.r_[np.zeros(len(b_shapes), bool), np.ones(len(added), bool)]
    b_shapes = [None if g else w for w, g in zip(b_shapes, gone.tolist())] + added
    b_id = b_id + [''] * len(added)
    empty = np.full(len(added), np.nan)
    b_floors, b_height = np.r_[b_floors, empty], np.r_[b_height, empty]
    if added:
        drawn = Polygons.from_wkb(added)
        b_area, b_edge = np.r_[b_area, drawn.area], np.r_[b_edge, drawn.edge()]
    if not any(w is not None for w in b_shapes):
        raise ToolError('No buildings were found on the land with jobs.')

    # 4. Land use of every building
    step(4, 'Finding the use of every building')
    p, b, piece_shapes = overlay([shapes[i] for i in job], b_shapes, sr)
    if not len(p):
        raise ToolError('The buildings do not touch the land with jobs. Check the coordinate system of the layer.')
    found = Polygons.from_wkb(piece_shapes)
    area, keep, entire = model.counted_area(b, found.area, found.edge(), found.x, found.y, times[job][p], b_area, b_edge)
    # A building that counts in full is drawn in full, not cut at the edge of the land.
    piece_shapes = [b_shapes[j] if e else w for w, j, k, e in zip(piece_shapes, b.tolist(), keep, entire) if k]
    p, b, area = p[keep], b[keep], area[keep]
    pieces = Polygons.from_wkb(piece_shapes)

    # 5. Floors and jobs
    step(5, 'Counting floors and jobs')
    piece_use = use[job][p]
    floors, source = model.estimate_floors(piece_use, uses, s.sectors, b_floors[b], b_height[b], b_seen[b])
    storey = np.array([s.sectors[u.parts[-1][0]].floor_height if u.parts else model.USUAL_FLOOR for u in uses])[piece_use]
    tall = np.where(b_height[b] > 0, b_height[b], np.where((source == model.FLOORS_FROM_SATELLITE), b_seen[b],
                                                           floors * storey))
    gfa, jobs = model.estimate_jobs(piece_use, uses, s.sectors, area, floors, s.occupancy, b_area[b])
    order = list(s.sectors)
    other = classify.load_sectors(classify.HCA if s.densities == classify.SURVEY else classify.SURVEY)
    other_total = float(model.estimate_jobs(piece_use, uses, other, area, floors, s.occupancy, b_area[b])[1].sum())
    jobs, factor = model.calibrate(jobs, {order.index(c): n for c, n in s.known_jobs.items()}, s.known_total)
    per_piece = jobs.sum(axis=1)
    if per_piece.sum() <= 0:
        raise ToolError('The estimate is zero jobs. Open Options and check "How each land use is read".')
    say('About %s jobs in %s buildings.' % (report.rounded(per_piece.sum()), format(len(np.unique(b)), ',')))

    # 6. Density, index and zones
    step(6, 'Making the heat map and the pressure zones')
    mask = model.study_mask(grid.cover(parcels.xy, parcels.ring_start, parcels.owner), grid)
    row, col, who = _spread(grid, pieces)
    cells = model.job_grid(grid, row, col, jobs[who[0]] * who[1][:, None])
    mask |= cells.sum(axis=0) > 0
    density = model.job_density(cells, grid, radius)
    total_density = density.sum(axis=0)
    share_of_jobs = jobs.sum(axis=0) / jobs.sum()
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
    built = np.zeros(land.n)
    np.maximum.at(built, p, 1)
    out['buildings'] = _write_buildings(gdb, sr, sectors, piece_shapes, b, b_id, b_new, [text[q] for q in job[p].tolist()],
                                        floors, tall, source, area, gfa, jobs)
    progress(0.3)
    out['landuse'] = _write_landuse(gdb, sr, uses, oid, text, use, shapes, parcels.area, job, p, gfa, jobs)
    progress(0.5)
    out['density'] = _write_raster(folder, 'Job_Heat_Map', total_density, mask, grid, sr)
    out['index'] = _write_raster(folder, 'Pressure_Index', index, mask & (index > 0), grid, sr)
    out['sector_density'] = OrderedDict(
        (x.code, _write_raster(folder, 'Jobs_' + x.code.title(), density[j], mask, grid, sr))
        for j, x in enumerate(sectors) if share_of_jobs[j] > 0)
    progress(0.7)
    piece_zone = zones.label[grid.locate(pieces.x, pieces.y)[:2]]
    has_land = grid.cover(land.xy, land.ring_start, land.owner)
    with_building = land.select(built > 0)
    has_building = grid.cover(with_building.xy, with_building.ring_start, with_building.owner)
    rows = _zone_rows(zones, sectors, grid, per_piece, source, piece_zone, has_land, has_building)
    out['zones'], rows = _write_zones(gdb, sr, zones, rows, grid)
    result = {
        'version': __version__, 'date': datetime.datetime.now(), 'folder': folder, 'gdb': gdb, 'layers': out,
        'fields': {'buildings': BUILDING_FIELDS, 'landuse': LANDUSE_FIELDS, 'zones': ZONE_FIELDS},
        'crs': sr.name.replace('_', ' '), 'epsg': sr.factoryCode, 'transform': transform,
        'landuse': arcpy.Describe(s.landuse).name, 'field': s.class_field, 'release': release,
        'image': seen.newest if seen else None, 'images': sorted(seen.days) if seen else [],
        'added': len(np.unique(b[b_new[b]])), 'gone': int(gone.sum()), 'grown': int(taller.sum()),
        'parcels': len(use), 'job_parcels': int(has_jobs.sum()),
        'unknown_parcels': int(unknown.sum()), 'unknown_km2': parcels.area[unknown].sum() / 1e6,
        'buildings': len(np.unique(b)), 'jobs': per_piece.sum(), 'gfa': gfa.sum(axis=0), 'sector_jobs': jobs.sum(axis=0),
        'sectors': sectors, 'factor': factor, 'weights': np.asarray(weights) / np.sum(weights),
        'coverage': float((land.area * built).sum() / land.area.sum()), 'radius': radius, 'cell': cell,
        'share': s.share, 'threshold': zones.threshold, 'min_ha': min_ha, 'primary_share': s.primary_share,
        'densities': s.densities, 'other_total': other_total, 'occupancy': s.occupancy,
        'known_total': s.known_total, 'known_jobs': s.known_jobs,
        'floor_source': {k: float(per_piece[source == k].sum() / per_piece.sum()) for k in FLOOR_SOURCE},
        'zones': rows, 'sensitivity': tests, 'positive_km2': (mask & (index > 0)).sum() * grid.cell_ha / 100.0,
        'classes': Counter((t, uses[u].code) for t, u in zip(text, use.tolist())),
    }
    _write_tables(gdb, result)
    progress(0.8)
    result['layer_file'] = layers.write(result, os.path.join(folder, 'Functional Pressure.lyrx'))
    scene = report.Scene(piece_shapes, tall, jobs.argmax(axis=1), pieces.x, pieces.y)
    result['report'] = report.write(result, index, total_density, mask, grid, parcels, scene,
                                    os.path.join(folder, 'Report.html'))
    return result


def _near(grid, land):
    """Test for footprints close to a parcel with jobs, by bounding box."""
    on = grid.cover(land.xy, land.ring_start, land.owner)
    r, c, ok = grid.locate(land.xy[:, 0], land.xy[:, 1])
    on[r[ok], c[ok]] = True                             # parcels too narrow to hold a cell centre
    count = np.pad(np.cumsum(np.cumsum(on, axis=0), axis=1), ((1, 0), (1, 0)), mode='constant')

    def near(lo, hi):
        r0, c0, _ = grid.locate(lo[:, 0], hi[:, 1])
        r1, c1, _ = grid.locate(hi[:, 0], lo[:, 1])
        r0, r1 = np.clip(r0, 0, grid.rows), np.clip(r1 + 1, 0, grid.rows)
        c0, c1 = np.clip(c0, 0, grid.cols), np.clip(c1 + 1, 0, grid.cols)
        return count[r1, c1] - count[r0, c1] - count[r1, c0] + count[r0, c0] > 0
    return near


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

def _write_buildings(gdb, sr, sectors, shapes, b, b_id, new, names, floors, tall, source, area, gfa, jobs):
    path = make_polygons(gdb, 'Buildings', BUILDING_FIELDS, sr)
    main, total, floor_area = jobs.argmax(axis=1).tolist(), jobs.sum(axis=1).tolist(), gfa.sum(axis=1).tolist()
    floors, tall, source, area = floors.tolist(), np.round(tall, 1).tolist(), source.tolist(), area.tolist()
    b, new = b.tolist(), new.tolist()
    with arcpy.da.InsertCursor(path, ['SHAPE@WKB'] + [f[0] for f in BUILDING_FIELDS]) as rows:
        for i, shape in enumerate(shapes):
            by, quality = FLOOR_SOURCE[source[i]]
            rows.insertRow((shape, sectors[main[i]].name, names[i][:255], tall[i], floors[i], total[i], area[i],
                            floor_area[i], by, FROM_IMAGE if new[b[i]] else ON_MAP, quality, b_id[b[i]][:50]))
    arcpy.management.RepairGeometry(path, 'KEEP_NULL')         # a few outlines of the map cross themselves
    return path


def _write_landuse(gdb, sr, uses, oid, text, use, shapes, area, job, p, gfa, jobs):
    """Parcels with jobs and parcels left out. A parcel without a building has no estimate, not zero."""
    path = make_polygons(gdb, 'Land_Use_Jobs', LANDUSE_FIELDS, sr)
    n = np.bincount(p, minlength=len(job))
    total = np.bincount(p, weights=jobs.sum(axis=1), minlength=len(job))
    floor_area = np.bincount(p, weights=gfa.sum(axis=1), minlength=len(job))
    place = {q: k for k, q in enumerate(job.tolist())}
    left_out = [u.code for u in uses].index('UNKNOWN')
    with arcpy.da.InsertCursor(path, ['SHAPE@WKB'] + [f[0] for f in LANDUSE_FIELDS]) as rows:
        for q in np.flatnonzero((use == left_out) | np.isin(np.arange(len(use)), job)).tolist():
            u, k = uses[use[q]], place.get(q)
            if k is None:
                tail = ('Name not known', area[q], None, None, None, None)
            elif not n[k]:
                tail = ('No building found', area[q], 0, None, None, None)
            else:
                tail = ('Counted', area[q], int(n[k]), floor_area[k], total[k], total[k] / area[q] * 1e4)
            rows.insertRow((shapes[q], text[q][:255], u.name) + tail + (int(oid[q]),))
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
    path = make_polygons(gdb, 'Pressure_Zones', ZONE_FIELDS, sr)
    with arcpy.da.InsertCursor(path, ['SHAPE@WKB'] + [f[0] for f in ZONE_FIELDS]) as cursor:
        for z in rows:
            shape = model.zone_outline(zones.label == z['no'], grid)
            z['rings'] = shape
            z['area_ha'] = z.pop('cells_ha')
            cursor.insertRow((rings_to_wkb(shape), z['no'], z['kind'], z['jobs'], 100 * z['jobs_share'], z['area_ha'],
                              z['jobs'] / z['area_ha'], z['lead'].name, 100 * z['lead_share'], z['sectors'], z['mix'],
                              100 * z['coverage'], 100 * z['recorded'], z['quality'], '%s jobs' % report.rounded(z['jobs'])))
    return path, rows


def rings_to_wkb(polygons):
    """WKB from [[outline, hole, ...], ...], each ring an open (n, 2) array."""
    body = []
    for polygon in polygons:
        part = struct.pack('<BII', 1, 3, len(polygon))
        for ring in polygon:
            closed = np.vstack([ring, ring[:1]]).astype('<f8')
            part += struct.pack('<I', len(closed)) + closed.tobytes()
        body.append(part)
    return body[0] if len(body) == 1 else struct.pack('<BII', 1, 6, len(body)) + b''.join(body)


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
        ('Building map', 'Overture Maps ' + r['release'] if r['release'] else 'not used, all buildings are from images'),
        ('Satellite images', ', '.join(r['images']) or 'not used'), ('Buildings drawn from images', r['added']),
        ('Buildings no longer there', r['gone']), ('Buildings much taller than on the map', r['grown']),
        ('Smoothing distance (m)', r['radius']), ('Cell size (m)', r['cell']),
        ('Busiest part marked as zones', r['share']), ('Index threshold', round(r['threshold'], 2)),
        ('Floor area per job from', 'HCA Employment Density Guide 2015' if r['densities'] == classify.HCA else
         'CBECS 2018 (US EIA)'), ('Smallest zone (ha)', r['min_ha']), ('Primary share', r['primary_share']),
        ('Occupancy', r['occupancy']), ('Known total jobs', r['known_total'] or 'none'))])
