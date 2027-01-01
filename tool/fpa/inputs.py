"""Reads the layers of the user in ArcGIS Pro: the land use, and the buildings when there is a layer of them."""
import json
import os
import re
from collections import Counter

import arcpy
import numpy as np

from . import classify, geo, words
from .shapes import Polygons, rings

MAX_CLASSES = 400
CURVE = 0.05                    # metres between a curved edge and the short lines that stand for it
METRES, FEET, FLOORS = 'Metres', 'Feet', 'Floors'
FOOT = 0.3048
# Names of fields with the height or the number of floors of buildings, without accents, and of fields that hold something else.
_HEIGHT = re.compile(r'heigh?th?|\bhe?i?ghts?\b|\bhg?h?ts?\b|\bh ?(m|ft)\b|altura|\balto\b|hauteur|\bhoehe|\bhohe|\bhoogte|altezz|wysokos|yuksek|\bvysk|'
                     r'\bvisin|magassag|\bhoyde|\bhojd|\bhojde|korkeus|korgus|inaltim|tinggi|chieu ?cao|υψος|высот|висот|ارتفاع|بلندي|גובה|高度|高さ|높이|ऊचाई|ความสูง')
_FLOORS = re.compile(r'\bfloors?\b|floor ?(count|num|no\b)|(num|no|count|n)[a-z]* ?(of )?(floor|storey|stor(y|ies)|level)|\bstoreys?\b|\bstor(y|ies)\b|\blevels?\b|geschoss|'
                     r'stockwerk|\betagen?\b|\bpisos?\b|\bplantas?\b|niveaux|pavimento|\bandares\b|\bpiani\b|verdieping|bouwlagen|kondygnac|podlaz|\bkat ?(say|aded)|\betaj|'
                     r'kerros|vaning|etasje|korrus|\blantai|so ?tang|οροφ|этаж|поверх|(عدد )?(ال)?(ادوار|طوابق)|طبقات|קומות|层数|樓層|楼层|階数|층수|ชั้น')
_NO_HEIGHT = re.compile(r'\b(min|base|ground|terrain|elev\w*|eave|under|below|area|sqft|sqm|shape|width|length|id|source|date|year|type|code|quality|name|gfa|class)\b|'
                        r'مساحه|مصدر|تاريخ|基底|面积')


class ToolError(Exception):
    """A problem the user can fix."""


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
    return out, transformation(layer, out)


def transformation(layer, sr):
    """The datum transformation from this layer to a coordinate system, '' when none is needed. Every layer has its own."""
    about = arcpy.Describe(layer)
    names = arcpy.ListTransformations(about.spatialReference, sr, about.extent)
    return names[0] if names else ''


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


def read_landuse(layer, field, uses, sr, transform, progress):
    """All pieces of land: ids in the layer, names, numbers of their uses, and shapes. `uses` is {name: use code}."""
    names = coded_names(layer).get(field, {})
    codes = {c: i for i, c in enumerate(classify.load_uses())}
    oid, text, shapes = _read(layer, [field], sr, transform, progress, lambda row: class_text(row[0], names))
    if not oid:
        raise ToolError('The land use layer has no polygons to read.')
    use = np.array([codes.get(uses.get(name), codes['UNKNOWN']) for name in text])
    return np.array(oid, dtype=np.int64), text, use, shapes


def read_buildings(layer, field, unit, sr, progress):
    """The buildings of the user: ids, shapes, heights in metres and floors, NaN where they are not known."""
    oid, value, shapes = _read(layer, [field] if field else [], sr, transformation(layer, sr), progress,
                               lambda row: _number(row[0]) if field else np.nan)
    if not oid:
        raise ToolError('The buildings layer has no polygons to read.')
    value = np.array(value, dtype=np.float64)
    value[~(value > 0)] = np.nan
    empty = np.full(len(oid), np.nan)
    if unit == FLOORS:
        return oid, shapes, empty, value
    return oid, shapes, value * (FOOT if unit == FEET else 1.0), empty


def _read(layer, fields, sr, transform, progress, use):
    """Ids, one value from `use(row)`, and the shapes of all polygons that have an area."""
    oid, value, shapes, area, doubt, last = [], [], [], [], [], None
    total = float(max(int(arcpy.management.GetCount(layer)[0]), 1))
    view = {'spatial_reference': sr, 'datum_transformation': transform or None}
    with arcpy.da.SearchCursor(layer, ['OID@', 'SHAPE@WKB', 'SHAPE@AREA', 'SHAPE@XY'] + fields, **view) as rows:
        for i, row in enumerate(rows):
            if i % 20000 == 0:
                progress(i / total)
            if not row[2]:
                continue
            # A shape without an area has no outline here, and the cursor still shows the area and the place of the row before it.
            if row[1] is None and row[2:4] == last:
                doubt.append(len(oid))
            last = row[2:4]
            oid.append(row[0])
            shapes.append(row[1])
            area.append(abs(row[2]))
            value.append(use(row[4:]))
    if doubt:
        real = _with_area(layer, [oid[i] for i in doubt], view, lambda: progress(1.0))
        flat = {i for i in doubt if oid[i] not in real}
        oid, value, shapes, area = ([v for i, v in enumerate(column) if i not in flat] for column in (oid, value, shapes, area))
    polygons = Polygons.from_wkb(shapes)
    area = np.array(area)
    other = {oid[i]: i for i in np.flatnonzero(np.abs(polygons.area - area) > 0.1 + 1e-4 * area).tolist()}
    if other:
        for k, shape in _rows_again(layer, sorted(other), view):
            shapes[other[k]] = _outline(shape)
        polygons = Polygons.from_wkb(shapes)
    whole = np.bincount(polygons.owner, minlength=polygons.n) > 0
    if not whole.all():             # specks of a few square centimetres, for which ArcGIS gives no outline
        oid, value = ([v for v, k in zip(column, whole) if k] for column in (oid, value))
        polygons = polygons.select(whole)
    return oid, value, polygons


def _rows_again(layer, oids, view, many=500):
    """The id and the shape of these rows. No others are touched, since a damaged shape can stop ArcGIS Pro itself here."""
    name = arcpy.AddFieldDelimiters(layer, arcpy.Describe(layer).OIDFieldName)
    for i in range(0, len(oids), many):
        where = '%s IN (%s)' % (name, ', '.join(str(k) for k in oids[i:i + many]))
        with arcpy.da.SearchCursor(layer, ['OID@', 'SHAPE@'], where, **view) as rows:
            for row in rows:
                yield row


def _with_area(layer, oids, view, alive):
    """The ids of those rows that are more than a line. Only the text of a shape is safe to read for them: for a line ArcGIS gives its
    corners as they are, or raises an error. Every row gets a cursor of its own, since in a layer in the memory of ArcGIS a line
    that comes after another shape can stop ArcGIS Pro itself."""
    name, real = arcpy.AddFieldDelimiters(layer, arcpy.Describe(layer).OIDFieldName), set()
    for i, oid in enumerate(oids):
        if i % 500 == 0:
            alive()
        try:
            with arcpy.da.SearchCursor(layer, ['SHAPE@JSON'], '%s = %d' % (name, oid), **view) as rows:
                text = next(rows, (None,))[0]
        except RuntimeError:
            continue
        shape = json.loads(text) if text else {'rings': []}
        if 'curveRings' in shape or abs(_ring_area(shape)) > 1e-4:
            real.add(oid)
    return real


def _ring_area(shape):
    """The area inside the rings of a shape as ArcGIS writes them, below zero when they run the wrong way round."""
    corners = [np.array([p[:2] for p in ring]) - ring[0][:2] for ring in shape['rings']]
    return sum((r[1:, 0] * r[:-1, 1] - r[:-1, 0] * r[1:, 1]).sum() for r in corners) / 2


def _outline(shape):
    """WKB of a shape that the fast reading did not give, or not right.

    WKB knows no curves and draws one straight line instead, so a curve becomes many short lines. Outlines may run the wrong way
    round, as some programs write them. For a single ring that does not matter. With more of them ArcGIS has to sort them again.
    """
    wkb = shape.WKB
    if wkb is not None and not shape.hasCurves and len(list(rings(wkb))) == 1:
        return wkb
    if shape.area < 0 or wkb is None:
        shape = arcpy.AsShape(json.loads(shape.JSON), True)
    return shape.densify('DISTANCE', 1e6, CURVE).WKB


def _number(value):
    """A number, also from text such as "12,5 m". NaN when there is none."""
    if isinstance(value, (int, float)):
        return float(value)
    found = re.match(r'\s*(\d+(?:[.,]\d+)?)', str(value)) if value else None
    return float(found.group(1).replace(',', '.')) if found else np.nan


def height_field(layer):
    """The field of a buildings layer that holds heights, or else the number of floors, and its unit. (None, METRES) without one."""
    try:
        fields = [f for f in arcpy.ListFields(layer) if f.type in ('Double', 'Single', 'SmallInteger', 'Integer', 'String')]
        title = lambda f: words.normalise(re.sub('(?<=[a-z])(?=[A-Z])', ' ', f.name) + ' ' + f.aliasName)
        fields = [(f, title(f)) for f in fields]
        fields = [(f, t, bool(_HEIGHT.search(t))) for f, t in fields
                  if (_HEIGHT.search(t) or _FLOORS.search(t)) and not _NO_HEIGHT.search(t)][:20]
        if not fields:
            return None, METRES
        seen = [[] for _ in fields]
        with arcpy.da.SearchCursor(layer, [f.name for f, _, _ in fields]) as rows:
            for i, row in enumerate(rows):
                if i >= 20000:
                    break
                for values, v in zip(seen, row):
                    values.append(_number(v))
        about = arcpy.Describe(layer).spatialReference
    except (OSError, RuntimeError):
        return None, METRES
    best = (0.0, None, METRES)
    for (f, t, tall), values in zip(fields, seen):
        values = np.array(values, dtype=np.float64)
        good = values[values > 0]
        if not len(good) or not (1 if not tall else 2) <= np.median(good) <= (100 if not tall else 600):
            continue
        score = len(good) / float(len(values)) * (1.0 if tall else 0.6)
        if score > best[0]:
            best = score, f.name, _unit(t, good, about) if tall else FLOORS
    return best[1], best[2]


def _unit(title, values, sr):
    """Unit of the heights in a field: from its name, else from the unit of the layer, else metres."""
    if re.search(r'\b(ft|feet|foot)\b', title):
        return FEET
    if re.search(r'\b(m|mt|mtr|metres?|meters?|metros?|cm)\b|متر', title):
        return METRES
    return FEET if 'foot' in (sr.linearUnitName or '').lower() and np.median(values) > 8 else METRES
