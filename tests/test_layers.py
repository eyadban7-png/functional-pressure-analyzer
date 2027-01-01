"""Unusual shapes and layers, read the way ArcGIS stores them, and the progress bar. Needs the Python of ArcGIS Pro."""
import datetime
import importlib.machinery
import importlib.util
import json
import math
import os
import types

import numpy as np
import pytest

arcpy = pytest.importorskip('arcpy')

from fpa import inputs, layers, report, run  # noqa: E402
from fpa.shapes import Polygons, rings_to_wkb  # noqa: E402

X, Y = 520000.0, 2380000.0
UTM = 32637


def ring(x, y, side, hole=False):
    points = [(x, y), (x, y + side), (x + side, y + side), (x + side, y), (x, y)]
    return points[::-1] if hole else points


def layer(name, shapes, use='Commercial', epsg=UTM, **options):
    """A polygon layer in memory. `shapes` holds Esri JSON, or lists of rings."""
    arcpy.env.overwriteOutput = True
    sr = arcpy.SpatialReference(epsg)
    path = arcpy.management.CreateFeatureclass('memory', name, 'POLYGON', spatial_reference=sr, **options)[0]
    arcpy.management.AddField(path, 'LANDUSE', 'TEXT', field_length=60)
    for shape in shapes:
        if shape is None:
            with arcpy.da.InsertCursor(path, ['LANDUSE']) as rows:
                rows.insertRow((use,))
        elif isinstance(shape, str):
            with arcpy.da.InsertCursor(path, ['SHAPE@JSON', 'LANDUSE']) as rows:
                rows.insertRow((shape, use))
        else:
            with arcpy.da.InsertCursor(path, ['SHAPE@', 'LANDUSE']) as rows:
                rows.insertRow((arcpy.Polygon(arcpy.Array([arcpy.Array([arcpy.Point(a, b, 7, 3) for a, b in r])
                                                           for r in shape]), sr, *(bool(options.get(k)) for k in (
                                                               'has_z', 'has_m'))), use))
    return path


def read(path):
    sr, transform = inputs.working_crs(path)
    return inputs.read_landuse(path, 'LANDUSE', {'Commercial': 'RETAIL'}, sr, transform, lambda v: None)


def test_curved_edges_are_followed():
    """A half circle, a full circle and a square in one layer. The circles have no straight side to stand for them."""
    half = '{"curveRings":[[[%f,%f],{"c":[[%f,%f],[%f,%f]]},[%f,%f]]],"spatialReference":{"wkid":%d}}' % (
        X, Y, X + 200, Y, X + 100, Y + 100, X, Y, UTM)
    full = '{"curveRings":[[[%f,%f],{"a":[[%f,%f],[%f,%f],0,1]}]],"spatialReference":{"wkid":%d}}' % (
        X + 500, Y, X + 500, Y, X + 450, Y, UTM)
    oid, _, _, parcels = read(layer('curves', [half, full, [ring(X + 700, Y, 100)]]))
    assert len(oid) == parcels.n == 3
    assert parcels.area == pytest.approx([math.pi * 100 ** 2 / 2, math.pi * 50 ** 2, 100 ** 2], rel=2e-3)
    assert parcels.x[1] == pytest.approx(X + 450, abs=0.5)


@pytest.mark.parametrize('options', [{}, {'has_z': 'ENABLED'}, {'has_m': 'ENABLED'},
                                     {'has_z': 'ENABLED', 'has_m': 'ENABLED'}])
def test_holes_parts_and_missing_shapes(options):
    """Shapes may have holes, several parts, heights and measures. A row without a shape is passed over."""
    path = layer('parts', [[ring(X, Y, 100), ring(X + 25, Y + 25, 50, hole=True)], None,
                           [ring(X + 300, Y, 100), ring(X + 500, Y, 50)]], **options)
    oid, text, use, parcels = read(path)
    assert parcels.area == pytest.approx([7500, 12500], abs=0.01) and oid.tolist() == [1, 3]
    assert text == ['Commercial'] * 2 and len(use) == 2


def test_damaged_outlines(monkeypatch):
    """Outlines that run the wrong way round are read, and land without an area is passed over without a fault."""
    square = np.array([[0, 0], [40, 0], [40, 30], [0, 30]], dtype=float)
    hole = np.array([[10, 10], [10, 20], [20, 20], [20, 10]], dtype=float)
    back = lambda r, x=0: r[::-1] + [x, 0]
    flat = np.array([[0, 0], [40, 0], [80, 0]], dtype=float)
    speck = np.array([[.2796, .6976], [.1512, 1.1832], [.1506, 1.1704]])[::-1]
    shapes = {'whole': [[square]], 'turned': [[back(square)]], 'flat': [[flat]], 'speck': [[speck]],
              'three': [[square], [back(square, 100)], [back(square, 200), back(hole, 200)]],
              'nothing': [[square], [back(square, 100)]], 'last': [[square]],
              'as large': [[back(square)]], 'as large, elsewhere': [[back(square, 500)]], 'same place, other use': [[back(square, 500)]],
              'flat after it': [[flat]], 'end': [[back(square, 900)]]}
    path = layer('damaged', [])
    with arcpy.da.InsertCursor(path, ['SHAPE@WKB', 'LANDUSE']) as rows:
        for name, parts in shapes.items():
            rows.insertRow((rings_to_wkb([[r + [X, Y] for r in part] for part in parts]), name))
    oid, text, _, parcels = read(path)
    assert dict(zip(text, np.round(parcels.area, 1).tolist())) == {
        'whole': 1200, 'turned': 1200, 'three': 3500, 'last': 1200, 'as large': 1200, 'as large, elsewhere': 1200,
        'same place, other use': 1200, 'end': 1200}
    assert oid.tolist() == [1, 2, 5, 7, 8, 9, 10, 12]
    # A line that comes after another shape stops ArcGIS itself in about every third reading, so the text of each shape is read alone.
    cursor, seen = arcpy.da.SearchCursor, []

    def alone(table, fields, where=None, **view):
        if 'SHAPE@JSON' in fields:
            seen.append(sum(1 for _ in cursor(table, ['OID@'], where)))
        return cursor(table, fields, where, **view)
    monkeypatch.setattr(arcpy.da, 'SearchCursor', alone)
    for _ in range(5):
        assert read(path)[0].tolist() == oid.tolist()
    assert len(seen) >= 5 and set(seen) == {1}


def test_a_fault_leaves_no_results_behind(tmp_path, monkeypatch):
    """The user sees the fault itself, and no folder with half of the results, also when the fault comes while a table is open."""
    def fails(s, say, step, made):
        folder = tmp_path / 'FunctionalPressure_1'
        folder.mkdir()
        made.append(str(folder))
        gdb = arcpy.management.CreateFileGDB(str(folder), 'Results.gdb')[0]
        path = run.make_features(gdb, 'Buildings', run.BUILDING_FIELDS[:1], arcpy.SpatialReference(UTM))
        with arcpy.da.InsertCursor(path, ['SHAPE@WKB', run.BUILDING_FIELDS[0][0]]) as rows:
            rows.insertRow((rings_to_wkb([[np.array([[X, Y], [X + 9, Y], [X, Y + 9]])]]), 'Shops'))
            raise ValueError('a fault')
    monkeypatch.setattr(run, '_run', fails)
    with pytest.raises(ValueError, match='a fault'):
        run.run(types.SimpleNamespace(folder=str(tmp_path)), print, lambda *a: print)
    assert not list(tmp_path.iterdir())


@pytest.fixture(scope='module')
def coded(tmp_path_factory):
    """A layer whose main use is a subtype and whose detailed use is a number with a list of names (a domain)."""
    folder = str(tmp_path_factory.mktemp('coded'))
    gdb = arcpy.management.CreateFileGDB(folder, 'coded.gdb')[0]
    path = arcpy.management.CreateFeatureclass(gdb, 'Plots', 'POLYGON', spatial_reference=arcpy.SpatialReference(UTM))[0]
    arcpy.management.AddField(path, 'KIND', 'SHORT')
    arcpy.management.AddField(path, 'DETAIL', 'SHORT')
    arcpy.management.CreateDomain(gdb, 'Details', '', 'SHORT', 'CODED')
    for code, name in ((1, 'مطاعم'), (2, 'مستودعات'), (3, 'حديقة')):
        arcpy.management.AddCodedValueToDomain(gdb, 'Details', code, name)
    arcpy.management.AssignDomainToField(path, 'DETAIL', 'Details')
    arcpy.management.SetSubtypeField(path, 'KIND')
    for code, name in ((10, 'Commercial'), (20, 'Industrial'), (30, 'Residential')):
        arcpy.management.AddSubtype(path, code, name)
    with arcpy.da.InsertCursor(path, ['SHAPE@', 'KIND', 'DETAIL']) as rows:
        for i in range(12):
            square = arcpy.Polygon(arcpy.Array([arcpy.Point(*p) for p in ring(X + 200 * i, Y, 100)]), arcpy.SpatialReference(UTM))
            rows.insertRow((square, (10, 20, 30)[i % 3], i % 3 + 1))
    return path


def test_names_behind_codes(coded):
    names = inputs.coded_names(coded)
    assert names['KIND'] == {10: 'Commercial', 20: 'Industrial', 30: 'Residential'}
    assert names['DETAIL'] == {1: 'مطاعم', 2: 'مستودعات', 3: 'حديقة'}
    assert dict(inputs.class_values(coded, 'KIND')) == {'Commercial': 4, 'Industrial': 4, 'Residential': 4}
    assert dict(inputs.class_values(coded, 'DETAIL')) == {'مطاعم': 4, 'مستودعات': 4, 'حديقة': 4}
    assert inputs.landuse_field(coded) in ('KIND', 'DETAIL')
    assert inputs.coded_names('memory/not_there') == {}


def test_names_behind_codes_with_a_joined_table(coded):
    table = arcpy.management.CreateTable('memory', 'owners')[0]
    arcpy.management.AddField(table, 'CODE', 'SHORT')
    shown = arcpy.management.MakeFeatureLayer(coded, 'joined plots')[0]
    arcpy.management.AddJoin(shown, 'KIND', table, 'CODE')
    assert inputs.coded_names(shown)['Plots.DETAIL'][1] == 'مطاعم'
    assert dict(inputs.class_values(shown, 'Plots.KIND')) == {'Commercial': 4, 'Industrial': 4, 'Residential': 4}


def test_labels_never_break_in_the_middle_of_a_number():
    for label in layers.zone_labels() + layers.building_labels():
        breaks = label['maplexLabelPlacementProperties']['labelStackingProperties']['separators']
        assert [b['separator'] for b in breaks] == [' ']        # with an empty list ArcGIS breaks at commas
    assert ' ' not in layers.zone_labels()[0]['expression'].split('"')[1] and 'Replace(' in layers.zone_labels()[0]['expression']


def a_result(tmp_path):
    office = types.SimpleNamespace(code='OFFICE', name='Offices', color='#1F78E0')
    paths = {k: str(tmp_path / k) for k in ('zones', 'borders', 'buildings', 'density', 'index', 'landuse')}
    result = {'layers': dict(paths, sector_density={'OFFICE': str(tmp_path / 'jobs_office.tif')}), 'sectors': [office],
              'fields': {k: [('USE', 'TEXT', 'Use', 20, None)] for k in ('zones', 'buildings', 'landuse')},
              'uses': ['Offices', run.NO_JOBS, run.NOT_KNOWN, run.OUTSIDE],
              'date': datetime.datetime(2026, 12, 25, 20, 43), 'epsg': UTM, 'extent': [X, Y, X + 9000, Y + 5000],
              'zones': [{'no': 1, 'rings': [[ring(X + 1000, Y + 1000, 800)]], 'area_ha': 64.0}]}
    return result


def test_large_buildings_on_empty_land_are_listed():
    """They show where the layer is out of date. Homes have no jobs either, but nothing is wrong with them."""
    text = ['Vacant', 'Vacant', 'Residential', 'Park', 'Offices', 'أرض فضاء', 'Vacant']
    side = np.array([30.0, 40, 40, 20, 40, 30, 10])
    xy = np.concatenate([np.array(ring(X + 100 * i, Y, v)[:4], dtype=float) for i, v in enumerate(side)])
    built = Polygons(xy, np.arange(8) * 4, np.arange(7), 7)
    town = types.SimpleNamespace(shapes=built, part=np.ones(7), empty=np.zeros(7, dtype=bool))
    table = {'home': np.arange(7), 'jobs': np.array([0, 0, 0, 0, 90.0, 0, 0]), 'floors': np.array([10.0, 2, 9, 3, 9, 4, 9]),
             'height': np.array([38.0, 8, 30, 12, 36, 14, 30])}
    rows = run._on_open_land(text, town, table)
    assert [(r['name'], r['buildings'], r['floor_area'], r['height']) for r in rows] == [
        ('Vacant', 2, 12200.0, 38.0), ('أرض فضاء', 1, 3600.0, 14.0), ('Park', 1, 1200.0, 12.0)]
    assert rows[0]['x'] == pytest.approx(X + 15, abs=0.1)
    page = report._check({'built': rows, 'epsg': UTM})
    assert 'Worth checking' in page and '38 m high' in page and report._check({'built': []}) == ''


def test_a_click_on_a_building_is_answered_by_the_building(tmp_path):
    """ArcGIS answers a click for the topmost layer, so the buildings must lie above the zones that surround them. Only the
    borders of the zones lie above the buildings, and they let every click through."""
    with open(layers.write(a_result(tmp_path), str(tmp_path / 'all.lyrx')), encoding='utf-8') as f:
        made = json.load(f)['layerDefinitions']
    by_place = {one['uRI']: one for one in made}
    shown = [by_place[u] for u in made[0]['layers']]
    assert [v['name'] for v in shown] == ['Zone borders', 'All buildings: use, height and jobs', 'Functional pressure zones',
                                          'Job heat map (jobs per hectare)', 'More detail']
    assert not shown[0]['showPopups'] and not shown[0]['selectable'] and shown[1]['showPopups'] and shown[2]['showPopups']


@pytest.mark.parametrize('width, height, far', [(15000, 13000, 20000), (2000, 2000, 5000), (150, 100, 1000), (90000, 60000, 20000)])
def test_every_scale_has_exactly_one_look(tmp_path, width, height, far):
    """From far away the heat map is seen with a trace of all buildings, from close by the buildings in their colours. The whole
    area always fits on a map that still shows the heat map."""
    result = dict(a_result(tmp_path), extent=[X, Y, X + width, Y + height])
    with open(layers.write(result, str(tmp_path / 'all.lyrx')), encoding='utf-8') as f:
        made = {one['name']: one for one in json.load(f)['layerDefinitions']}
    assert made['Job heat map (jobs per hectare)']['maxScale'] == far
    for name in ('All buildings: use, height and jobs', 'Functional pressure zones'):
        for one in made[name]['renderer']['groups'][0]['classes']:
            looks = sorted((v['maxScale'], v['minScale'] or math.inf) for v in [one['symbol']] + one['alternateSymbols'])
            assert looks[0][0] == 0 and looks[-1][1] == math.inf and [a[1] for a in looks[:-1]] == [b[0] for b in looks[1:]]
            assert far in [v[0] for v in looks]


def test_the_city_in_3d(tmp_path):
    """Every building stands as high as it is, and the camera looks at the busiest zone."""
    result = a_result(tmp_path)
    with open(layers.write_scene(result, str(tmp_path / 'city.mapx')), encoding='utf-8') as f:
        made = json.load(f)
    scene, (buildings, zones, heat) = made['mapDefinition'], made['layerDefinitions']
    assert scene['name'] == result['scene'] == 'City in 3D 2026-12-25 20:43' and scene['mapType'] == 'Scene'
    assert scene['layers'] == [v['uRI'] for v in (buildings, zones, heat)]
    assert buildings['extrusion']['extrusionExpression'] == '[HEIGHT_M]'
    camera = scene['defaultCamera']
    assert camera['x'] == X + 1400 and Y - 3000 < camera['y'] < Y + 1400 and camera['z'] > 500
    # The middle of the picture is the middle of the zone.
    ahead = camera['z'] / math.tan(math.radians(-camera['pitch']))
    assert abs(camera['y'] + ahead - (Y + 1400)) < 0.15 * ahead
    assert [b['name'] for b in scene['bookmarks']] == ['Whole city', 'Zone 1'] and scene['bookmarks'][1]['camera'] == camera
    result['zones'] = []
    with open(layers.write_scene(result, str(tmp_path / 'city.mapx')), encoding='utf-8') as f:
        assert len(json.load(f)['mapDefinition']['bookmarks']) == 1


def buildings_layer(name, fields, rows, epsg=UTM):
    """Squares of 10 m side with some fields: (name, type, alias)."""
    arcpy.env.overwriteOutput = True
    sr = arcpy.SpatialReference(epsg)
    path = arcpy.management.CreateFeatureclass('memory', name, 'POLYGON', spatial_reference=sr)[0]
    for field, kind, alias in fields:
        arcpy.management.AddField(path, field, kind, field_alias=alias)
    with arcpy.da.InsertCursor(path, ['SHAPE@'] + [f[0] for f in fields]) as cursor:
        for i, row in enumerate(rows):
            cursor.insertRow((arcpy.Polygon(arcpy.Array([arcpy.Point(*p) for p in ring(X + 20 * i, Y, 10)]), sr),) + tuple(row))
    return path


@pytest.mark.parametrize('fields, rows, found', [
    ([('HEIGHT_M', 'DOUBLE', '')], [(12.0,), (30.0,)], ('HEIGHT_M', inputs.METRES)),
    ([('Shape_Hgt', 'DOUBLE', ''), ('BLDG_HEIGHT_FT', 'DOUBLE', '')], [(None, 40.0), (None, 90.0)], ('BLDG_HEIGHT_FT', inputs.FEET)),
    ([('F1', 'SHORT', 'عدد الأدوار'), ('ID', 'LONG', '')], [(3, 1), (4, 2)], ('F1', inputs.FLOORS)),
    ([('F2', 'TEXT', 'ارتفاع المبنى')], [('12,5 م',), ('9 م',)], ('F2', inputs.METRES)),
    ([('floors', 'SHORT', ''), ('height', 'SINGLE', '')], [(3, 10.0), (5, 17.0)], ('height', inputs.METRES)),
    ([('floors', 'SHORT', ''), ('height', 'SINGLE', '')], [(3, 0.0), (5, None)], ('floors', inputs.FLOORS)),
    ([('NumStories', 'LONG', '')], [(1,), (2,)], ('NumStories', inputs.FLOORS)),
    ([('Hauteur', 'DOUBLE', '')], [(8.0,), (11.0,)], ('Hauteur', inputs.METRES)),
    ([('HEIGHT', 'LONG', '')], [(1001,), (1002,)], (None, inputs.METRES)),                   # numbers of something else
    ([('GROUND_HEIGHT', 'DOUBLE', ''), ('NAME', 'TEXT', '')], [(12.0, 'a'), (13.0, 'b')], (None, inputs.METRES))])
def test_the_field_with_the_heights_is_found(fields, rows, found):
    assert inputs.height_field(buildings_layer('own', fields, rows)) == found


def test_the_buildings_of_the_user_are_read():
    path = buildings_layer('own', [('H', 'TEXT', '')], [('12,5 m',), (None,), ('0',), ('9',)])
    sr, transform = inputs.working_crs(path)
    read = lambda field, unit: inputs.read_buildings(path, field, unit, sr, lambda v: None)
    oid, shapes, height, floors = read('H', inputs.METRES)
    assert oid == [1, 2, 3, 4] and shapes.area == pytest.approx(100, abs=0.01) and (floors != floors).all()
    assert [v if v == v else None for v in height.tolist()] == [12.5, None, None, 9]
    assert read('H', inputs.FEET)[2][0] == pytest.approx(3.81)
    assert read('H', inputs.FLOORS)[3][0] == 12.5 and read(None, None)[2].shape == (4,)
    empty = buildings_layer('nothing', [('H', 'DOUBLE', '')], [])
    with pytest.raises(inputs.ToolError):
        inputs.read_buildings(empty, 'H', inputs.METRES, sr, lambda v: None)


def test_the_buildings_may_be_on_another_datum_than_the_land():
    """The land on an old datum needs a transformation that does not fit the buildings on the new one, and the other way round."""
    place = arcpy.PointGeometry(arcpy.Point(552900, 4182700), arcpy.SpatialReference(26910)).projectAs(
        arcpy.SpatialReference(32610), 'WGS_1984_(ITRF00)_To_NAD_1983').firstPoint
    x, y = place.X, place.Y
    old = layer('old', [[ring(552900, 4182700, 50)]], epsg=26910)
    new = layer('new', [[ring(x, y, 50)]], epsg=32610)
    for land, houses in ((old, new), (new, old), (old, old), (new, new)):
        sr = inputs.working_crs(land)[0]
        shapes = inputs.read_buildings(houses, None, None, sr, lambda v: None)[1]
        assert sr.factoryCode == 32610 and shapes.x[0] == pytest.approx(x + 25, abs=0.05) and shapes.y[0] == pytest.approx(y + 25, abs=0.05)


def test_a_long_step_says_how_long_it_still_takes(monkeypatch):
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(run.__file__))), 'FunctionalPressureAnalyzer.pyt')
    loader = importlib.machinery.SourceFileLoader('toolbox', path)
    toolbox = importlib.util.module_from_spec(importlib.util.spec_from_loader('toolbox', loader))
    loader.exec_module(toolbox)
    shown, places, clock = [], [], [1000.0]
    monkeypatch.setattr(toolbox, 'arcpy', types.SimpleNamespace(
        env=types.SimpleNamespace(isCancelled=False), SetProgressor=lambda kind, text, *_: shown.append(text),
        SetProgressorPosition=places.append))
    monkeypatch.setattr(toolbox, 'time', types.SimpleNamespace(time=lambda: clock[0]))
    show = toolbox._stage(types.SimpleNamespace(addMessage=lambda text: None), 3, 'Looking')
    for wait, part in ((100, 0), (10, 0.02), (90, 0.1), (400, 0.5), (400, 0.9), (100, 1)):     # the first wait is no work
        clock[0] += wait
        show(part)
    assert shown == ['Looking', 'Looking', 'Looking', 'Looking: about 15 minutes left', 'Looking: about 8 minutes left',
                     'Looking: about 2 minutes left', 'Looking']
    assert places == sorted(places) and places[0] == sum(run.STEPS[:2]) and places[-1] == sum(run.STEPS[:3])
