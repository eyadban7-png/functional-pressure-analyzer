"""Unusual shapes and layers, read the way ArcGIS stores them, and the progress bar. Needs the Python of ArcGIS Pro."""
import datetime
import importlib.machinery
import importlib.util
import json
import math
import os
import types

import pytest

arcpy = pytest.importorskip('arcpy')

from fpa import layers, run  # noqa: E402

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
    settings = run.Settings(path, 'LANDUSE', {'Commercial': 'RETAIL'}, 'memory')
    sr, transform = run.working_crs(path)
    return run.read_landuse(settings, sr, transform, lambda v: None)


def test_curved_edges_are_followed():
    """A half circle, a full circle and a square in one layer. The circles have no straight side to stand for them."""
    half = '{"curveRings":[[[%f,%f],{"c":[[%f,%f],[%f,%f]]},[%f,%f]]],"spatialReference":{"wkid":%d}}' % (
        X, Y, X + 200, Y, X + 100, Y + 100, X, Y, UTM)
    full = '{"curveRings":[[[%f,%f],{"a":[[%f,%f],[%f,%f],0,1]}]],"spatialReference":{"wkid":%d}}' % (
        X + 500, Y, X + 500, Y, X + 450, Y, UTM)
    oid, _, _, shapes, parcels = read(layer('curves', [half, full, [ring(X + 700, Y, 100)]]))
    assert len(oid) == len(shapes) == parcels.n == 3
    assert parcels.area == pytest.approx([math.pi * 100 ** 2 / 2, math.pi * 50 ** 2, 100 ** 2], rel=2e-3)
    assert parcels.x[1] == pytest.approx(X + 450, abs=0.5)


@pytest.mark.parametrize('options', [{}, {'has_z': 'ENABLED'}, {'has_m': 'ENABLED'},
                                     {'has_z': 'ENABLED', 'has_m': 'ENABLED'}])
def test_holes_parts_and_missing_shapes(options):
    """Shapes may have holes, several parts, heights and measures. A row without a shape is passed over."""
    path = layer('parts', [[ring(X, Y, 100), ring(X + 25, Y + 25, 50, hole=True)], None,
                           [ring(X + 300, Y, 100), ring(X + 500, Y, 50)]], **options)
    oid, text, use, shapes, parcels = read(path)
    assert parcels.area == pytest.approx([7500, 12500], abs=0.01) and oid.tolist() == [1, 3]
    assert text == ['Commercial'] * 2 and len(use) == 2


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
    names = run.coded_names(coded)
    assert names['KIND'] == {10: 'Commercial', 20: 'Industrial', 30: 'Residential'}
    assert names['DETAIL'] == {1: 'مطاعم', 2: 'مستودعات', 3: 'حديقة'}
    assert dict(run.class_values(coded, 'KIND')) == {'Commercial': 4, 'Industrial': 4, 'Residential': 4}
    assert dict(run.class_values(coded, 'DETAIL')) == {'مطاعم': 4, 'مستودعات': 4, 'حديقة': 4}
    assert run.landuse_field(coded) in ('KIND', 'DETAIL')
    assert run.coded_names('memory/not_there') == {}


def test_names_behind_codes_with_a_joined_table(coded):
    table = arcpy.management.CreateTable('memory', 'owners')[0]
    arcpy.management.AddField(table, 'CODE', 'SHORT')
    shown = arcpy.management.MakeFeatureLayer(coded, 'joined plots')[0]
    arcpy.management.AddJoin(shown, 'KIND', table, 'CODE')
    assert run.coded_names(shown)['Plots.DETAIL'][1] == 'مطاعم'
    assert dict(run.class_values(shown, 'Plots.KIND')) == {'Commercial': 4, 'Industrial': 4, 'Residential': 4}


def test_labels_never_break_in_the_middle_of_a_number():
    for label in layers.zone_labels() + layers.building_labels():
        breaks = label['maplexLabelPlacementProperties']['labelStackingProperties']['separators']
        assert [b['separator'] for b in breaks] in ([], [' '])


def test_a_click_on_a_building_is_answered_by_the_building(tmp_path):
    """ArcGIS answers a click for the topmost layer, so the buildings must lie above the zones that surround them."""
    office = types.SimpleNamespace(code='OFFICE', name='Offices', color='#1F78E0')
    paths = {k: str(tmp_path / k) for k in ('zones', 'buildings', 'density', 'index', 'landuse')}
    result = {'layers': dict(paths, sector_density={'OFFICE': str(tmp_path / 'jobs_office.tif')}), 'sectors': [office],
              'fields': {k: [('USE', 'TEXT', 'Use', 20, None)] for k in ('zones', 'buildings', 'landuse')},
              'date': datetime.datetime(2026, 12, 25, 20, 43)}
    with open(layers.write(result, str(tmp_path / 'all.lyrx')), encoding='utf-8') as f:
        made = json.load(f)['layerDefinitions']
    names = {one['uRI']: one['name'] for one in made}
    assert [names[u] for u in made[0]['layers']] == ['Buildings: use, height and jobs', 'Functional pressure zones',
                                                     'Job heat map (jobs per hectare)', 'More detail']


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
