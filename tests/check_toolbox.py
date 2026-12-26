"""Runs the toolbox the way a user would, on part of the sample data, and checks what comes out.

    python check_toolbox.py <folder for the results> [case number]

Needs the Python of ArcGIS Pro and an internet connection. Without a number all cases run.
"""
import os
import sys
import time

import arcpy

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Not named TOOLBOX: arcpy 3.0 then reports that the toolbox file was not found.
TOOL_FILE = next(p for p in (os.path.join(HERE, d, 'FunctionalPressureAnalyzer.pyt') for d in (
    'tool', 'Functional Pressure Analyzer')) if os.path.exists(p))
SAMPLE = next(p for p in (os.path.join(HERE, d, 'San_Francisco.gdb', 'Land_Use_2023') for d in (
    'package/sample', 'Sample data')) if arcpy.Exists(p))


def downtown():
    """Layer of the sample with only the parcels of a 2 km square selected, as in a map."""
    x, y, half = 552600, 4182300, 1000
    corners = arcpy.Array([arcpy.Point(x + a * half, y + b * half) for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1))])
    if arcpy.Exists('parcels'):
        arcpy.management.Delete('parcels')
    layer = arcpy.management.MakeFeatureLayer(SAMPLE, 'parcels')[0]
    arcpy.management.SelectLayerByLocation(layer, 'HAVE_THEIR_CENTER_IN',
                                           arcpy.Polygon(corners, arcpy.SpatialReference(26910)))
    return layer


def run(folder, field=None, **options):
    started = time.time()
    result = arcpy.fpa.AnalyzeFunctionalPressure(downtown(), field, folder=folder, open_report=False, **options)
    buildings, zones, heat, report = (result.getOutput(i) for i in range(4))
    gdb = os.path.dirname(buildings)
    uses = {r[0]: r[1] for r in arcpy.da.SearchCursor(os.path.join(gdb, 'Use_Summary'), ['USE', 'JOBS'])}
    rows = [r for r in arcpy.da.SearchCursor(buildings, ['USE', 'HEIGHT_M', 'FLOORS', 'JOBS', 'HEIGHT_FROM', 'SHAPE_FROM'])]
    found = [r for r in arcpy.da.SearchCursor(zones, ['ZONE_CLASS', 'JOBS', 'AREA_HA'])]
    jobs = sum(r[3] for r in rows)
    assert os.path.getsize(report) > 100000 and arcpy.Exists(heat)
    shown = arcpy.mp.LayerFile(os.path.join(os.path.dirname(gdb), 'Functional Pressure.lyrx')).listLayers()
    assert len(shown) > 5 and not any(l.isBroken for l in shown), 'a layer has lost its data'
    assert abs(sum(uses.values()) - jobs) < 1, 'the table of uses and the buildings differ'
    assert all(r[0] and r[1] > 0 and r[2] >= 1 and r[3] >= 0 and r[4] and r[5] for r in rows), 'a building is not complete'
    print('%s %s: %d jobs in %d buildings, %d zones, %.0f s' % (field, sorted(options), jobs, len(rows), len(found),
                                                               time.time() - started))
    return jobs, found, uses


def case1(folder):
    """Only the layer is given: the tool finds the field. Codes, English and Arabic names give the same estimate."""
    alone = run(folder)[0]
    code, english, arabic = (run(folder, f)[0] for f in ('LANDUSE', 'USE_EN', 'USE_AR'))
    assert max(abs(code - v) for v in (alone, english, arabic)) < 1, (alone, code, english, arabic)


def case2(folder):
    """A known total is reached exactly, and the zones do not move."""
    _, zones, _ = run(folder, 'LANDUSE')
    fixed, same, _ = run(folder, 'LANDUSE', known_total=250000)
    assert abs(fixed - 250000) < 1 and [round(z[2]) for z in zones] == [round(z[2]) for z in same]


def case3(folder):
    """A smaller share gives smaller zones."""
    _, zones, _ = run(folder, 'LANDUSE')
    _, less, _ = run(folder, 'LANDUSE', top_share=5)
    assert sum(z[2] for z in less) < 0.75 * sum(z[2] for z in zones)


def case4(folder):
    """A name corrected by the user is kept, the others are still filled in, and a name that is not there is told."""
    uses = next(v for v in arcpy.GetParameterInfo('AnalyzeFunctionalPressure_fpa') if v.name == 'names').filters[1].list
    nothing = next(u for u in uses if u.startswith('No jobs'))
    _, _, before = run(folder, 'LANDUSE')
    _, _, after = run(folder, 'LANDUSE', names=[['MIPS', nothing], ['NOT A NAME', nothing]])
    office, shops = 'Offices', 'Shops and food'
    print('   offices %d -> %d, shops %d -> %d' % (before[office], after[office], before[shops], after[shops]))
    # Buildings that stand on the land of a shop and of an office change a little: their edge on the street is shared.
    assert after[office] < 0.7 * before[office] and abs(after[shops] - before[shops]) < 0.005 * before[shops]
    assert 'NOT A NAME' in arcpy.GetMessages()


if __name__ == '__main__':
    os.makedirs(sys.argv[1], exist_ok=True)         # the form, too, only accepts a folder that exists
    arcpy.ImportToolbox(TOOL_FILE)
    picked = sys.argv[2:] or ['1', '2', '3', '4']
    for number in picked:
        globals()['case' + number](sys.argv[1])
        print('case %s passed' % number)
