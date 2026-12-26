"""Compare a finished run with counted jobs (US Census LODES, one point per census block).

    python validate_lodes.py <run folder> <blocks.csv with lon, lat, jobs>

Needs the Python of ArcGIS Pro. Prints the figures quoted in docs/VALIDATION.md.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tool'))
import arcpy
import numpy as np
from scipy.stats import spearmanr

from fpa import geo, model


def main(folder, blocks):
    gdb = os.path.join(folder, 'Results.gdb')
    setting = dict(arcpy.da.SearchCursor(os.path.join(gdb, 'Run_Settings'), ['SETTING', 'VALUE']))
    radius, share = float(setting['Smoothing distance (m)']), float(setting['Busiest part marked as zones'])
    raster = arcpy.Raster(os.path.join(folder, 'Rasters', 'Pressure_Index.tif'))
    total = arcpy.Raster(os.path.join(folder, 'Rasters', 'Job_Heat_Map.tif'))
    index = arcpy.RasterToNumPyArray(raster, nodata_to_value=0).astype(float)
    estimate = arcpy.RasterToNumPyArray(total, nodata_to_value=-1).astype(float)
    mask = estimate >= 0
    grid = model.Grid(raster.extent.XMin, raster.extent.YMax, raster.meanCellWidth, *index.shape)

    with open(blocks, encoding='utf-8') as f:
        rows = [(float(r['lon']), float(r['lat']), float(r['jobs'])) for r in csv.DictReader(f)]
    lon, lat, jobs = np.array(rows).T
    x, y = geo.lonlat_to_utm(lon, lat, raster.spatialReference.factoryCode)
    r, c, inside = grid.locate(x, y)
    inside[inside] &= mask[r[inside], c[inside]]
    counted = model.job_grid(grid, r[inside], c[inside], jobs[inside][:, None])
    actual = model.job_density(counted[0], grid, radius)
    print('counted jobs %d, %.1f%% inside the study area' % (jobs.sum(), 100 * jobs[inside].sum() / jobs.sum()))

    guess = sum(v for (v,) in arcpy.da.SearchCursor(os.path.join(gdb, 'Buildings'), ['JOBS']))
    print('estimated jobs %d, %.2f times the counted jobs' % (guess, guess / jobs[inside].sum()))
    on = mask & ((actual > 0) | (index > 0))
    print('rank correlation with counted job density: index %.2f, estimated density %.2f' % (
        spearmanr(index[on], actual[on])[0], spearmanr(estimate[on], actual[on])[0]))

    label = np.zeros(grid.shape, dtype=int)
    kinds = {}
    with arcpy.da.SearchCursor(os.path.join(gdb, 'Pressure_Zones'), ['SHAPE@', 'ZONE_NO', 'ZONE_CLASS', 'JOBS']) as cur:
        for shape, no, kind, n in cur:
            kinds[no] = (kind, n)
            for part in shape:
                ring, rings = [], []
                for p in part:
                    if p is None:
                        rings.append(np.array(ring))
                        ring = []
                    else:
                        ring.append((p.X, p.Y))
                rings.append(np.array(ring))
                start = np.r_[0, np.cumsum([len(q) for q in rings])]
                _, a, b0, b1 = grid.spans(np.vstack(rings), start, np.zeros(len(rings), dtype=int))
                for i, j0, j1 in zip(a, b0, b1):
                    label[i, j0:j1] = no
    zone = label > 0
    have = counted[0][zone].sum() / counted[0].sum()
    best, _ = model.top_cells(actual, mask, zone.sum() / float((mask & (actual > 0)).sum()))
    print('zones: %.1f%% of the study area, %.1f%% of the counted jobs (the best possible with this area: %.1f%%)' % (
        100.0 * zone.sum() / mask.sum(), 100 * have, 100 * counted[0][best].sum() / counted[0].sum()))
    top, _ = model.top_cells(actual, mask, share)
    print('overlap of zones with the densest %d%% of cells by counted jobs: %.2f (Jaccard), %.0f%% of zone area' % (
        round(100 * share), model.jaccard(zone, top), 100.0 * (zone & top).sum() / zone.sum()))
    actual_label, n = model.connect(top, 1)
    size = np.bincount(actual_label.ravel(), weights=counted[0].ravel(), minlength=n + 1)[1:]
    order = np.argsort(-size)[:8]
    print('largest centres by counted jobs, and the share of each that the zones cover:')
    for k in order:
        m = actual_label == k + 1
        print('   %7d jobs  %5.0f ha  covered %3.0f%%' % (size[k], m.sum() * grid.cell_ha, 100.0 * (m & zone).sum() / m.sum()))
    print('zones, estimated and counted jobs:')
    for no in sorted(kinds)[:12]:
        m = label == no
        print('   zone %2d %-11s estimated %8d  counted %7d' % (no, kinds[no][0], kinds[no][1], counted[0][m].sum()))


if __name__ == '__main__':
    main(*sys.argv[1:3])
