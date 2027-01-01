"""What ArcGIS does with shapes for the tool: the common parts of two layers, cutting, joining and mending."""
import os
import shutil
import tempfile

import arcpy
import numpy as np

from .shapes import Polygons, crossing

WORK = 'Work.gdb'
A, B, COMMON = 'fpa_a', 'fpa_b', 'fpa_common'
SMALL = 8.0             # m2: smaller pieces that are left of a cut building are dropped


class Workbench(object):
    """Works on `Polygons` in one coordinate system. A geodatabase of its own holds the shapes while ArcGIS works on them.

    The workspace `memory` would be faster, but it must not be used here: with the buildings of a whole city it now and then
    breaks when a layer in it is removed (once in about fifteen cities, ArcGIS Pro 3.0), and that closes the whole program.
    """

    def __init__(self, sr):
        self.sr, self._first = sr, None
        self.folder = tempfile.mkdtemp(prefix='fpa_')
        self.gdb = os.path.join(self.folder, WORK)
        arcpy.management.CreateFileGDB(self.folder, WORK)

    def __enter__(self):
        return self

    def __exit__(self, *fault):
        remove(self.folder, WORK)

    def _layer(self, name, field):
        """An empty layer with one field for numbers."""
        path = arcpy.management.CreateFeatureclass(self.gdb, name, 'POLYGON', spatial_reference=self.sr)[0]
        arcpy.management.AddField(path, field, 'LONG')
        return path

    def overlay(self, a, b):
        """The common parts of two sets of polygons: number in a, number in b, and the parts."""
        if self._first is not a:                        # the land is compared with buildings several times
            self._first = None
            self._fill(A, a)
            self._first = a
        self._fill(B, b)
        first, second, common = (os.path.join(self.gdb, name) for name in (A, B, COMMON))
        arcpy.analysis.PairwiseIntersect([first, second], common, 'ALL', None, 'INPUT')
        p, q, shapes = [], [], []
        with arcpy.da.SearchCursor(common, ['NO_A', 'NO_B', 'SHAPE@WKB']) as rows:
            for i, j, shape in rows:
                if shape is not None and len(shape) >= 41:
                    p.append(i)
                    q.append(j)
                    shapes.append(shape)
        arcpy.management.Delete(common)
        return np.array(p, dtype=np.int64), np.array(q, dtype=np.int64), Polygons.from_wkb(shapes)

    def _fill(self, name, shapes):
        field = 'NO_' + name[-1].upper()
        path = self._layer(name, field)
        with arcpy.da.InsertCursor(path, [field, 'SHAPE@WKB']) as rows:
            for i, shape in enumerate(shapes.to_wkb()):
                if shape is not None:
                    rows.insertRow((i, shape))

    def minus(self, shapes, which, others):
        """The polygons of the numbers `which` without the parts that lie under their `others`: which are left, and the rest."""
        path = self._layer(COMMON, 'NO')
        wkb = shapes.to_wkb()
        need = sorted(set(np.asarray(which).tolist()) | {j for o in others for j in o})
        with arcpy.da.InsertCursor(path, ['NO', 'SHAPE@WKB']) as rows:
            for i in need:
                rows.insertRow((i, wkb[i]))
        with arcpy.da.SearchCursor(path, ['NO', 'SHAPE@']) as rows:
            whole = {i: shape for i, shape in rows if shape is not None}
        arcpy.management.Delete(path)
        out = []
        for i, over in zip(np.asarray(which).tolist(), others):
            left = whole.get(i)
            for j in over:
                if left is not None and j in whole:
                    left = left.difference(whole[j])
            out.append(left.WKB if left is not None and left.area > 0 else None)
        rest = Polygons.from_wkb(out).without_small(SMALL)
        return np.isin(np.arange(rest.n), rest.owner), rest

    def joined(self, shapes, number):
        """Polygons with the same number become one. Gives the polygons and, for each, the place of its first part."""
        _, first, which, count = np.unique(number, return_index=True, return_inverse=True, return_counts=True)
        order = np.argsort(which, kind='stable')
        start = np.r_[0, np.cumsum(count)]
        several = np.flatnonzero(count > 1)
        wkb = shapes.to_wkb()
        whole = []
        for i in several.tolist():
            parts = [arcpy.FromWKB(bytearray(wkb[k]), self.sr) for k in order[start[i]:start[i + 1]].tolist() if wkb[k] is not None]
            one = parts[0] if parts else None
            for p in parts[1:]:
                one = one.union(p)
            whole.append(one.WKB if one is not None and one.area > 0 else None)
        out = shapes.select_many(first)
        return (out.replaced(several, Polygons.from_wkb(whole)) if len(several) else out), first

    def mended(self, shapes):
        """The same polygons, with outlines that cross themselves put right. Those of which nothing is left get no rings."""
        shapes = shapes.without_double()
        which = np.flatnonzero(crossing(shapes))
        if not len(which):
            return shapes
        path = self._layer(COMMON, 'NO')
        with arcpy.da.InsertCursor(path, ['NO', 'SHAPE@WKB']) as rows:
            for i, shape in enumerate(shapes.select_many(which).to_wkb()):
                rows.insertRow((i, shape))
        arcpy.management.RepairGeometry(path, 'KEEP_NULL')
        new = [None] * len(which)
        with arcpy.da.SearchCursor(path, ['NO', 'SHAPE@WKB']) as rows:
            for i, shape in rows:
                new[i] = shape if shape is not None and len(shape) >= 41 else None
        arcpy.management.Delete(path)
        return shapes.replaced(which, Polygons.from_wkb(new).without_double())


def remove(folder, gdb):
    """Delete a folder and the geodatabase in it. A lock never hides the fault that led here."""
    path = os.path.join(folder, gdb)
    try:
        if arcpy.Exists(path):
            arcpy.management.Delete(path)
    except (arcpy.ExecuteError, RuntimeError):
        pass
    shutil.rmtree(folder, ignore_errors=True)
