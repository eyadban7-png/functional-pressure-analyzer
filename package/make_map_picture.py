"""Draws the results with the map engine of ArcGIS Pro, for the guide.

    python make_map_picture.py <any project .aprx> <results folder> <longitude> <latitude> <scale> <out.png>

Needs the Python of ArcGIS Pro. The project is only read.
"""
import os
import sys

import arcpy
from PIL import Image

WIDE, HIGH, DPI = 2400, 1200, 144


def main(project, folder, lon, lat, scale, target):
    shown = arcpy.mp.ArcGISProject(project).listMaps()[0]
    for layer in shown.listLayers():
        shown.removeLayer(layer)
    shown.addLayer(arcpy.mp.LayerFile(os.path.join(folder, 'Functional Pressure.lyrx')))
    system = arcpy.Describe(os.path.join(folder, 'Results.gdb', 'Buildings')).spatialReference
    at = arcpy.PointGeometry(arcpy.Point(float(lon), float(lat)), arcpy.SpatialReference(4326)).projectAs(system).firstPoint
    x, y = (float(scale) * n / DPI * 0.0254 / 2 for n in (WIDE, HIGH))
    view = shown.defaultView
    view.camera.setExtent(arcpy.Extent(at.X - x, at.Y - y, at.X + x, at.Y + y, spatial_reference=system))
    view.exportToPNG(os.path.abspath(target), WIDE, HIGH, DPI)
    picture = Image.open(target).convert('RGBA')                    # the ground of a zone is see-through: on white paper
    paper = Image.new('RGBA', picture.size, 'white')
    paper.alpha_composite(picture)
    paper.convert('RGB').save(target, optimize=True)


if __name__ == '__main__':
    main(*sys.argv[1:7])
