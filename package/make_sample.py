"""Builds the sample data of the package from the city's open layer.

Source: San Francisco Land Use 2023 (dataset fdfd-xptc on data.sf.gov), City and County of San Francisco Planning
Department, public domain. Two readable class fields are added, one in English and one in Arabic.
Usage: make_sample.py <LandUse_2023 feature class> <output folder>
       make_sample.py layer <output folder>          writes only the coloured layer file
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tool'))
from fpa import layers

NAMES = {
    'RESIDENT': ('Residential', 'سكني'), 'MIXRES': ('Residential with shops', 'سكني تجاري'),
    'MIXED': ('Mixed commercial and office', 'تجاري مكتبي'), 'MIPS': ('Offices', 'مكاتب إدارية'),
    'RETAIL/ENT': ('Retail and entertainment', 'تجاري وترفيهي'), 'CIE': ('Community services', 'خدمات مجتمعية'),
    'MED': ('Medical', 'صحي'), 'PDR': ('Industry and repair workshops', 'صناعي وورش'),
    'VISITOR': ('Hotels and visitor lodging', 'فنادق وضيافة'), 'OPENSPACE': ('Open space', 'حدائق ومساحات مفتوحة'),
    'VACANT': ('Vacant', 'أرض فضاء'), None: ('Not classified', 'غير مصنف'), '': ('Not classified', 'غير مصنف')}

# Soft colours in the order of the legend: work first, then homes and open land.
COLORS = (('Offices', '#7FAED8'), ('Mixed commercial and office', '#D9A5C7'), ('Retail and entertainment', '#EE8E7A'),
          ('Hotels and visitor lodging', '#C98BB9'), ('Medical', '#6FC3B2'), ('Community services', '#8E9FD6'),
          ('Industry and repair workshops', '#B3A2C7'), ('Residential with shops', '#F6C27D'),
          ('Residential', '#FBE9B7'), ('Open space', '#B5D8A6'), ('Vacant', '#E2E5E9'), ('Not classified', '#EEF0F2'))


def write_layer(folder):
    """The sample as a coloured layer. It finds its data next to it, so the folder can be moved."""
    name = 'San Francisco land use'
    style = layers._unique('USE_EN', [(use, use, layers._polygon(layers._stroke(layers.rgb('#FFFFFF', 60), 0.15),
                                                                 layers._fill(color))) for use, color in COLORS], 'Land use')
    fields = [('LOT', 'TEXT', 'Block and lot', 20, None), ('LANDUSE', 'TEXT', 'Land use code', 20, None),
              ('USE_EN', 'TEXT', 'Land use', 50, None), ('USE_AR', 'TEXT', 'استعمال الأرض', 50, None)]
    layer = layers._features(name, 'Land_Use_2023', fields, style, 'USE_EN', True, popupInfo=layers._popup(
        '{USE_EN}', ['USE_EN', 'USE_AR', 'LANDUSE', 'LOT']))
    layer['featureTable']['dataConnection']['workspaceConnectionString'] = 'DATABASE=.\\San_Francisco.gdb'
    document = {'type': 'CIMLayerDocument', 'version': '3.0.0', 'build': 36056, 'layers': [layer['uRI']],
                'layerDefinitions': [layer]}
    path = os.path.join(folder, name + '.lyrx')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(document, f, ensure_ascii=False, indent=1)
    return path


def main(source, folder):
    import arcpy
    started = time.time()
    arcpy.SetLogMetadata(False)                                         # the log would hold folder names of this computer
    arcpy.SetLogHistory(False)
    gdb = os.path.join(folder, 'San_Francisco.gdb')
    if arcpy.Exists(gdb):
        arcpy.management.Delete(gdb)
    arcpy.management.CreateFileGDB(folder, 'San_Francisco.gdb')
    sr = arcpy.SpatialReference(26910)                                  # NAD83 / UTM zone 10N, metres
    path = arcpy.management.CreateFeatureclass(gdb, 'Land_Use_2023', 'POLYGON', spatial_reference=sr)[0]
    arcpy.management.AddFields(path, [['LOT', 'TEXT', 'Block and lot', 20], ['LANDUSE', 'TEXT', 'Land use code', 20],
                                      ['USE_EN', 'TEXT', 'Land use', 50], ['USE_AR', 'TEXT', 'استعمال الأرض', 50]])
    n = 0
    with arcpy.da.InsertCursor(path, ['SHAPE@', 'LOT', 'LANDUSE', 'USE_EN', 'USE_AR']) as out, \
            arcpy.da.SearchCursor(source, ['SHAPE@', 'mapblklot', 'landuse'], spatial_reference=sr) as rows:
        for shape, lot, code in rows:
            en, ar = NAMES[code.strip() if code else code]
            out.insertRow((shape, lot, code, en, ar))
            n += 1
    arcpy.management.Compact(gdb)
    write_layer(folder)
    print('%d parcels in %.0f s' % (n, time.time() - started))


if __name__ == '__main__':
    if sys.argv[1] == 'layer':
        print(write_layer(sys.argv[2]))
    else:
        main(*sys.argv[1:3])
