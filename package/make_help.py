"""Writes the help that ArcGIS Pro shows for the toolbox: tool summary and one tooltip per setting.

Run it with the Python of ArcGIS Pro after changing a text or a setting.
"""
import importlib.machinery
import importlib.util
import os
from xml.sax.saxutils import escape

TOOL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tool')
NAME = 'FunctionalPressureAnalyzer'

SUMMARY = (
    'Give it one layer: your land use map. The tool draws the buildings, finds how high each one is, reads its use from your '
    'layer in any language, and estimates how many jobs it holds.',
    'You get two results: a layer of buildings with their use, height and jobs, and the functional pressure zones, where most '
    'jobs and activities come together, with a heat map of the jobs.',
)
USAGE = (
    'You need polygons with the name of each land use, such as "Commercial", "Office" or "Residential". Any language works.',
    'You need an internet connection. The buildings come from the newest building map and the newest satellite images on the '
    'day you run the tool, so a later run shows the city as it is then.',
    'A city of 100 square kilometres takes a few minutes. The first run can take longer.',
    'The jobs are an estimate from the size and use of the buildings. They are not a count of workers.',
)
SETTINGS = {
    'landuse': ('Your land use map: a layer of polygons. This is the only thing the tool needs from you.',
                'If some polygons are selected, or the layer has a filter, only those are used.'),
    'landuse_field': ('The field with the name of each land use. The tool finds it for you. Change it if it is not the right '
                      'one.',),
    'names': ('How the tool reads each name in your layer. It fills this table for you.',
              'Look at the first rows: these are names it does not know. To change one, pick a use in the column "Read as".',
              'Homes, open land and roads have no jobs, so they are left out.'),
    'top_share': ('How much of the city to mark as pressure zones. 10 means the busiest 10 percent of the area that jobs '
                  'reach. A smaller number gives smaller zones.',),
    'known_total': ('If you know how many jobs the area has, enter the number. The tool then makes its total equal to it. '
                    'The zones do not move.',),
    'folder': ('Where to save the results. The tool makes a new folder there for every run, so older results stay.',),
    'open_report': ('Opens the report in your browser when the tool is done.',),
    'out_buildings': ('Buildings with their use, height, floors, floor area and jobs.',),
    'out_zones': ('The functional pressure zones with their jobs, area and main use.',),
    'out_heat': ('Jobs per hectare around each place.',),
    'out_report': ('A web page with the maps, the zones and how the result was made.',),
}


def rich(paragraphs):
    """Text the way ArcGIS stores it: escaped HTML."""
    body = ''.join('<P><SPAN>%s</SPAN></P>' % escape(p) for p in paragraphs)
    return escape('<DIV STYLE="text-align:Left;"><DIV>%s</DIV></DIV>' % body)


def settings():
    """The settings as the toolbox defines them, so that the help cannot drift away from the form."""
    loader = importlib.machinery.SourceFileLoader('toolbox', os.path.join(TOOL, NAME + '.pyt'))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader('toolbox', loader))
    loader.exec_module(module)
    return module.AnalyzeFunctionalPressure().getParameterInfo()


def write():
    found = settings()
    missing = {p.name for p in found} ^ set(SETTINGS)
    if missing:
        raise SystemExit('Help text and toolbox differ: %s' % ', '.join(sorted(missing)))
    head = ('<?xml version="1.0" encoding="UTF-8"?>\n<metadata xml:lang="en"><Esri><ArcGISFormat>1.0</ArcGISFormat>'
            '<SyncOnce>TRUE</SyncOnce></Esri>')
    about = ('<dataIdInfo><idCitation><resTitle>%s</resTitle></idCitation><idAbs>%s</idAbs><searchKeys>%s</searchKeys>'
             '<idCredit>%s</idCredit></dataIdInfo></metadata>\n')
    keys = ''.join('<keyword>%s</keyword>' % k for k in (
        'land use', 'buildings', 'building height', 'jobs', 'heat map', 'city centre', 'urban planning'))
    credit = 'Building map: Overture Maps Foundation, OpenStreetMap contributors. Images: Copernicus Sentinel-2.'
    parameters = ''.join(
        '<param name="%s" displayname="%s" type="%s" direction="%s" datatype="%s" expression="%s">'
        '<dialogReference>%s</dialogReference><pythonReference>%s</pythonReference></param>' % (
            p.name, escape(p.displayName), p.parameterType, p.direction, p.datatype, p.name, rich(SETTINGS[p.name]),
            rich(SETTINGS[p.name][:1])) for p in found)
    example = ("import arcpy\narcpy.ImportToolbox(r'C:\\Tools\\Functional Pressure Analyzer\\FunctionalPressureAnalyzer.pyt')\n"
               "arcpy.fpa.AnalyzeFunctionalPressure('Land use', folder=r'C:\\Results')")
    tool = ('<tool name="AnalyzeFunctionalPressure" displayname="Analyze Functional Pressure" toolboxalias="fpa" xmlns="">'
            '<parameters>%s</parameters><summary>%s</summary><usage>%s</usage><scriptExamples><scriptExample>'
            '<title>Python</title><para>%s</para><code>%s</code></scriptExample></scriptExamples></tool>') % (
                parameters, rich(SUMMARY), rich(USAGE), rich(['Only the land use layer is needed.']),
                escape(example))
    with open(os.path.join(TOOL, NAME + '.AnalyzeFunctionalPressure.pyt.xml'), 'w', encoding='utf-8') as f:
        f.write(head + tool + about % ('Analyze Functional Pressure', rich(SUMMARY), keys, rich([credit])))
    with open(os.path.join(TOOL, NAME + '.pyt.xml'), 'w', encoding='utf-8') as f:
        f.write(head + '<toolbox name="%s" alias="fpa"><arcToolboxHelpPath></arcToolboxHelpPath><toolsets/></toolbox>' % NAME
                + about % ('Functional Pressure Analyzer', rich(SUMMARY), keys, rich([credit])))
    print('help written for %d settings' % len(found))


if __name__ == '__main__':
    write()
