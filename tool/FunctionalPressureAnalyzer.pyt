# -*- coding: utf-8 -*-
"""Functional Pressure Analyzer: a toolbox for ArcGIS Pro.

One input: a land use layer. The tool draws the buildings, finds their heights, counts jobs and maps the zones.
"""
import os
import sys
import time

import arcpy

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _name in [m for m in sys.modules if m == 'fpa' or m.startswith('fpa.')]:
    del sys.modules[_name]                  # refreshing the toolbox picks up an updated copy

from fpa import __version__, classify, run  # noqa: E402
from fpa.net import SourceUnavailable  # noqa: E402

OPTIONS = 'Options (you can skip these)'
BLANK = '(empty)'


class Toolbox(object):
    def __init__(self):
        self.label = 'Functional Pressure Analyzer'
        self.alias = 'fpa'
        self.tools = [AnalyzeFunctionalPressure]


def _parameter(name, label, kind, **change):
    settings = {'parameterType': 'Optional', 'direction': 'Input'}
    category, value = change.pop('category', None), change.pop('value', None)
    settings.update(change)
    p = arcpy.Parameter(name=name, displayName=label, datatype=kind, **settings)
    if category:
        p.category = category
    if value is not None:
        p.value = value
    return p


class AnalyzeFunctionalPressure(object):
    def __init__(self):
        self.label = 'Analyze Functional Pressure'
        self.description = 'Give it a land use layer. It draws the buildings, finds their heights, estimates the jobs ' \
                           'in each building and shows where jobs press most on the city.'
        self.canRunInBackground = False

    # ------------------------------------------------------------ form

    def getParameterInfo(self):
        landuse = _parameter('landuse', 'Land use layer', 'GPFeatureLayer', parameterType='Required')
        landuse.filter.list = ['Polygon']
        field = _parameter('landuse_field', 'Land use field (found for you)', 'Field', category=OPTIONS)
        field.parameterDependencies = ['landuse']
        field.filter.list = ['Text', 'Short', 'Long']

        names = _parameter('names', 'How each land use is read', 'GPValueTable', category=OPTIONS)
        names.columns = [['GPString', 'Name in your layer'], ['GPString', 'Read as']]
        names.filters[1].type = 'ValueList'
        names.filters[1].list = [u.label for u in classify.load_uses().values()]
        share = _parameter('top_share', 'Busiest part of the city to mark as zones (%)', 'GPDouble', value=10,
                           category=OPTIONS)
        total = _parameter('known_total', 'Total jobs, if you know the number', 'GPDouble', category=OPTIONS)
        folder = _parameter('folder', 'Folder for the results', 'DEFolder', category=OPTIONS)
        show = _parameter('open_report', 'Open the report at the end', 'GPBoolean', value=True, category=OPTIONS)

        out = [_parameter('out_buildings', 'Buildings', 'DEFeatureClass', parameterType='Derived', direction='Output'),
               _parameter('out_zones', 'Functional pressure zones', 'DEFeatureClass', parameterType='Derived',
                          direction='Output'),
               _parameter('out_heat', 'Job heat map', 'DERasterDataset', parameterType='Derived', direction='Output'),
               _parameter('out_report', 'Report', 'DEFile', parameterType='Derived', direction='Output')]
        return [landuse, field, names, share, total, folder, show] + out

    def isLicensed(self):
        return True

    def updateParameters(self, parameters):
        p = {x.name: x for x in parameters}
        if not p['folder'].altered and not p['folder'].value:
            p['folder'].value = _home()
        fresh = lambda x: x.altered and not x.hasBeenValidated
        if fresh(p['landuse']) and p['landuse'].value and not fresh(p['landuse_field']):
            known = [f.name for f in _fields(p['landuse'].value)]
            if p['landuse_field'].valueAsText not in known:
                p['landuse_field'].value = run.landuse_field(p['landuse'].value)
        if p['landuse'].value and not p['landuse_field'].value:
            p['names'].values = None
        elif p['landuse'].value and (
                fresh(p['landuse']) or fresh(p['landuse_field']) or not p['names'].values):
            # A table given together with the field, from Python or the history, is the user's own and is kept.
            mine = p['names'].values if fresh(p['names']) else None
            p['names'].values = _name_rows(p['landuse'].value, p['landuse_field'].valueAsText, mine)

    def updateMessages(self, parameters):
        p = {x.name: x for x in parameters}
        if p['landuse'].value and not p['landuse'].hasError():
            sr = arcpy.Describe(p['landuse'].value).spatialReference
            if sr is None or sr.name in ('', 'Unknown'):
                p['landuse'].setErrorMessage('This layer has no coordinate system. Set it with the tool Define Projection.')
            elif not p['landuse_field'].value:
                p['landuse'].setErrorMessage('The tool did not find land use names in this layer. If they are there, open '
                                             'Options and choose the land use field.')
        rows = p['names'].values or []
        if len(rows) > run.MAX_CLASSES:
            p['landuse_field'].setErrorMessage('This field has %d different values. Choose the field with the land use '
                                               'names.' % len(rows))
        elif rows:
            uses = {u.label: u for u in classify.load_uses().values()}
            picked = [uses.get(str(r[1])) for r in rows]
            if not any(u and u.parts for u in picked):
                p['landuse_field'].setErrorMessage(
                    'No land use with jobs was found in this field. Choose another field, or open Options and set '
                    '"Read as" for each name.')
            else:
                left = [str(r[0]) for r, u in zip(rows, picked) if u is None or u.code == 'UNKNOWN']
                if left:
                    p['names'].setWarningMessage('Not known, so left out: %s. Set "Read as" if they have jobs.' %
                                                 ', '.join(left[:8]))
        v = p['top_share'].value
        if v is not None and not 0 < v <= 50:
            p['top_share'].setErrorMessage('Enter a number above 0 and up to 50.')
        if p['known_total'].value is not None and p['known_total'].value <= 0:
            p['known_total'].setErrorMessage('Enter a number above 0.')

    # ------------------------------------------------------------ run

    def execute(self, parameters, messages):
        p = {x.name: x for x in parameters}
        uses = {u.label: u.code for u in classify.load_uses().values()}
        field = p['landuse_field'].valueAsText or run.landuse_field(p['landuse'].value)
        rows = p['names'].values or _name_rows(p['landuse'].value, field)
        settings = run.Settings(
            p['landuse'].value, field,
            {'' if r[0] in (None, BLANK) else str(r[0]): uses.get(str(r[1]), 'UNKNOWN') for r in rows},
            p['folder'].valueAsText or _home() or os.path.expanduser('~\\Documents'),
            share=(p['top_share'].value or 10) / 100.0, known_total=p['known_total'].value)
        messages.addMessage('Functional Pressure Analyzer %s' % __version__)
        messages.addMessage('Land use names are read from the field "%s".' % field)
        arcpy.SetProgressor('step', 'Starting', 0, 100, 1)
        automatic, arcpy.env.autoCancelling = arcpy.env.autoCancelling, False      # _stage checks the Cancel button
        try:
            result = run.run(settings, messages.addMessage, lambda *stage: _stage(messages, *stage))
        except (Cancelled, arcpy.ExecuteError):                 # a cancelled Esri tool fails with its own error
            if not arcpy.env.isCancelled:
                raise
            messages.addMessage('Cancelled. Nothing was saved.')
            return
        except run.ToolError as e:                              # an error message is enough to end as failed: raising
            messages.addErrorMessage(str(e))                    # an error too would print lines of code under it
            return
        except SourceUnavailable as e:
            messages.addErrorMessage('The buildings could not be read: %s\nCheck the internet connection and run again.' % e)
            return
        finally:
            arcpy.env.autoCancelling = automatic
            arcpy.ResetProgressor()
        for name, key in (('out_buildings', 'buildings'), ('out_zones', 'zones'), ('out_heat', 'density')):
            p[name].value = result['layers'][key]
        p['out_report'].value = result['report']
        _summary(messages, result)
        if _add_to_map(result['layer_file']) and p['open_report'].value:
            os.startfile(result['report'])

    def postExecute(self, parameters):
        return


# ---------------------------------------------------------------- helpers

def _home():
    """Folder of the open project, or nothing outside ArcGIS Pro."""
    try:
        return arcpy.mp.ArcGISProject('CURRENT').homeFolder
    except (OSError, RuntimeError, AttributeError):
        return None


class Cancelled(Exception):
    pass


def _stage(messages, n, text):
    """Announce one of the steps and return a function that moves the progress bar within it."""
    messages.addMessage('\nStep %d of %d: %s' % (n, len(run.STEPS), text))
    start, began = sum(run.STEPS[:n - 1]), [time.time()]

    def show(part):
        if arcpy.env.isCancelled:
            raise Cancelled()
        part = min(max(part, 0), 1)
        if part == 0:                                           # the clock starts when the first piece of work starts
            began[0] = time.time()
        left = (time.time() - began[0]) * (1 - part) / part / 60 if part > 0.03 else 0
        # Geoprocessing tools called in between take the progress bar over, so it is set up again every time.
        arcpy.SetProgressor('step', text + (': about %d minutes left' % round(left) if left > 1.5 else ''), 0, 100, 1)
        arcpy.SetProgressorPosition(int(start + run.STEPS[n - 1] * part))
    show(0)
    return show


def _summary(messages, r):
    from fpa.report import percent, rounded
    main = [z for z in r['zones'] if z['kind'] == 'Primary']
    took = r['seconds']
    messages.addMessage('\nDone in %s.' % ('%d seconds' % round(took) if took < 100 else '%d minutes' % round(took / 60)))
    messages.addMessage('Main pressure zones: %d. They hold %s of all jobs.' % (
        len(main), percent(sum(z['jobs_share'] for z in main))))
    for z in r['zones'][:5]:
        messages.addMessage('  Zone %d (%s): %s jobs on %s hectares. Most jobs: %s.' % (
            z['no'], z['kind'].lower(), rounded(z['jobs']), format(int(round(z['area_ha'])), ','), z['lead'].name.lower()))
    messages.addMessage('Report: ' + r['report'])


def _add_to_map(layer_file):
    """Add the styled results to the open map. False when the tool runs outside ArcGIS Pro."""
    try:
        view = arcpy.mp.ArcGISProject('CURRENT').activeMap
    except (OSError, RuntimeError):
        return False
    if view is not None:
        view.addLayer(arcpy.mp.LayerFile(layer_file), 'TOP')
    return True


_found = {}                                 # names read last, since the form asks for them several times in a row


def _values(layer, field):
    about = arcpy.Describe(layer)
    key = (about.catalogPath, field, getattr(about, 'whereClause', ''), getattr(about, 'FIDSet', ''))
    if _found.get('key') != key or time.time() - _found['at'] > 30:
        _found.update(key=key, values=run.class_values(layer, field), at=time.time())
    return _found['values']


def _name_rows(layer, field, mine=None):
    """The table of names, filled in by reading them. The user only corrects what is wrong.

    Names that were not known come first, then those with jobs, then those without, by number of parcels.
    Choices already made in `mine` are kept.
    """
    uses = classify.load_uses()
    by_label = {u.label: u for u in uses.values()}
    chosen = {str(r[0] or BLANK): by_label.get(str(r[1])) for r in mine or ()}
    rows = [(chosen.pop(name or BLANK, None) or uses[classify.guess_use(name)], -n, name)
            for name, n in _values(layer, field)]
    rows.sort(key=lambda r: (0 if r[0].code == 'UNKNOWN' else 1 if r[0].parts else 2, r[1]))
    return [[name or BLANK, use.label] for use, _, name in rows] + [
        [name, use.label] for name, use in chosen.items() if use]


def _fields(layer):
    try:
        return arcpy.ListFields(layer)
    except (OSError, RuntimeError):
        return []
