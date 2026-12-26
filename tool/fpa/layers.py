"""Writes one layer file with all results, styled and in reading order, that opens in any ArcGIS Pro map."""
import json
import os

from . import model

# Light to dark in even steps, so the order survives colour blindness and grey printing.
RAMP = ('#FFF2C2', '#FBD06B', '#F29B38', '#CF4B2E', '#7A1F4B')
INDEX_BREAKS = (20, 40, 60, 80, 100)
# The same breaks for every sector and every city, so maps can be compared.
DENSITY_BREAKS = (1, 10, 25, 50, 100, 250, 500)
DENSITY_COLORS = ('#F4F1E4', '#FFF2C2', '#FBD06B', '#F6B04A', '#EC8A35', '#CF4B2E', '#A32F3F', '#7A1F4B')
NAVY = '#0B1F3A'
TEAL = '#127475'
ZONE_STYLE = ((model.PRIMARY, 'Primary: the main job centre', NAVY, 2.6, None),
              (model.SECONDARY, 'Secondary: other job centres', NAVY, 1.3, None),
              (model.SPECIALISED, 'Specialised: mostly one kind of job', TEAL, 1.3, [5, 3]))
BUILDING_SCALE = 15000      # buildings are drawn when the map is closer than this; farther out they would hide the zones
LABEL_SCALE = 4000          # and get their jobs and height as a label from here


def rgb(color, alpha=100):
    return {'type': 'CIMRGBColor', 'values': [int(color[i:i + 2], 16) for i in (1, 3, 5)] + [alpha]}


# ---------------------------------------------------------------- symbols

def _stroke(color, width, dash=None):
    out = {'type': 'CIMSolidStroke', 'enable': True, 'capStyle': 'Round', 'joinStyle': 'Round',
           'lineStyle3D': 'Strip', 'miterLimit': 10, 'width': width, 'color': color}
    if dash:
        out['effects'] = [{'type': 'CIMGeometricEffectDashes', 'dashTemplate': dash, 'lineDashEnding': 'NoConstraint'}]
    return out


def _fill(color, alpha=100):
    return {'type': 'CIMSolidFill', 'enable': True, 'color': rgb(color, alpha)}


def _polygon(*parts):
    return {'type': 'CIMSymbolReference', 'symbol': {'type': 'CIMPolygonSymbol', 'symbolLayers': list(parts)}}


def _unique(field, classes, heading):
    """Renderer with one symbol per value: classes are (value, label, symbol)."""
    return {'type': 'CIMUniqueValueRenderer', 'fields': [field], 'useDefaultSymbol': False, 'defaultLabel': 'Other',
            'defaultSymbolPatch': 'Default', 'polygonSymbolColorTarget': 'Fill',
            'groups': [{'type': 'CIMUniqueValueGroup', 'heading': heading, 'classes': [
                {'type': 'CIMUniqueValueClass', 'label': label, 'patch': 'Default', 'symbol': symbol, 'visible': True,
                 'values': [{'type': 'CIMUniqueValue', 'fieldValues': [value]}]} for value, label, symbol in classes]}]}


def _classed(breaks, colors, labels):
    clear = {'type': 'CIMRGBColor', 'values': [255, 255, 255, 0]}
    return {'type': 'CIMRasterClassifyColorizer', 'resamplingType': 'NearestNeighbor', 'noDataColor': clear,
            'normalizationType': 'Nothing', 'classificationMethod': 'Manual', 'field': 'Value', 'minimumBreak': 0,
            'showInAscendingOrder': True, 'numberFormat': _number(0),
            'classBreaks': [{'type': 'CIMRasterClassBreak', 'upperBound': b, 'label': t, 'color': c}
                            for b, t, c in zip(breaks, labels, colors)]}


def index_style():
    labels = ['Up to 20', '20 - 40', '40 - 60', '60 - 80', '80 - 100']
    return _classed(INDEX_BREAKS, [rgb(c) for c in RAMP], labels)


def density_style():
    labels = ['Below 1', '1 - 10', '10 - 25', '25 - 50', '50 - 100', '100 - 250', '250 - 500', 'Above 500']
    colors = [rgb(c) for c in DENSITY_COLORS]
    colors[0]['values'][3] = 0
    return _classed(list(DENSITY_BREAKS) + [1e9], colors, labels)


def zone_style():
    return _unique('ZONE_CLASS', [(value, label, _polygon(_stroke(rgb(color), width, dash)))
                                  for value, label, color, width, dash in ZONE_STYLE], 'Kind of zone')


def _label(name, where, expression, size, priority, inside=False):
    """Label class on a light halo.

    With `inside`, only shapes that are large enough for the text get a label, and a line may break at a space."""
    text = {'type': 'CIMTextSymbol', 'fontFamilyName': 'Segoe UI', 'fontStyleName': 'Semibold', 'height': size,
            'fontEncoding': 'Unicode', 'fontType': 'Unspecified', 'horizontalAlignment': 'Center',
            'verticalAlignment': 'Center', 'haloSize': 1.6, 'letterWidth': 100, 'wordSpacing': 100,
            'extrapolateBaselines': True, 'blockProgression': 'TTB', 'depth3D': 1, 'drawSoftHyphen': True,
            'hinting': 'Default', 'kerning': True, 'lineGapType': 'ExtraLeading', 'textCase': 'Normal',
            'textDirection': 'LTR', 'verticalGlyphOrientation': 'Right',
            'haloSymbol': {'type': 'CIMPolygonSymbol', 'symbolLayers': [_fill('#FFFFFF')]},
            'symbol': {'type': 'CIMPolygonSymbol', 'symbolLayers': [_fill(NAVY)]}}
    placing = {'type': 'CIMMaplexLabelPlacementProperties', 'featureType': 'Polygon', 'polygonFeatureType': 'General',
               'polygonPlacementMethod': 'HorizontalInPolygon', 'canOverrunFeature': not inside, 'canStackLabel': inside,
               # Without its own list of separators, ArcGIS breaks lines at commas too, in the middle of a number.
               'labelStackingProperties': {
                   'type': 'CIMMaplexLabelStackingProperties', 'stackAlignment': 'ConstrainCenter',
                   'maximumNumberOfLines': 3, 'minimumNumberOfCharsPerLine': 1, 'maximumNumberOfCharsPerLine': 24,
                   'separators': [{'type': 'CIMMaplexStackingSeparator', 'separator': ' ', 'splitAfter': True}]
                   if inside else [], 'trimStackingSeparators': True},
               'canPlaceLabelOutsidePolygon': not inside, 'canRemoveOverlappingLabel': True, 'avoidPolygonHoles': True,
               'multiPartOption': 'OneLabelPerFeature', 'maximumLabelOverrun': 80, 'maximumLabelOverrunUnit': 'Point',
               'labelBuffer': 15, 'labelPriority': -1, 'primaryOffset': 1, 'primaryOffsetUnit': 'Point',
               'polygonInternalZones': {'type': 'CIMMaplexInternalZonePriorities', 'center': 1},
               'polygonExternalZones': {'type': 'CIMMaplexExternalZonePriorities', 'aboveLeft': 4, 'aboveCenter': 2,
                                        'aboveRight': 1, 'centerRight': 3, 'belowRight': 5, 'belowCenter': 7,
                                        'belowLeft': 8, 'centerLeft': 6}}
    return {'type': 'CIMLabelClass', 'className': name, 'name': name, 'expressionEngine': 'Arcade',
            'expression': expression, 'whereClause': where, 'featuresToLabel': 'AllVisibleFeatures',
            'visibility': True, 'useCodedValue': True, 'priority': priority, 'iD': -1,
            'maplexLabelPlacementProperties': placing, 'textSymbol': {'type': 'CIMSymbolReference', 'symbol': text}}


def zone_labels():
    """Number and jobs for the zones that matter at city scale, the number alone for the rest."""
    main = "ZONE_CLASS = 'Primary' OR JOBS_PCT >= 2"
    return [_label('Main zones', main, '"Zone " + $feature.ZONE_NO + TextFormatting.NewLine + $feature.LABEL', 11, 1),
            _label('Other zones', 'NOT (%s)' % main, '$feature.ZONE_NO', 9, 2)]


def building_labels():
    """Jobs and height, where the map is close enough to read them."""
    text = ('var n = Round($feature.JOBS); IIf(n < 1, "", Text(n, "#,##0") + IIf(n == 1, " job", " jobs") + '
            'TextFormatting.NewLine + Round($feature.HEIGHT_M) + "\u00a0m")')      # a space that never breaks
    return [dict(_label('Jobs and height', '', text, 8, 3, inside=True), minimumScale=LABEL_SCALE)]


# ---------------------------------------------------------------- layers

def _number(decimals):
    return {'type': 'CIMNumericFormat', 'alignmentOption': 'esriAlignLeft', 'alignmentWidth': 0,
            'roundingOption': 'esriRoundNumberOfDecimals', 'roundingValue': decimals, 'useSeparator': True}


def _layer(kind, name, key, visible, **settings):
    out = {'type': kind, 'name': name, 'uRI': 'CIMPATH=fpa/%s.json' % key, 'description': name, 'expanded': visible,
           'visibility': visible, 'layerType': 'Operational', 'showLegends': True, 'displayCacheType': 'Permanent',
           'maxDisplayCacheAge': 5, 'showPopups': True, 'serviceLayerID': -1, 'refreshRate': -1,
           'refreshRateUnit': 'esriTimeUnitsSeconds', 'blendingMode': 'Alpha', 'allowDrapingOnIntegratedMesh': True}
    out.update(settings)
    return out


def _source(folder, factory, path, kind):
    return {'type': 'CIMStandardDataConnection', 'workspaceConnectionString': 'DATABASE=.\\' + folder,
            'workspaceFactory': factory, 'dataset': os.path.basename(path), 'datasetType': kind}


def _raster(name, path, style, visible=False):
    key = os.path.splitext(os.path.basename(path))[0].lower()
    return _layer('CIMRasterLayer', name, key, visible, transparency=25, colorizer=style,
                  dataConnection=_source('Rasters', 'Raster', path, 'esriDTRasterDataset'))


def _features(name, path, fields, style, shown, visible=False, **settings):
    """Feature layer. `fields` are (name, type, alias, length, decimals); numbers get separators in pop-ups."""
    about = []
    for field, kind, alias, _, decimals in fields:
        one = {'type': 'CIMFieldDescription', 'alias': alias, 'fieldName': field, 'visible': True, 'searchMode': 'Exact'}
        if kind != 'TEXT':
            one['numberFormat'] = _number(decimals or 0)
        about.append(one)
    table = {'type': 'CIMFeatureTable', 'displayField': shown, 'editable': True, 'fieldDescriptions': about,
             'dataConnection': _source('Results.gdb', 'FileGDB', path, 'esriDTFeatureClass'),
             'studyAreaSpatialRel': 'esriSpatialRelUndefined', 'searchOrder': 'esriSearchOrderSpatial'}
    return _layer('CIMFeatureLayer', name, os.path.basename(path).lower(), visible, featureTable=table, renderer=style,
                  autoGenerateFeatureTemplates=True, featureElevationExpression='0', htmlPopupEnabled=True,
                  selectable=True, featureCacheType='Session', displayFiltersType='ByScale',
                  featureBlendingMode='Alpha', scaleSymbols=True, snappable=True, **settings)


def _popup(title, fields):
    return {'type': 'CIMPopupInfo', 'title': title, 'mediaInfos': [
        {'type': 'CIMTableMediaInfo', 'row': 1, 'column': 1, 'refreshRateUnit': 'esriTimeUnitsSeconds',
         'fields': fields}]}


def _group(name, key, members, visible):
    return _layer('CIMGroupLayer', name, key, visible, displayCacheType='None', layers=[m['uRI'] for m in members])


def write(result, path):
    """Write the layer file and return its path. Sources are relative, so the results folder can be moved."""
    made, fields = result['layers'], result['fields']
    sectors = {s.code: s for s in result['sectors']}
    zones = _features('Functional pressure zones', made['zones'], fields['zones'], zone_style(), 'LABEL', True,
                      labelClasses=zone_labels(), labelVisibility=True,
                      popupInfo=_popup('Zone {ZONE_NO}: {LABEL}', [f[0] for f in fields['zones'] if f[0] != 'LABEL']))
    edge = _stroke(rgb('#FFFFFF', 70), 0.2)
    buildings = _features('Buildings: use, height and jobs', made['buildings'], fields['buildings'], _unique(
        'USE', [(sectors[c].name, sectors[c].name, _polygon(edge, _fill(sectors[c].color)))
                for c in made['sector_density']], 'Use'), 'USE', True, minScale=BUILDING_SCALE,
        labelClasses=building_labels(), labelVisibility=True,
        popupInfo=_popup('{USE}: {JOBS} jobs', [f[0] for f in fields['buildings']]))
    heat = _raster('Job heat map (jobs per hectare)', made['density'], density_style(), True)
    index = _raster('Pressure index (0 to 100)', made['index'], index_style())
    each = [_raster('Jobs per hectare: ' + sectors[c].name, p, density_style()) for c, p in made['sector_density'].items()]
    land = _features('Land use: what was counted', made['landuse'], fields['landuse'], _unique(
        'STATUS', [('Counted', 'Jobs counted', _polygon(edge, _fill('#8FB3D9', 70))),
                   ('No building found', 'No building found', _polygon(edge, _fill('#B8B8B8', 80))),
                   ('Name not known', 'Name not known, left out', _polygon(edge, _fill('#E8C9C9', 80)))], 'Status'),
        'LAND_USE')
    more = _group('More detail', 'more', [index] + each + [land], False)
    # Buildings come first, because a click in the map answers for the topmost layer. Under the zones they could never be
    # clicked. The time tells several runs in one map apart.
    top = _group('Functional pressure %s' % result['date'].strftime('%Y-%m-%d %H:%M'), 'result',
                 [buildings, zones, heat, more], True)
    document = {'type': 'CIMLayerDocument', 'version': '3.0.0', 'build': 36056, 'layers': [top['uRI']],
                'layerDefinitions': [top, buildings, zones, heat, more, index] + each + [land]}
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(document, f, ensure_ascii=False, indent=1)
    return path
