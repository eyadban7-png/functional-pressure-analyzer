"""Writes one layer file with all results, styled and in reading order, that opens in any ArcGIS Pro map, and a scene that
shows the whole city in 3D."""
import json
import math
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
# Buildings without jobs stay quiet, so that the city is complete and the jobs still stand out: fill of the three kinds.
QUIET = ('#B4BCC7', '#D3B9A3', '#CDD2D9')
# The scene is dark, so there the busiest places are the brightest. Buildings without jobs are grey in it.
NIGHT, GROUND, STONE = '#0A111E', '#0F1828', ('#66758C', '#8A7A86', '#56637A')
GLOW = ('#0F1828', '#2A2140', '#5B2447', '#9C3247', '#D8543A', '#F28A2E', '#FCC247', '#FFF2C2')
WALLS = {model.PRIMARY: ('#FFC55C', 70), model.SECONDARY: ('#FFC55C', 30), model.SPECIALISED: ('#6FD3E0', 30)}  # colour, metres
HARD_SPACE = '\u00a0'                       # a space where a label never breaks into two lines
LABEL_SCALE, HEIGHT_SCALE = 4000, 2000      # buildings get their jobs and height, or only their height, as a label from here
# From farther away than FAR the map shows where the jobs are: heat map, zones and a quiet trace of every building. From closer
# it shows the buildings in the colours of their use, because two sets of colours on top of each other cannot be read. Closer
# than NEAR a white edge parts attached houses. Farther away that edge would bleach the city.
FAR, NEAR = 20000, 8000
TRACE, GOLD = 30, '#F2A33A'                 # strength of the trace in percent, and the light on the ground inside a zone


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


def _darker(color, by=0.72):
    return '#%02X%02X%02X' % tuple(int(int(color[i:i + 2], 16) * by) for i in (1, 3, 5))


def _by_scale(*symbols):
    """The symbol of a class and its other symbols, from (symbol, seen from farther than, seen from closer than)."""
    for one, closest, farthest in symbols:
        one.update(minScale=farthest, maxScale=closest)
    return [one for one, _, _ in symbols]


def _building(color, far):
    """How a building looks from close, from the middle distance and from far away."""
    near = min(NEAR, far / 2)
    return _by_scale((_polygon(_stroke(rgb('#FFFFFF'), 0.6), _fill(color)), 0, near),
                     (_polygon(_stroke(rgb(_darker(color)), 0.25), _fill(color)), near, far),
                     (_polygon(_fill(NAVY, TRACE)), far, 0))


def _far(extent):
    """The scale at which the map changes. A small area fills the window from close by and must show its heat map there."""
    x0, y0, x1, y1 = extent
    whole = max((x1 - x0) / 0.30, (y1 - y0) / 0.20)                             # on a map of 30 x 20 cm
    return max(min(FAR, round(whole / 2, -3)), 1000)


def _polygon(*parts):
    return {'type': 'CIMSymbolReference', 'symbol': {'type': 'CIMPolygonSymbol', 'symbolLayers': list(parts)}}


def _unique(field, classes, heading):
    """Renderer with one symbol per value: classes are (value, label, symbol or list of symbols for other scales)."""
    classes = [(value, label, symbol if isinstance(symbol, list) else [symbol]) for value, label, symbol in classes]
    return {'type': 'CIMUniqueValueRenderer', 'fields': [field], 'useDefaultSymbol': False, 'defaultLabel': 'Other',
            'defaultSymbolPatch': 'Default', 'polygonSymbolColorTarget': 'Fill',
            'groups': [{'type': 'CIMUniqueValueGroup', 'heading': heading, 'classes': [
                dict({'type': 'CIMUniqueValueClass', 'label': label, 'patch': 'Default', 'symbol': symbol[0], 'visible': True,
                      'values': [{'type': 'CIMUniqueValue', 'fieldValues': [value]}]},
                     **({'alternateSymbols': symbol[1:]} if symbol[1:] else {})) for value, label, symbol in classes]}]}


def _classed(breaks, colors, labels):
    clear = {'type': 'CIMRGBColor', 'values': [255, 255, 255, 0]}
    return {'type': 'CIMRasterClassifyColorizer', 'resamplingType': 'BilinearInterpolation', 'noDataColor': clear,
            'normalizationType': 'Nothing', 'classificationMethod': 'Manual', 'field': 'Value', 'minimumBreak': 0,
            'showInAscendingOrder': True, 'numberFormat': _number(0),
            'classBreaks': [{'type': 'CIMRasterClassBreak', 'upperBound': b, 'label': t, 'color': c}
                            for b, t, c in zip(breaks, labels, colors)]}


def index_style():
    labels = ['Up to 20', '20 - 40', '40 - 60', '60 - 80', '80 - 100']
    return _classed(INDEX_BREAKS, [rgb(c) for c in RAMP], labels)


def density_style(ramp=DENSITY_COLORS):
    labels = ['Below 1', '1 - 10', '10 - 25', '25 - 50', '50 - 100', '100 - 250', '250 - 500', 'Above 500']
    colors = [rgb(c) for c in ramp]
    colors[0]['values'][3] = 0
    return _classed(list(DENSITY_BREAKS) + [1e9], colors, labels)


def zone_style(far=FAR):
    """The ground inside a zone is lit from close by. From far away the heat map does that."""
    light = lambda color: TEAL if color == TEAL else GOLD
    return _unique('ZONE_CLASS', [(value, label, _by_scale(
        (_polygon(_stroke(rgb(color), width, dash), _fill(light(color), 22)), 0, far),
        (_polygon(_stroke(rgb(color), width, dash), _fill('#FFFFFF', 0)), far, 0)))
        for value, label, color, width, dash in ZONE_STYLE], 'Kind of zone')


def border_style():
    """The same borders as lines on a light edge, so they can be seen on every ground."""
    line = lambda *parts: {'type': 'CIMSymbolReference', 'symbol': {'type': 'CIMLineSymbol', 'symbolLayers': list(parts)}}
    return _unique('ZONE_CLASS', [(value, label, line(_stroke(rgb(color), width, dash), _stroke(rgb('#FFFFFF', 90), width + 1.7)))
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
                   'separators': [{'type': 'CIMMaplexStackingSeparator', 'separator': ' ', 'splitAfter': True}],
                   'trimStackingSeparators': True},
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
    text = '"Zone{0}" + $feature.ZONE_NO + TextFormatting.NewLine + Replace($feature.LABEL, " ", "{0}")'.format(HARD_SPACE)
    return [_label('Main zones', main, text, 11, 1),
            _label('Other zones', 'NOT (%s)' % main, '$feature.ZONE_NO', 9, 2)]


def building_labels():
    """Jobs and height, where the map is close enough to read them."""
    height = 'Round($feature.HEIGHT_M) + "%sm"' % HARD_SPACE
    jobs = 'var n = Round($feature.JOBS); Text(n, "#,##0") + IIf(n == 1, " job", " jobs") + TextFormatting.NewLine + ' + height
    return [dict(_label('Jobs and height', 'JOBS >= 0.5', jobs, 8, 3, inside=True), minimumScale=LABEL_SCALE),
            dict(_label('Height', 'JOBS < 0.5', height, 7, 4, inside=True), minimumScale=HEIGHT_SCALE)]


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


def building_colors(result, quiet=QUIET):
    """(use, colour) of all uses of the buildings on the map: those with jobs first."""
    with_jobs = [(s.name, s.color) for s in result['sectors'] if s.code in result['layers']['sector_density']]
    return with_jobs + list(zip(result['uses'][-3:], quiet))


def write(result, path):
    """Write the layer file and return its path. Sources are relative, so the results folder can be moved."""
    made, fields = result['layers'], result['fields']
    sectors = {s.code: s for s in result['sectors']}
    far = _far(result['extent'])
    zones = _features('Functional pressure zones', made['zones'], fields['zones'], zone_style(far), 'LABEL', True,
                      labelClasses=zone_labels(), labelVisibility=True,
                      popupInfo=_popup('Zone {ZONE_NO}: {LABEL}', [f[0] for f in fields['zones'] if f[0] != 'LABEL']))
    # A border must stay in sight above the buildings, and a click must still reach what lies below it.
    borders = dict(_features('Zone borders', made['borders'], (), border_style(), 'ZONE_CLASS', True),
                   showPopups=False, selectable=False, showLegends=False, expanded=False)
    edge = _stroke(rgb('#FFFFFF', 70), 0.2)
    buildings = _features('All buildings: use, height and jobs', made['buildings'], fields['buildings'], _unique(
        'USE', [(name, name, _building(color, far)) for name, color in building_colors(result)],
        'Use (zoom in to see the colours)'), 'USE', True, labelClasses=building_labels(), labelVisibility=True,
        popupInfo=_popup('{USE}: {JOBS} jobs, {HEIGHT_M} m', [f[0] for f in fields['buildings']]))
    heat = dict(_raster('Job heat map (jobs per hectare)', made['density'], density_style(), True), maxScale=far)
    index = _raster('Pressure index (0 to 100)', made['index'], index_style())
    each = [_raster('Jobs per hectare: ' + sectors[c].name, p, density_style()) for c, p in made['sector_density'].items()]
    land = _features('Land use: what was counted', made['landuse'], fields['landuse'], _unique(
        'STATUS', [('Counted', 'Jobs counted', _polygon(edge, _fill('#8FB3D9', 70))),
                   ('No building found', 'No building found', _polygon(edge, _fill('#B8B8B8', 80))),
                   ('Name not known', 'Name not known, left out', _polygon(edge, _fill('#E8C9C9', 80)))], 'Status'),
        'LAND_USE')
    more = _group('More detail', 'more', [index] + each + [land], False)
    # Buildings lie above the zones, because a click in the map answers for the topmost layer. Under the zones they could never
    # be clicked. The time tells several runs in one map apart.
    top = _group('Functional pressure %s' % result['date'].strftime('%Y-%m-%d %H:%M'), 'result',
                 [borders, buildings, zones, heat, more], True)
    document = {'type': 'CIMLayerDocument', 'version': '3.0.0', 'build': 36056, 'layers': [top['uRI']],
                'layerDefinitions': [top, borders, buildings, zones, heat, more, index] + each + [land]}
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(document, f, ensure_ascii=False, indent=1)
    return path


# ---------------------------------------------------------------- the city in 3D

def _in_scene(layer, lit=True):
    """Settings that a layer needs to stand in a scene."""
    layer.update(layerElevation={'type': 'CIMLayerElevationSurface', 'elevationSurfaceLayerURI': 'CIMPATH=fpa/ground.json'},
                 layer3DProperties={
                     'type': 'CIM3DLayerProperties', 'castShadows': lit, 'isLayerLit': lit, 'layerFaceCulling': 'None',
                     'maxDistance': -1, 'minDistance': -1, 'preloadTextureCutoffHigh': 0, 'preloadTextureCutoffLow': 0.25,
                     'textureCutoffHigh': 0.25, 'textureCutoffLow': 1, 'useCompressedTextures': True, 'verticalExaggeration': 1,
                     'exaggerationMode': 'ScaleZ', 'verticalUnit': {'uwkid': 9001}, 'lighting': 'OneSideDataNormal',
                     'optimizeMarkerTransparency': True})
    return layer


def _wall(color, height):
    """The outline of a zone as a wall of light."""
    line = dict(_stroke(rgb(color, 75), height), lineStyle3D='Wall')
    symbol = _polygon(line)
    symbol['symbol']['useRealWorldSymbolSizes'] = True
    return symbol


def _camera(result, zone=None):
    """Looks north over a zone, or over the whole city."""
    if zone:
        corners = [p for part in zone['rings'] for ring in part for p in ring]
        x, y = ((min(v) + max(v)) / 2 for v in zip(*corners))
        away = min(max(5 * math.sqrt(zone['area_ha'] * 1e4 / math.pi), 1500), 5000)
    else:
        x0, y0, x1, y1 = result['extent']
        x, y, away = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
    return {'type': 'CIMViewCamera', 'x': x, 'y': y - 0.82 * away, 'z': 0.62 * away, 'heading': 0, 'pitch': -35, 'roll': 0}


def _bookmarks(result):
    """The whole city and each zone, to fly to with one click."""
    places = [('Whole city', None)] + [('Zone %d' % z['no'], z) for z in result['zones']]
    return [{'type': 'CIMBookmark', 'name': name, 'camera': _camera(result, zone)} for name, zone in places]


def write_scene(result, path):
    """Write a map file with the whole city in 3D: every building with its height, on the heat map, inside the walls of the
    zones. ArcGIS Pro opens it with Import Map. Return its path."""
    made, fields = result['layers'], result['fields']
    name = result['scene'] = 'City in 3D %s' % result['date'].strftime('%Y-%m-%d %H:%M')
    buildings = _in_scene(_features('All buildings with their heights', made['buildings'], fields['buildings'], _unique(
        'USE', [(use, use, _polygon(_fill(color))) for use, color in building_colors(result, STONE)], 'Use'), 'USE', True,
        popupInfo=_popup('{USE}: {JOBS} jobs, {HEIGHT_M} m', [f[0] for f in fields['buildings']]),
        extrusion={'type': 'CIMFeatureExtrusion', 'extrusionType': 'Base', 'extrusionExpression': '[HEIGHT_M]',
                   'extrusionUnit': {'uwkid': 9001}}))
    zones = _in_scene(_features('Functional pressure zones', made['zones'], fields['zones'], _unique('ZONE_CLASS', [
        (value, label, _wall(*WALLS[value])) for value, label, _, _, _ in ZONE_STYLE], 'Kind of zone'), 'LABEL', True,
        popupInfo=_popup('Zone {ZONE_NO}: {LABEL}', [f[0] for f in fields['zones'] if f[0] != 'LABEL'])), lit=False)
    heat = dict(_raster('Job heat map (jobs per hectare)', made['density'], density_style(GLOW), True), transparency=0)
    ground = {'type': 'CIMElevationSurfaceLayer', 'name': 'Ground', 'uRI': 'CIMPATH=fpa/ground.json', 'description': 'Ground',
              'expanded': True, 'layerType': 'Operational', 'visibility': True, 'elevationMode': 'BaseGlobeSurface',
              'verticalExaggeration': 1, 'color': rgb(GROUND), 'surfaceTINShadingMode': 'Smooth'}
    sr = {'wkid': result['epsg']}
    scene = {'type': 'CIMMap', 'name': name, 'uRI': 'CIMPATH=fpa/city.json', 'layers': [v['uRI'] for v in (buildings, zones, heat)],
             'mapType': 'Scene', 'defaultViewingMode': 'SceneLocal', 'groundElevationSurfaceLayer': ground['uRI'],
             'spatialReference': sr, 'backgroundColor': rgb(NIGHT), 'colorModel': 'RGB', 'clippingMode': 'None',
             'nearPlaneClipDistanceMode': 'Automatic',
             'defaultExtent': dict(zip(('xmin', 'ymin', 'xmax', 'ymax'), result['extent']), spatialReference=sr),
             'defaultCamera': _camera(result, result['zones'][0] if result['zones'] else None), 'bookmarks': _bookmarks(result),
             'illumination': {'type': 'CIMIlluminationProperties', 'ambientLight': 45, 'illuminationSource': 'AbsoluteSunPosition',
                              'sunAzimuth': 300, 'sunAltitude': 38, 'sunPositionX': -0.68, 'sunPositionY': 0.39,
                              'sunPositionZ': 0.62, 'showStars': True, 'enableAmbientOcclusion': True,
                              'enableEyeDomeLighting': True}}
    document = {'type': 'CIMMapDocument', 'version': '3.0.0', 'build': 36056, 'mapDefinition': scene,
                'layerDefinitions': [buildings, zones, heat], 'elevationSurfaceLayerDefinitions': [ground]}
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(document, f, ensure_ascii=False, indent=1)
    return path
