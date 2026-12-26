"""Builds the three files that let the tool read land use names in many languages, all in tool/data:

    words.npz           the word model
    english_words.txt   the words by which the tool knows an English name
    names.txt           names it knows by heart: planning words, and classes of laws, standards and city plans

    python make_words.py <id-tagging-schema.tgz> <wikidata.json>
    python make_words.py names                  only names.txt

Sources: names and search terms of the OpenStreetMap iD presets (ISC licence), names from Wikidata (CC0),
the lists in words and in tests/data, written for this tool. Needs scikit-learn, but not for names.txt.
The tool itself needs only NumPy.
"""
import json
import os
import re
import sys
import tarfile

import numpy as np
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'tool'))
from fpa import words                                                          # noqa: E402

# OpenStreetMap preset -> use. The longest matching start wins; an empty use leaves the preset out.
OSM = {}
for use, starts in {
    'HOME': 'landuse/residential building/residential building/house building/apartments building/detached building/semidetached_house building/terrace building/bungalow building/dormitory building/static_caravan building/cabin building/houseboat landuse/residential/apartments landuse/residential/gated',
    'RETAIL': 'shop landuse/retail landuse/commercial building/commercial building/retail building/supermarket building/kiosk amenity/restaurant amenity/cafe amenity/fast_food amenity/bar amenity/pub amenity/food_court amenity/ice_cream amenity/marketplace amenity/fuel amenity/car_wash amenity/car_rental amenity/pharmacy amenity/biergarten amenity/internet_cafe',
    'OFFICE': 'office building/office amenity/bank amenity/bureau_de_change amenity/money_transfer amenity/coworking_space',
    'PUBLIC': 'office/government office/diplomatic office/administrative office/political_party amenity/police amenity/fire_station amenity/townhall amenity/courthouse amenity/prison amenity/post_office building/civic building/public building/government building/fire_station landuse/military military amenity/ranger_station',
    'INDUSTRY': 'craft landuse/quarry landuse/industrial building/industrial building/manufacture man_made/works shop/car_repair amenity/crematorium building/brewery',
    'LOGISTICS': 'building/warehouse landuse/harbour landuse/port landuse/depot industrial/port industrial/warehouse shop/storage_rental amenity/post_depot building/silo building/storage_tank man_made/silo industrial/depot industrial/distributor landuse/industrial/warehouse',
    'EDUCATION': 'amenity/school amenity/kindergarten amenity/college amenity/university amenity/language_school amenity/music_school amenity/driving_school amenity/childcare amenity/prep_school amenity/training amenity/research_institute education building/school building/university building/college building/kindergarten landuse/education office/educational_institution office/research',
    'HEALTH': 'healthcare amenity/hospital amenity/clinic amenity/doctors amenity/dentist amenity/veterinary amenity/nursing_home building/hospital emergency/ambulance_station',
    'WORSHIP': 'amenity/place_of_worship amenity/monastery building/church building/mosque building/temple building/synagogue building/cathedral building/chapel building/religious building/shrine landuse/religious office/religion',
    'COMMUNITY': 'amenity/community_centre amenity/social_centre amenity/social_facility landuse/institutional office/association office/ngo office/charity amenity/refugee_site amenity/townhall/community',
    'LEISURE': 'leisure amenity/cinema amenity/theatre amenity/arts_centre amenity/library amenity/nightclub amenity/casino amenity/gambling amenity/studio amenity/exhibition_centre amenity/conference_centre amenity/events_venue amenity/planetarium tourism/museum tourism/gallery tourism/zoo tourism/theme_park tourism/aquarium building/stadium building/sports_hall building/sports_centre building/pavilion building/grandstand building/museum landuse/winter_sports golf/course club/sport',
    'HOTEL': 'tourism/hotel tourism/motel tourism/hostel tourism/guest_house tourism/chalet tourism/apartment tourism/camp_site tourism/caravan_site tourism/resort leisure/resort building/hotel tourism/alpine_hut tourism/love_hotel',
    'OTHER': 'power/plant power/substation man_made/wastewater_plant man_made/water_works aeroway/aerodrome aeroway/terminal public_transport/station amenity/bus_station amenity/ferry_terminal railway/station building/train_station building/transportation landuse/landfill amenity/waste_transfer_station telecom/data_center man_made/gasometer amenity/recycling_centre',
    'NONE': 'landuse/farmland landuse/farmyard landuse/farm landuse/forest landuse/meadow landuse/orchard landuse/vineyard landuse/grass landuse/cemetery landuse/basin landuse/reservoir landuse/greenfield landuse/brownfield landuse/construction landuse/allotments landuse/flowerbed landuse/village_green landuse/recreation_ground landuse/railway landuse/garages landuse/greenhouse_horticulture landuse/plant_nursery landuse/pond landuse/aquaculture landuse/animal_keeping leisure/park leisure/garden leisure/nature_reserve leisure/common leisure/dog_park leisure/playground leisure/picnic_table natural waterway highway amenity/parking amenity/grave_yard building/garage building/garages building/barn building/greenhouse building/farm_auxiliary building/shed building/construction building/roof building/ruins building/cowshed building/stable shop/vacant office/vacant place/square amenity/motorcycle_parking building/farm place/farm',
    '': 'highway/crossing highway/traffic_signals highway/stop highway/give_way highway/street_lamp highway/milestone highway/turning highway/mini_roundabout highway/speed_camera highway/bus_stop highway/elevator highway/steps highway/corridor highway/raceway highway/services highway/rest_area natural/tree natural/peak natural/saddle natural/volcano natural/cave natural/geyser natural/stone natural/rock natural/hot_spring natural/spring natural/arch waterway/dam waterway/fuel waterway/lock waterway/sanitary waterway/water_point waterway/weir leisure/picnic leisure/bleachers leisure/fire_pit leisure/slipway leisure/outdoor_seating leisure/bird_hide leisure/firepit leisure/bandstand leisure/sauna leisure/swimming_area shop/yes office/yes healthcare/yes craft/yes playground golf shop shop/kiosk',
}.items():
    for s in starts.split():
        OSM.setdefault(s, use)
OSM['shop'] = 'RETAIL'
MAIN = ('landuse/', 'building/', 'office', 'amenity/school', 'amenity/hospital', 'amenity/place_of_worship', 'tourism/hotel',
        'amenity/restaurant', 'amenity/cafe', 'amenity/marketplace', 'shop', 'leisure/park', 'amenity/parking', 'healthcare')


def osm_use(key):
    parts = key.split('/')
    for n in range(len(parts), 0, -1):
        if '/'.join(parts[:n]) in OSM:
            return OSM['/'.join(parts[:n])]
    return ''


def split(values):
    for v in values if isinstance(values, list) else [values]:
        for x in re.split(r'[;,،、\n]+', v or ''):
            x = re.sub(r'<[^>]+>|\{[^}]+\}', '', x).strip()
            if 1 < len(x) <= 60 or (x and ord(x[0]) > 0x2E80):
                yield x


def read(tgz, wiki):
    """Rows of (language, name, use, weight, source, key)."""
    rows, other = [], []
    with tarfile.open(tgz) as t:
        for m in t.getmembers():
            if '/dist/translations/' not in m.name or not m.name.endswith('.min.json'):
                continue
            lang = os.path.basename(m.name)[:-9]
            body = json.load(t.extractfile(m)).get(lang) or {}
            for key, item in ((body.get('presets') or {}).get('fields') or {}).items():
                if isinstance(item, dict):                      # "Height", "District", "Owner": words that name no use
                    other += [(lang, x, 'UNKNOWN', 2, 'osm-field', key) for x in split(item.get('label') or [])]
                    if key == 'address':
                        for v in (item.get('placeholders') or {}).values():
                            other += [(lang, x, 'UNKNOWN', 4, 'osm-field', key) for x in split(v)]
            for key, item in ((body.get('presets') or {}).get('presets') or {}).items():
                use = osm_use(key)
                if not use or not isinstance(item, dict):
                    continue
                main = key in ('shop', 'office') or key.startswith(MAIN[:2]) or key in MAIN
                for kind, w in (('name', 3 if main else 1), ('terms', 1.5 if main else 0.5), ('aliases', 1)):
                    for x in split(item.get(kind) or []):
                        rows.append((lang, x, use, w, 'osm-' + kind, key))
    with open(wiki, encoding='utf-8') as f:
        for c in json.load(f):
            if re.search('webcomic|album|film|song|novel|episode|painting|video game|village|genus|journal', c['about'] or ''):
                continue                                        # a work or a place that only has the same name
            for lang, names in c['words'].items():
                for i, x in enumerate(names):
                    if 1 < len(x) <= 50 or (x and ord(x[0]) > 0x2E80):
                        rows.append((lang, x, c['use'], 4 if i == 0 else 1.5, 'wiki', c['concept']))
    with open(os.path.join(HERE, 'words', 'planning_words.txt'), encoding='utf-8') as f:
        for line in f:
            if line.strip() and not line.startswith('#'):
                lang, use, names = line.strip().split('|')
                rows += [(lang, x.strip(), use, 20, 'plan', use) for x in names.split(';')]
    taken = {(r[0], w) for r in rows if r[3] >= 1 for w in words.normalise(r[1]).split() if len(w) > 2 or ord(w[0]) > 0x2E80}
    return rows + [r for r in other if not any((r[0], w) in taken for w in words.normalise(r[1]).split())]


PLAIN = """a above access accessory accommodation accommodations accounts acre acres activity adult aged agencies
agricultural agriculture agro air airport airports all allowed amenities amenity an ancillary and animal annex annual
apartments apiary aquaculture arable archive archives area areas armory armoury arts asphalt assembly assisted
associated associations asylum at attached auction auto automobile available avenue aviation back banana banking bar
bare barracks barren bars basic beach beaches below belt big bldg block bodies bogs bottling boulevard brick broad
broadcast broadleaved broker brokerage building buildings built bulk bungalow bungalows burial burnt bus bush bushes
bushland business by camp camps canal cane canopy capital car care carport cars cassava castle cattle cement cemetery
center central centre ceremonies ceremony charging chemical child childcare church churches cinema citrus city civic
civil class classes classified clay cleared clearing clinic clinics club clubs coach coastal coconut code coffee
college colleges combined committee common communal communication communications complex complexes component compound
comprehensive concrete condo condominium conifer coniferous connected conservation construction consulting consumer
container containers continuous contractor contractors convenience convention conversion cooking coop cooperative
cooperatives core corner correction correctional corridor cottage cotton council country county courier court courts
courtyard creek cremation crop crops cultivated cultivation cultural current cutting daily dairy dam day dead dealer
dealers deciduous dedicated deer defence defense delivery dense density dental department derelict desalination
detached developed development diplomatic discontinuous disposal distribution district districts ditches dock docks
dockyard dockyards doctors dormitories dormitory downtown drainage dressing drive dry dunes duplex dwelling dwellings
easement east eating ecological edge education educational elderly electric electrical electricity electronic
elementary embankment embassies embassy embroidery emergency employee employees employment enclave energy engineering
entertainment environment environmental equipment establishment establishments estate estates estuaries estuarine
estuary event events evergreen exhibition existing express extensive extra extraction extractive fabrication
facilities facility factory fallow family farm farming farms fast federal fence ferry fertiliser fifth financial fire
first fisheries fishery fishing fitness five flats flex flooded floodplain floodplains floor floors fodder food for
foreshore forest forestry fort fortress foundries foundry fountain four fourplex fraternity free frontage fuel full
funeral future galleries gallery garage garages garden gardening gardens garment garments gas gated general
geothermal glacier glaciers godown godowns golf goods government grain grassland grasslands grazing green greenbelt
greenhouse greenhouses grocer grocers grocery gross ground grounds group gym gymnasium half hall halls hangar hangars
harbor harbour harvested hawker hazardous health healthcare heathland heavy hedge height helipad herb heritage high
higher highrise historic home homes horizontal horticultural hospital hospitality hospitals hostel hostels hotel
hotels house household houses housing hydrant hydrants ice idle immediate in income incubator indoor industrial
industries industry informal information infrastructure inner innovation inside institution institutional
institutions insurance intensification intensity intensive interchange interim intermediate internal irrigated
irrigation islamic isolated jail jetties jetty joinery junior key kiln kilns kindergarten kiosk kiosks labor
laboratory labour lagoon lagoons lake land landfill lands landscape landscaped landscaping landuse large later
laundries laundry law leaved legal leisure less level levels libraries library life light lime limited line liquor
live livestock living loading local lodge lodging logistics long lorry lot lots lounge low lower lowrise lumber
luxury machinery mail main maintenance maize major mall malls mangrove mangroves manor manufacture manufactured
manufacturing marina marinas marine maritime market markets marsh marshes mass meat media medical medium memorial
merchandise metal metro metropolitan mews mid middle midrise midtown military mill mills mine mineral minerals mines
mining minor misc miscellaneous mixed mobile modern monument moors more morgue mosque mosques motel motels motor
motorcycle movie multi multifamily multiple multiunit municipal museum museums music national native natural nature
navy near neighborhood neighborhoods neighbourhood new night no non north not number nunnery nurseries nursery
nursing oasis oat occupancy occupied ocean of off office offices oil oilseed old olive on one only onshore open
openspace operation or orchard orchards organization organizations oriented other others outdoor outer outlet outlets
over owned packing paddock paddocks paddy palm pan pans paper parade parcel park parking parks partial partly
passenger pasture pastures path paths patterns pd peat pedestrian per performance performances performing permanent
permitted personal petrol petroleum pharmaceutical pharmacies pharmacy physical piggery pine pineapple pitches place
planned plant plantation plantations planted plants plaza plazas plot plots plus podium police polytechnic pond ponds
pool pools port ports post postal potato poultry power presbytery preschool preservation prestige primary prime
printing prison private processing produce production products professional prohibited property protected protection
provisional psychiatric public pulp pulses pumping quarantine quarries quarry quarter quay quays radio rail railroad
railway railways raised ranch ranches rangeland rank rapid realty rear recreation recreational recycling
redevelopment refineries refinery refuge regional registry regulated related religion religious renewable rent rental
repair research reservation reserve reserved reservoir reservoirs residence residences residential resort resorts
resource resources restaurant restaurants restricted retirement rice right riparian river rivers road rock rocks
rocky rooftop rooms root roots row rowhouse rowhouses rubber runway rural safety sale sales salon saltpan sand sands
sandy sanitary savanna savannah scenic school schools science scientific sclerophyllous scrap scrub sea seaport
second secondary section sediment seed seedling semi seminaries seminary senior service serviced services settlement
settlements several sewage sewer shallow shared sheep shelter shelters sheriff ship shipping shipyard shop shopping
shops short showroom showrooms shrine shrub shrubland shrubs side single site sites six skiing slip slope slopes
sludge slum slums small smelter snow soap social solar solid sorghum soy space spaces sparsely special specialised
specialized spinning split sport sporting sports square squatter stable stables stadium stadiums staff stall stalls
standard state station stations steel steppe stock storage store stores storey storeys stories stormwater story
strata stream street streets strip structure structures student students studies studio studios sub substation
substations suburban sugar sunflower super supermarket supermarkets supply support surface surgeries swimming
synagogue tailings tailoring tall tank tanks tannery taxi technical technology telecommunication telecommunications
telephone temple temples temporary ten tennis tent terminal terminals terrace terraced terrain tertiary textile the
theater theaters theatre theatres thicket thickets third three tidal timber to total tourism tourist tourists tower
town townhouse townhouses tractor trade trades trading traditional trail trails training tram trams tramway
transformer transit transitional transmission transport transportation transshipment travel treated treatment tree
trees tribal triplex truck tundra tunnel two type types under underground undeveloped unirrigated unit units
universities university unknown unplanned unspecified unused up upland uplands upper uptown urban urgent use used
uses utilities utility vacant various vegetated vegetation vehicle vehicles vertical veterinary viaduct village
villas vineyard vineyards visitor vocational walk warehouse warehouses warehousing waste water waterbodies
watercourse waterfront waterway waterways way weaving wedding wedge welfare wells west wetland wetlands wharves wheat
wholesale wholesaling wide wildlife wind wineries winery with without wood wooded woodland woodlands wool worker
workers working works workshop workshops worship yard yards youth zone zoned zones zoning zoo""".split()


def english(rows):
    """Words of three letters and more that English land use names are made of."""
    seen = set(PLAIN)
    for lang, x, use, w, src, key in rows:
        if lang.lower() in ('en', 'en-gb', 'en-us', 'en-au', 'en-nz', 'en-ca'):
            seen.update(re.findall('[a-z]{3,}', words.normalise(x)))
    return sorted(w for w in seen if len(w) > 2)


def matrix(names):
    at, col = [0], []
    for x in names:
        f = words.features(x)
        col.append(f)
        at.append(at[-1] + len(f))
    col = np.concatenate(col)
    size = np.maximum(np.diff(at), 1)
    return sparse.csr_matrix((np.repeat(1 / np.sqrt(size), np.diff(at)).astype(np.float32), col, at),
                             shape=(len(names), words.SIZE))


def fit(rows, c=30):
    from sklearn.linear_model import LogisticRegression
    best = {}
    for lang, x, use, w, src, key in rows:                     # one row per spelling and use
        k = words.normalise(x)
        if k:
            best.setdefault(k, {}).setdefault(use, 0)
            best[k][use] = min(best[k][use] + w, 20)
    names, uses, weight = [], [], []
    for k, u in best.items():
        for use, w in u.items():
            names.append(k), uses.append(words.USES.index(use)), weight.append(w * w / sum(u.values()))
    model = LogisticRegression(C=c, max_iter=200, tol=1e-3)
    model.fit(matrix(names), np.array(uses), sample_weight=np.array(weight))
    return model.coef_.T.astype(np.float32), model.intercept_.astype(np.float32), len(names)


def save(coef, bias, path):
    top = np.abs(coef).max(axis=1)
    used = np.flatnonzero(top > 0.02)
    scale = np.float32(np.abs(coef).max() / 32000)
    np.savez_compressed(path, used=used.astype(np.int32), coef=np.round(coef[used] / scale).astype(np.int16), scale=scale,
                        bias=bias)
    print('saved', path, len(used), 'features', os.path.getsize(path) // 1024, 'KB')


def by_heart():
    """Names with one clear use. A spelling that means different things in different languages is left to the word model."""
    found = {}
    lists = [os.path.join(HERE, 'words', name + '.txt') for name in ('planning_words', 'more_names')]
    lists += [os.path.join(os.path.dirname(HERE), 'tests', 'data', name + '.txt')
              for name in ('real_names', 'official_classes', 'detailed_names', 'national_classes')]
    lists.append(os.path.join(HERE, 'words', 'source_names.txt'))
    for path in lists:
        written = set(found) if path == lists[-1] else ()       # the lists written for this tool come first
        with open(path, encoding='utf-8') as f:
            for line in f:
                if line.strip() and not line.startswith('#'):
                    language, use, names = line.strip().split('|')
                    use = {'MIX_HOME': 'MIXED', 'MIX_OFFICE': 'CENTRE'}.get(use, use)              # one code for each use
                    for x in names.split(';'):
                        if '/' not in use and len(words.normalise(x)) > 1 and words.normalise(x) not in written:
                            found.setdefault(words.normalise(x), set()).add(use)
    clear = {}
    for name, uses in found.items():
        if 'HOME' in uses:                                   # the lists say NONE for homes too
            uses.discard('NONE')
        if len(uses) == 1:
            clear.setdefault(min(uses), []).append(name)
    with open(os.path.join(os.path.dirname(HERE), 'tool', 'data', 'names.txt'), 'w', encoding='utf-8', newline='\n') as f:
        for use in sorted(clear):
            f.write('%s|%s\n' % (use, '; '.join(sorted(clear[use]))))
    print(sum(map(len, clear.values())), 'names known by heart,', sum(len(u) != 1 for u in found.values()), 'left to the word model')
    return found


if __name__ == '__main__':
    by_heart()
    if sys.argv[1] == 'names':
        sys.exit()
    rows = read(sys.argv[1], sys.argv[2])
    print(len(rows), 'names,', len({r[0] for r in rows}), 'language codes')
    if len(sys.argv) > 3:                                    # check: learn from Wikidata and planning words, test on OSM
        train = [r for r in rows if not r[4].startswith('osm')]
        coef, bias, n = fit(train)
        words.MODEL = (coef, bias)
        test = [r for r in rows if r[4] == 'osm-name' and r[5].startswith(('landuse/', 'building/', 'amenity/', 'office'))
                and r[5].count('/') < 2 and r[0] not in ('en',)]
        known = {words.normalise(r[1]) for r in train}
        for title, part in (('all', test), ('not in the training words', [r for r in test if words.normalise(r[1]) not in known])):
            same = lambda a, b: a == b or {a, b} <= {'HOME', 'NONE'}
            got = [words.classify(r[1]) for r in part]
            for t in (0, .3, .4, .5, .6, .7):
                sure = [(g, r) for g, r in zip(got, part) if g[1] >= t]
                right = sum(same(g[0], r[2]) for g, r in sure)
                print(title, len(part), 'threshold', t, 'answered %.3f' % (len(sure) / len(part)), 'right of answered %.3f' % (right / max(len(sure), 1)))
        sys.exit()
    coef, bias, n = fit(rows)
    print(n, 'different spellings learned')
    data = os.path.join(os.path.dirname(HERE), 'tool', 'data')
    save(coef, bias, os.path.join(data, 'words.npz'))
    path = os.path.join(data, 'english_words.txt')
    with open(path, encoding='utf-8') as f:                  # words that were added by hand stay
        known = set(f.read().split())
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(sorted(known | set(english(rows)))) + '\n')
