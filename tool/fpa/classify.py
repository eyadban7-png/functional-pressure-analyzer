"""Figures of each job sector, and the automatic reading of land use names in any language."""
import csv
import os
import re
from collections import OrderedDict

from . import words

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')

# Share of a storey counted in each measurement basis, starting from the outline seen on a map (gross external area).
# HCA 2015: GEA to GIA is a reduction of 5% (2.12); GIA to NIA 15-20% (2.11), 10% for shops (2.10).
GIA_OF_GEA = 0.95
NIA_OF_GIA = 0.825
NIA_OF_GIA_RETAIL = 0.90
BASES = ('NIA', 'GIA', 'GEA')

_LETTERS = str.maketrans({'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ٱ': 'ا', 'ى': 'ي', 'ة': 'ه', 'ؤ': 'و', 'ـ': None})
_MARKS = re.compile('[\u064b-\u0652\u0670\u200e\u200f\u202a-\u202e]')


HCA, SURVEY = 'HCA', 'CBECS'      # the two sets of floor area per job


class Sector(object):
    def __init__(self, row, densities=HCA):
        self.code = row['code']
        self.name = row['name']
        survey = densities == SURVEY and row['survey_m2_per_job']
        self.m2_per_job = float(row['survey_m2_per_job'] if survey else row['m2_per_job'])
        self.basis = 'GEA' if survey else row['basis']
        self.range = row['published_range']
        self.floor_height = float(row['floor_height_m'])
        self.default_floors = float(row['default_floors'])
        cap = row['max_floors_from_height']
        self.max_floors_from_height = float(cap) if cap else float('inf')
        self.color = row['color']
        self.source = row['survey_source'] if densities == SURVEY else row['source']

    @property
    def usable(self):
        """Counted floor area per square metre of mapped outline."""
        if self.basis == 'GEA':
            return 1.0
        if self.basis == 'GIA':
            return GIA_OF_GEA
        return GIA_OF_GEA * (NIA_OF_GIA_RETAIL if self.code == 'RETAIL' else NIA_OF_GIA)


class Use(object):
    """How the storeys of a building on this kind of land are used: a list of (sector code, rule)."""

    def __init__(self, row):
        self.code, self.name = row['code'], row['name']
        self.parts = [tuple(p.split(':')) for p in row['parts'].split(';') if p]

    @property
    def label(self):
        return self.name


def _rows(name):
    with open(os.path.join(DATA, name), encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load_sectors(densities=HCA):
    """Sector settings with floor area per job from the HCA guide (full occupancy) or the CBECS survey (as found)."""
    return OrderedDict((r['code'], Sector(r, densities)) for r in _rows('sectors.csv'))


def load_uses():
    return OrderedDict((r['code'], Use(r)) for r in _rows('uses.csv'))


def load_rules():
    return [(r['use'], re.compile(r['pattern'])) for r in _rows('class_rules.csv')]


def normalise(text):
    """One spelling for the variants people type: hamza and taa marbuta forms, marks, case, separators.

    A slash stays, because "Commercial / Office" names two uses and "Commercial-Office" names one.
    """
    t = _MARKS.sub('', str(text)).translate(_LETTERS).lower()
    t = re.sub(r'[\s_\-–—,،.()]+', ' ', t)
    return re.sub(r' ?[/\\] ?', ' / ', t).strip()


_RULES = None
SURE = 0.5                  # the word model decides only when it is at least this sure (it can also answer "says nothing")
_ONLY_ARABIC = re.compile('^[\u0621-\u064a\\W\\d]+$')
_ENGLISH = re.compile("^[a-z\\W\\d]+$")
_NOT_ENGLISH = re.compile(r'\b(et|de|du|des|la|le|les|di|da|del|della|dos|las|los|con|por|para|und|der|van|het|een|og|och|ja|dan|ve)\b')
_PARTS = re.compile(r'[/\\+&,;|،、・·()\[\]{}]|\s[-–—]\s')
_AND = re.compile(r'\s(?:and|with|et|avec|y|e|con|com|i|cu|și|und|mit|en|met|og|och|med|ja|a|és|и|і|й|та|с|з|και|με|ve|ile|و|با|اور|dan|dengan|và|na)\s|和|与|與|及び|および|及|และ|및|(?<=[^\W\d_]{4})-(?=[^\W\d_]{4})', re.I)
_DETAIL = re.compile(r'\s[-–—]\s?|[-–—]\s|[;:()\[\]]')
_SPECIAL = {'HOTEL', 'HEALTH', 'EDUCATION', 'WORSHIP', 'LEISURE', 'LOGISTICS'}
_DETAILS = dict([(use, _SPECIAL) for use in ('RETAIL', 'OFFICE', 'INDUSTRY')] + [('OTHER', _SPECIAL | {'NONE'})] + [
    (use, _SPECIAL | {'PUBLIC', 'OTHER', 'OFFICE'}) for use in ('COMMUNITY', 'PUBLIC', 'UNKNOWN')])          # what may follow a general use
_MIX = {frozenset(('HOME', 'RETAIL')): 'MIX_HOME', frozenset(('HOME', 'OFFICE')): 'MIX_HALF',
        frozenset(('RETAIL', 'OFFICE')): 'MIX_OFFICE', frozenset(('HOME', 'RETAIL', 'OFFICE')): 'MIX_HOME'}


def guess_use(value):
    """Use code for a land use name in any language; UNKNOWN when the name says nothing (for example a bare number)."""
    return read_name(value)[0]


def read_name(value):
    """(use code, how sure from 0 to 1). A name found in the list or by a rule is sure."""
    global _RULES
    if _RULES is None:
        _RULES = load_rules()
    value = _JOINED.sub(' ', str(value))
    known, value = _known(value), _without_code(value)
    text = normalise(value)
    if not text or text.replace(' ', '').isdigit() or _ADDRESS.search(value):
        return 'UNKNOWN', 0.0
    known = known or _known(value)
    if known:
        return _CODE.get(known, known), 1.0
    plain = _ONLY_ARABIC.match(text) or (_ENGLISH.match(text) and _is_english(text))
    for use, pattern in _RULES:                 # exact wording rules, tested on municipal layers
        if (plain or pattern.pattern.startswith('^')) and pattern.search(text):
            return use, 1.0
    if _is_code(value):
        return 'UNKNOWN', 0.0
    return _any_language(value)


def is_open(value):
    """True for land without buildings by its name, such as parks, roads and empty land. Homes are not open land."""
    name = _without_code(_JOINED.sub(' ', str(value)))
    return read_name(value)[0] == 'NONE' and not _HOMES.search(normalise(name)) and words.classify(name)[0] != 'HOME'


_HOMES = re.compile(r'سكن|فيلا|فلل|عماره|عمارات|عمائر|اسكان|شقق|منازل|بيوت|\bresid|housing|apartment|dwelling|\bvillas?\b|\bhomes?\b|\bhouses?\b|\bflats\b|famil')
_JOINED = re.compile('(?<=[a-zà-ÿ])(?=[A-ZÀ-Þ])')               # SportGround is Sport Ground
_ADDRESS = re.compile(r'://|www\.|@|\.(pdf|jpe?g|png|tiff?|html?|dwg|shp|docx?)\b', re.I)                   # a link or a file, no name


_CODE_FIRST = re.compile(r'\s*([^\W\d_]{0,3}[\d.\-]*\d[^\W_]*(?:[.\-]\w{1,3})*|[^\W\d_](?=[\s_.:)–—-])|[^\W\d_]{2,3}(?:[.\-][^\W\d_]{1,2})?(?=[\s:)–—]))[\s_.:)–—¿-]+')


def _without_code(value):
    """The name without the code before it: "B-1 Community Business", "OV plochy veřejné vybavenosti", "S - housing"."""
    found = _CODE_FIRST.match(value)
    rest = value[found.end():] if found else ''
    code = found.group(1) if found else ''
    if len(re.findall(r'[^\W\d_]', rest)) > 3 and (len(code) == 1 or re.search(r'\d', code) or (code.isupper() and not rest.isupper())):
        return rest
    return value


def _is_code(value):
    """True for R1, C-2 or ZRM 3 A, and for a single short word. Every city means something else by them."""
    found = re.findall(r'[^\W\d_]+', value)
    short = [len(w) < 3 and w.isascii() or len(w) < 4 and w.isupper() and not _ACCENT.search(w) for w in found]
    return all(short) or (len(found) == 1 and len(found[0]) < 4 and not words.has_no_spaces(found[0]))


_ACCENT = re.compile('[À-ÖØ-ɏḀ-ỿ]')                             # "Y TẾ" and "KHO BÃI" are words, not codes


def _by_heart():
    """{name: use} of names with one clear use: planning words, and classes of laws, standards and city plans."""
    global _NAMES
    if _NAMES is None:
        with open(os.path.join(DATA, 'names.txt'), encoding='utf-8') as f:
            _NAMES = {name: use for use, names in (line.rstrip('\n').split('|') for line in f) for name in names.split('; ')}
    return _NAMES


def _known(value):
    """Use of a name that is known by heart, alone or beside general words. None when it is not known."""
    name = words.normalise(value)
    return _by_heart().get(name) or _without_general(name)


def _general_words():
    """{where: words that say nothing about the use beside them}, such as zone, area, land for."""
    global _GENERAL
    if _GENERAL is None:
        _GENERAL = {'before': set(), 'after': set(), 'link': set(), 'front': set(), 'back': set()}
        with open(os.path.join(DATA, 'general_words.txt'), encoding='utf-8') as f:
            for line in f:
                if not line.startswith('#') and '|' in line:
                    where, names = line.split('|')
                    _GENERAL[where].update(filter(None, map(words.normalise, names.split(';'))))
        for joined, alone in (('front', 'before'), ('back', 'after')):          # with a space between, in scripts that need none
            _GENERAL[alone].update(filter(words.has_no_spaces, _GENERAL[joined]))
    return _GENERAL


def _without_general(name):
    """Use of the known name that is left without the general words: "Zona de oficinas" is offices. None when nothing is known."""
    general, found, step = _general_words(), {name}, [name]
    for depth in range(4):
        shorter = []
        for text in step:
            w = text.split()
            shorter += [' '.join(w[k:]) for k in (3, 2, 1) if ' '.join(w[:k]) in general['before'] or depth and ' '.join(w[:k]) in general['link']]
            shorter += [' '.join(w[:-k]) for k in (3, 2, 1) if ' '.join(w[-k:]) in general['after'] or depth and ' '.join(w[-k:]) in general['link']]
            wide = words.has_no_spaces(text)
            if depth or wide:
                shorter += [text[k:] for k in range(1, min(len(text) - 1, 20)) if text[:k] in general['front']]
            for k in range(1, min(len(w[-1]) - 1 if w else 0, 16)):
                if w[-1][-k:] in general['back']:
                    rest = text[:-k]
                    shorter += [rest] if wide else [rest] + [rest[:-len(e)] for e in ('s', 'es', 'n', 'en', 'e') if rest.endswith(e)]
        step = [x for x in dict.fromkeys(x.strip() for x in shorter) if len(x) > 1 and x not in found]
        found.update(step)
        known = [x for x in step if x in _by_heart()]
        if known:
            return _by_heart()[max(known, key=len)]
    return None


def _is_english(text):
    """True when most longer words are words that English land use names contain, or two of them written together."""
    global _WORDS
    if _WORDS is None:
        with open(os.path.join(DATA, 'english_words.txt'), encoding='utf-8') as f:
            _WORDS = set(f.read().split())

    def known(w):
        return w in _WORDS or (w.endswith('s') and w[:-1] in _WORDS)
    found = [known(w) or any(known(w[:k]) and known(w[k:]) for k in range(3, len(w) - 2)) for w in re.findall('[a-z]{3,}', text)]
    return not _NOT_ENGLISH.search(text) and (all(found) or (sum(found) > 1 and 3 * sum(found) >= 2 * len(found)))


_WORDS = _NAMES = _GENERAL = None
_CODE = {'HOME': 'NONE', 'MIXED': 'MIX_HOME', 'CENTRE': 'MIX_OFFICE'}             # what the words lead to


def _any_language(value):
    """(use code, how sure): the word model, on the whole name and on its parts, so that "Wohnen / Handel" is read as mixed."""
    def pieces(split, names):
        return [p for name in names for p in split.split(name)
                if words.normalise(p) and (words.normalise(p) in _by_heart() or not _is_code(p))]

    def uses(names, least):                                     # in their order, without what is not clear
        known = [_by_heart().get(words.normalise(n)) for n in names]
        found = [(k, 1) if k else words.classify(n) for n, k in zip(names, known)]
        return ['RETAIL' if use == 'RETAIL2' else use for use, sure in found if sure >= least and use != 'UNKNOWN']
    parts = pieces(_PARTS, [value])
    clear, joined = uses(parts, SURE), uses(pieces(_AND, parts), 0.65)
    mixed = _MIX.get(frozenset(clear)) or ('HOME' in joined and _MIX.get(frozenset(joined)))
    if mixed:
        return mixed, SURE
    use, sure = words.classify(value)
    jobs = [u for u in joined if u not in ('HOME', 'NONE')]
    if 'HOME' in joined and jobs and (sure < SURE or use in ('HOME', 'NONE', 'UNKNOWN')):      # with shops or offices, or the main use first
        main = 'MIXED' if 'RETAIL' in jobs else 'MIX_HALF' if 'OFFICE' in jobs else joined[0]
        return _CODE.get(main, main), SURE
    levels = pieces(_DETAIL, [value])
    if len(levels) > 1:                                         # "Public use - primary school": the detail comes last
        general, detail = (uses(levels[:1], SURE) or ['UNKNOWN'])[0], uses(levels[-1:], 0.9)
        if detail and detail[0] in _DETAILS.get(general, ()):
            return detail[0], 0.9
    if sure < SURE:
        jobs = [u for u in clear if u not in ('HOME', 'NONE')]
        use = (use if use in jobs else jobs[0]) if jobs else 'NONE' if clear else 'UNKNOWN'
    return _CODE.get(use, use), max(sure, SURE) if use != 'UNKNOWN' else 0.0


# Words in the name of a field that holds land use names, and of fields that hold something else. Without accents.
_USE_FIELD = re.compile(
    r'land ?use|\blulc|zoning|\buses?\b|usage|\busos?|uso (del|do) |destin|zweck|zonif|zoneam|zonage|calific|clasific|qualif|activi|categ|'
    r'occup|ocupac|affect|vocat|utili[sz](?!ateur)|foncti|funct|funkt|funkc|funzi|nutz|widmung|festsetz|gebruik|bestem|anvend|anvand|andamal|arealform|formal\b|arealbr|'
    r'kaytto|otstarv|sihtot|kasutus|przezn|uzytk|vyuzi|hasznal|ovezet|folosin|kullan|fonks|lejan|nitelik|\braba\b|namen|namjen|izmant|naudoj|paskirt|'
    r'xrisi|chrisi|karbari|yeud|shimush|su ?dung|muc ?dich|loai ?dat|mdsd|chuc ?nang|penggun|guna ?tanah|guna ?lahan|peruntuk|pola ?ruang|lahan|'
    r'назнач|предназн|признач|использ|використ|землепольз|землекорист|функц|вид\b|разрешен|κατηγορι|χρησ|ייעוד|יעוד|שימוש|استعمال|استخدام|نشاط|کاربر|उपयोग|การใช|ประเภท|'
    r'用途|用地|使用|利用|地类|地類|地目|分区|分區|性质|功能|용도|이용|지목')
_OTHER_FIELD = re.compile(
    r'munic|barri|bairro|distri|depart|provin|region|\bstate|country|\bpais|\bpays|commun|comun[ei]|gemeen|gemeind|kommune?\b|kunta|\bobec|\bobce|okres|'
    r'gmin|powiat|wojew|opcin|opstin|naselj|novad|pagast|savivald|localit|quartier|mahalle|mukim|daerah|negeri|kecamat|kelurah|kabupat|\bdesa|owner|'
    r'propi?et|propriet|eigena|eigent|titular|\bagare|\bejer|omistaja|vlastnik|wlasciciel|tulajdonos|sahib|malik|pemilik|chu so huu|street|calle|\brua\b|\brue\b|strasse|address|direcc|adres|\bkab|\bkec\b|\bkel\b|\bprov\b|source|sumber|fuente|fonte|quelle|user|editor|creator|created|'
    r'edited|date|fecha|\burl|link|foto|photo|image|observ|coment|comment|bemerk|anmerk|remark|\bnotes?\b|\bnota|sheet|\bfile|colou?r|\brgb|guid|global ?id|metho|metod|status|'
    r'period|building name|project|\bcity\b|\btown\b|county|\bward\b|parish|borough|village|suburb|neighbo|subdiv|\bzip|postcode|ciudad|ciutat|cidade|citta|'
    r'\bville\b|stadt(?!plan)|miasto|mesto|grad\b|sehir|semt|\bilce|kota\b|thanh pho|quan huyen|'
    r'بلدي|مدينه|المدينه|\bحي\b|\bالحي\b|شارع|مالك|مصدر|محافظ|امانه|تاريخ|شهر|محله|город|район|улиц|собств|источн|владел|місто|власник|град\b|'
    r'δημος|περιοχ|πηγη|ιδιοκτ|רחוב|עיר|שכונ|בעל|市区|町村|市町|所有|街道|权属|權屬|来源|來源|시군|읍면|소유|जिला|จังหวัด|อำเภอ|ตำบล')


def field_score(title, count):
    """How much a field looks like the one with the land use names, 0 when it does not. `count` is {name: how often}."""
    filled = {name: n for name, n in count.items() if name}
    if not filled:
        return 0.0
    total = float(sum(filled.values()))
    read = {name: read_name(name) for name in filled}
    known = lambda name: 0.0 if read[name][0] == 'UNKNOWN' else max(0.0, read[name][1] * 2 - 1)          # half sure counts nothing
    share = (sum(map(known, filled)) / len(filled) + sum(known(name) * n for name, n in filled.items()) / total) / 2
    kinds = len({use for name, (use, _) in read.items() if use != 'NONE' and known(name) > 0})
    title = words.normalise(title)
    named = bool(_USE_FIELD.search(title)) - 0.7 * bool(_OTHER_FIELD.search(title))
    if not kinds:                                               # only homes and parks: the run then says that there are no jobs
        return (0.2 if named > 0 else 0.01) * share
    content = share * (0.15 + 0.85 * min(kinds, 6) / 6.0) * (0.5 + total / sum(count.values()) / 2)
    score = content + 0.3 * named
    return score if content > 0.05 and score > 0.15 else 0.0
