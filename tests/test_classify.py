import ast
import os
import re

import pytest

from fpa import classify
from fpa.classify import BASES, guess_use, load_rules, load_sectors, load_uses

CASES = {
    # Saudi municipal class names, as written in real layers
    'سكني فيلات': 'NONE', 'سكني عمائر': 'NONE', 'سكني فيلات عمائر': 'NONE', 'مناطق الإسكان المعتمد': 'NONE',
    'تجاري محلي': 'RETAIL2', 'تجاري رئيسي': 'RETAIL', 'مركز خدمة تجاري': 'RETAIL', 'أسواق تجارية متنوعة': 'RETAIL',
    'معارض السيارات': 'RETAIL', 'مخصص تجاري ليس ضمن مركز خدمة': 'RETAIL', 'محطة وقود': 'RETAIL',
    'سكني - تجاري': 'MIX_HOME', 'سكني تجاري متعدد الإستخدام': 'MIX_HOME', 'سكني اداري': 'MIX_HALF',
    'سكني سياحي إداري': 'MIX_HALF', 'تجاري إداري': 'MIX_OFFICE', 'مكاتب وبنوك': 'OFFICE',
    'خدمات تعليمية': 'EDUCATION', 'جامعة': 'EDUCATION', 'رياض أطفال': 'EDUCATION', 'خدمات صحية': 'HEALTH',
    'مستشفى': 'HEALTH', 'محطة صرف صحي': 'OTHER', 'خدمات دينية': 'WORSHIP', 'جامع': 'WORSHIP', 'مسجد': 'WORSHIP',
    'خدمات حكومية': 'PUBLIC', 'المستودعات والورش والصناعات الخفيفة': 'LOGISTICS', 'صناعات متوسطة': 'INDUSTRY',
    'مستودعات ذات خطورة منخفضة': 'LOGISTICS', 'مرسى سفن': 'LOGISTICS', 'ترفيهي بحري': 'LEISURE', 'فنادق': 'HOTEL',
    'الحدائق والمنتزهات والنوادي الرياضية': 'NONE', 'ممرات المشاه': 'NONE', 'مواقف السيارات': 'NONE',
    'محور رئيسي': 'MIX_OFFICE', 'محور ثانوي': 'MIX_OFFICE', 'محور': 'NONE', 'جزر الشوارع': 'NONE', 'شارع محلي': 'NONE', 'بحيرة': 'NONE', 'مقبرة': 'NONE',
    'قنوات تصريف السيول والأمطار': 'NONE', 'أراضي فضاء': 'NONE', 'مشاريع القرى المتكاملة': 'NONE',
    'خدمات إقليمية': 'OTHER', 'مطار': 'OTHER', 'تنمية خاصة': 'UNKNOWN', 'استثماري': 'UNKNOWN',
    'مناطق منظمة بالمنطقة المركزية': 'MIX_OFFICE', 'إستثمارات أمانة': 'UNKNOWN', 'مناطق تحت الدراسة': 'UNKNOWN', 'منطقة الحماية الأولى': 'UNKNOWN',
    # San Francisco Planning codes
    'CIE': 'COMMUNITY', 'MED': 'HEALTH', 'MIPS': 'OFFICE', 'MIXED': 'MIX_OFFICE', 'MIXRES': 'MIX_HOME',
    'PDR': 'INDUSTRY', 'RETAIL/ENT': 'RETAIL', 'VISITOR': 'HOTEL', 'RESIDENT': 'NONE', 'OPENSPACE': 'NONE',
    'VACANT': 'NONE',
    # OpenStreetMap landuse values and common English names
    'commercial': 'RETAIL', 'retail': 'RETAIL', 'industrial': 'INDUSTRY', 'residential': 'NONE', 'farmland': 'NONE',
    'cemetery': 'NONE', 'education': 'EDUCATION', 'religious': 'WORSHIP', 'brownfield': 'NONE', 'depot': 'LOGISTICS',
    'Central Business District': 'OFFICE', 'Retail park': 'RETAIL', 'Business Park': 'OFFICE',
    'Car park': 'NONE', 'Parks and gardens': 'NONE', 'Theme park': 'LEISURE', 'Mixed Use': 'MIX_HOME',
    'Commercial-Office-Large': 'OFFICE', 'Commercial-Parking Garage': 'NONE', 'Dormitory': 'NONE', 'Inn': 'HOTEL',
    'Club-Private': 'LEISURE', 'Store-Super Market': 'RETAIL', 'Industrial-Warehouse-1-Story': 'LOGISTICS',
    'Commercial / Office': 'MIX_OFFICE', 'Residential with ground floor retail': 'MIX_HOME',
    'Government offices': 'PUBLIC', 'Port': 'LOGISTICS', 'Airport': 'OTHER', 'Transportation & Utility': 'OTHER',
    'Hotel': 'HOTEL', 'Hospital': 'HEALTH', 'Single Family Homes': 'NONE', 'Vacant Land': 'NONE',
    # Codes that carry no meaning on their own
    '1001': 'UNKNOWN', '': 'UNKNOWN', 'Zone X': 'UNKNOWN',
}


@pytest.mark.parametrize('name', list(CASES))
def test_guess(name):
    assert guess_use(name) == CASES[name]


def test_tables_are_consistent():
    sectors, uses = load_sectors(), load_uses()
    assert {u for u, _ in load_rules()} <= set(uses)
    for s in sectors.values():
        assert s.basis in BASES and s.m2_per_job > 0 and s.source
    for u in uses.values():
        for code, rule in u.parts:
            assert code in sectors and rule in ('all', 'ground', 'two', 'above', 'half')


def test_figures_outside_hca_follow_from_the_two_sources():
    """HCA gives no density for these sectors; the value must equal the CBECS ratio times the HCA office figure."""
    s = load_sectors()
    office = s['OFFICE'].m2_per_job / s['OFFICE'].usable
    for code, feet in (('EDUCATION', 1314), ('HEALTH', 604), ('WORSHIP', 2656), ('COMMUNITY', 2082), ('OTHER', 1360)):
        assert s[code].m2_per_job == pytest.approx(feet / 507 * office, abs=0.06)
        assert s[code].basis == 'GEA' and 'CBECS' in s[code].source


def test_hca_values_are_inside_the_published_range():
    s = load_sectors()
    for code, low, high in (('OFFICE', 10, 13), ('RETAIL', 15, 20), ('INDUSTRY', 36, 47), ('LOGISTICS', 70, 95),
                            ('LEISURE', 30, 300), ('PUBLIC', 12, 12)):
        assert low <= s[code].m2_per_job <= high


def test_survey_set():
    hca, survey = load_sectors(), load_sectors('CBECS')
    assert survey['OFFICE'].m2_per_job == pytest.approx(507 * 0.09290304, abs=0.05) and survey['OFFICE'].usable == 1
    assert survey['INDUSTRY'].m2_per_job == hca['INDUSTRY'].m2_per_job          # CBECS leaves out manufacturing
    assert all(survey[c].m2_per_job / survey[c].usable >= hca[c].m2_per_job / hca[c].usable for c in hca)


def _real_names():
    """Names as planning offices write them, in many languages: (language, use, name)."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'real_names.txt'), encoding='utf-8') as f:
        for line in f:
            if line.strip() and not line.startswith('#'):
                language, use, names = line.strip().split('|')
                for name in names.split(';'):
                    yield language, use, name.strip()


def _read_list(name):
    """(language, right uses, use the tool reads) for every name of a list in the folder data."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', name), encoding='utf-8') as f:
        rows = [line.strip().split('|') for line in f if line.strip() and not line.startswith('#')]
    return [(language, set(use.split('/')), guess_use(name)) for language, use, names in rows for name in names.split(';')]


def _named(name):
    """(name, right uses, use the tool reads) for every name of a list in the folder data."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', name), encoding='utf-8') as f:
        rows = [line.strip().split('|') for line in f if line.strip() and not line.startswith('#')]
    return [(x.strip(), set(use.split('/')), guess_use(x)) for _, use, names in rows for x in names.split(';')]


@pytest.mark.parametrize('name, names, languages', [('official_classes.txt', 650, 38), ('detailed_names.txt', 1198, 32), ('national_classes.txt', 849, 28)])
def test_lists_of_names(name, names, languages):
    """Classes of laws, national standards and city plans, and detailed uses such as "Food and beverage"."""
    read = _read_list(name)
    jobs = lambda use: use not in ('NONE', 'UNKNOWN')
    assert len(read) == names and len({r[0] for r in read}) == languages
    assert sum(got in want or (got == 'RETAIL2' and 'RETAIL' in want) for _, want, got in read) >= 0.98 * len(read)
    assert sum(jobs(got) != any(map(jobs, want)) for _, want, got in read) <= 0.01 * len(read)


def test_names_that_hold_the_word_of_another_use():
    """A school forest is a forest, "5-storey" is no store, and "طبيعي" (natural) does not hold the word for selling."""
    assert [(name, got) for name, want, got in _named('look_alikes.txt') if want != {got}] == []


def test_general_words_beside_a_known_use_change_nothing():
    """"Zona de oficinas" is offices. A word counts only as a whole word: hospitality is no hospital, pathology no path."""
    names = _named('names_with_general_words.txt')
    assert len(names) == 224 and [(name, got) for name, want, got in names if want != {got}] == []
    assert guess_use('zone') == guess_use('منطقة أخرى') == guess_use('Other land') == guess_use('land use') == 'UNKNOWN'


def test_most_names_are_read_without_the_list_of_known_names(monkeypatch):
    """The rules and the word model alone, as for a name the tool has never seen."""
    monkeypatch.setattr(classify, '_NAMES', {'': 'UNKNOWN'})
    for name in ('official_classes.txt', 'detailed_names.txt', 'national_classes.txt'):
        read = _read_list(name)
        assert sum(got in want or (got == 'RETAIL2' and 'RETAIL' in want) for _, want, got in read) >= 0.97 * len(read)


def test_known_names_have_one_use_and_any_spelling_finds_them():
    uses = set(load_uses())
    assert {classify._CODE.get(u, u) for u in classify._by_heart().values()} <= uses
    for name in ('CENTRO  URBANO', 'centro-urbano', 'Centro Urbano (2)'):
        assert guess_use(name) == 'MIX_OFFICE'


CENTRES = {
    'RETAIL': 'Shopping center; Centro comercial; Centre commercial; Einkaufszentrum; Winkelcentrum; Centrum handlowe; Alışveriş merkezi; '
              'Торговый центр; 购物中心; مرکز خرید; Trung tâm thương mại; Pusat perbelanjaan; مركز تجاري; מרכז קניות',
    'HEALTH': 'Medical center; Centro de salud; Centre de santé; Gezondheidscentrum; Sağlık merkezi; Медицинский центр; مركز صحي; '
              'Trung tâm y tế; Centro sanitario',
    'LEISURE': 'Sports center; Centro cultural; Centre sportif; Kulturzentrum; Kültür merkezi; Культурный центр; 体育中心; Centro deportivo; '
               'Centre de loisirs; Centro sportivo; مركز ثقافي',
    'OFFICE': 'Business center; Centro de negocios; Centro direzionale; Бизнес-центр; مركز أعمال',
    'LOGISTICS': 'Distribution center; Centro logístico; Logistikzentrum; Centre logistique; 物流中心',
    'EDUCATION': 'Education center; Centro educativo; Eğitim merkezi',
    'COMMUNITY': 'Community center',
}


def test_a_centre_of_something_is_not_the_city_centre():
    wrong = [(name, use, guess_use(name)) for use, names in CENTRES.items() for name in names.split('; ') if guess_use(name) != use]
    assert len(wrong) <= 1, wrong


def test_names_in_many_languages():
    """At least 95% are read correctly, and land without jobs is almost never given jobs or the other way round."""
    same = lambda want, got: want == got or (want, got) in (('HOME', 'NONE'), ('RETAIL', 'RETAIL2'))
    jobs = lambda use: use not in ('HOME', 'NONE', 'UNKNOWN')
    read = [(language, use, guess_use(name)) for language, use, name in _real_names()]
    assert len(read) > 700 and len({r[0] for r in read}) >= 34
    assert sum(same(use, got) for _, use, got in read) >= 0.95 * len(read)
    assert sum(jobs(use) != jobs(got) for _, use, got in read) <= 0.03 * len(read)


@pytest.mark.parametrize('name', ['Zone 4', 'Area B', 'Block 12', 'Other', 'District', 'منطقة', 'قطعة رقم 7', 'حي', 'Autre',
                                  'Sonstiges', '其他', 'その他'])
def test_names_that_say_nothing(name):
    assert guess_use(name) == 'UNKNOWN'


@pytest.mark.parametrize('name', ['R1', 'C-2', 'ZRM 3 A', 'U13', 'НП 4', 'https://example.org/plans/office.pdf', 'market_plan.pdf', 'shop@example.org'])
def test_codes_and_links_are_not_guessed(name):
    """R1 means homes in one city and roads in the next. The user can say what a code means under Options."""
    assert guess_use(name) == 'UNKNOWN'


# Fields of a layer with a few of their names, as found in public layers. The first one holds the land uses.
FIELDS = [
    ('LU_DESC: Single Family; Retail; Light Industrial; Office; School', 'ZONING: R-1; C-2; M-1; R-3; C-1', 'CITY: Oakland; Commerce; Industry; Springfield',
     'SOURCE: Assessor; Office of Planning; Field survey'),
    ('USO_SUELO: Residencial; Comercial; Industrial; Equipamiento', 'BARRIO: La Merced; San Miguel; El Hospital; Las Flores',
     'PROPIETARIO: Municipio; Privado; Banco de la Nación; Iglesia'),
    ('categoria: Residenziale; Commerciale; Istruzione; Ospedale; Parcheggio', 'quartiere: Mercato; Porto; Chiaia; Vomero'),
    ('الاستعمال: سكني; تجاري; خدمات تعليمية; حديقة; مسجد', 'البلدية: بلدية الشرفية; بلدية المطار; بلدية الجامعة; بلدية أبحر',
     'المالك: الأمانة; وزارة التعليم; مواطن; شركة'),
    ('Markanvändning: Bostäder; Industri; Handel; Skola; Park', 'Ägare: Kommunal; Privat; Staten', 'Kommun: Malmö; Lund; Industristaden'),
    ('用途地域: 第一種住居地域; 商業地域; 工業地域; 準工業地域', '市区町村: 川口市; 中央区; 港区; 商工町'),
    ('Funktion: Wohnen; Gewerbe; Schule; Krankenhaus; Wald', 'Gemeinde: Markt Schwaben; Bad Aibling; Neuhaus', 'Quelle: Stadtplanungsamt; Luftbild 2016; Kataster'),
]


@pytest.mark.parametrize('fields', FIELDS, ids=[f[0].split(':')[0] for f in FIELDS])
def test_the_field_with_the_land_uses_is_found(fields):
    """Names of districts, owners and sources sound like land uses too."""
    score = [classify.field_score(title, {name: 10 for name in names.split('; ')}) for title, names in (f.split(': ', 1) for f in fields)]
    assert max(score) == score[0] > 0.5 and max(score[1:]) < 0.3, score


def test_a_field_without_land_uses_scores_nothing():
    assert classify.field_score('Name', {}) == classify.field_score('Name', {'': 50}) == 0
    assert classify.field_score('CODE', {'R1': 5, 'R2': 9, 'C-1': 7}) == classify.field_score('ID', {'12': 5, '14': 9}) == 0
    homes = {'Homes': 50, 'Park': 5}                            # found, but only when there is nothing better
    assert 0 < classify.field_score('Type', homes) < 0.02 < classify.field_score('Land use', homes) < 0.25


@pytest.mark.parametrize('name, use', [
    ('OPENSPACE', 'NONE'), ('OpenArea', 'NONE'), ('WATERBODY', 'NONE'), ('Condo', 'NONE'), ('ParkingLot', 'NONE'), ('VacantLand', 'NONE'),
    ('SINGLEFAMILY', 'NONE'), ('StreetROW', 'NONE'), ('OFFICEBUILDING', 'OFFICE'), ('ShoppingCenter', 'RETAIL'), ('PRIMARYSCHOOL', 'EDUCATION')])
def test_words_written_together(name, use):
    assert guess_use(name) == use


@pytest.mark.parametrize('name, use', [
    ('B-1 Community Business', 'RETAIL'), ('12111 - Insediamenti industriali', 'INDUSTRY'), ('OV plochy veřejné vybavenosti', 'COMMUNITY'),
    ('S - območje stanovanj', 'NONE'), ('Savrupmāju apbūves teritorija (DzS1)', 'NONE'), ('5-star hotel', 'HOTEL'), ('LES HOSPODARSKY', 'NONE')])
def test_a_code_beside_the_name_is_passed_over(name, use):
    assert guess_use(name) == use


@pytest.mark.parametrize('name, use', [
    ('Javna i društvena namjena - osnovna škola', 'EDUCATION'), ('JAVNA I DRUŠTVENA NAMJENA - ZDRAVSTVENA', 'HEALTH'),
    ('Samhällsfunktion; Reningsverk', 'OTHER'), ('Publiskā apbūve (Ps - sporta būve)', 'LEISURE'), ('Javna i društvena namjena', 'COMMUNITY')])
def test_the_detail_after_a_general_use_decides(name, use):
    assert guess_use(name) == use


@pytest.mark.parametrize('name', ['Chợ', 'Y TẾ', 'Đại học', 'KHO BÃI', 'Bãi đỗ xe', 'Лес', 'АЗС', 'Bar', 'Weg', 'Bos'])
def test_short_words_are_not_codes(name):
    assert guess_use(name) != 'UNKNOWN'


def test_homes_with_something_else():
    """Homes with shops or offices share the building. With another use that has jobs, that use counts."""
    assert guess_use('Vivienda y comercio') == guess_use('Wohnen und Gewerbe') == 'MIX_HOME'
    assert guess_use('Industrial y Residencial') == guess_use('Productivo y Residencial') == 'INDUSTRY'


def test_mixed_names():
    for name in ('Wohnen / Handel', 'Vivienda + Comercio', 'Konut + Ticaret', '住宅/商业'):
        assert guess_use(name) == 'MIX_HOME', name
    assert guess_use('Commerces et bureaux') in ('MIX_OFFICE', 'RETAIL', 'OFFICE')


def test_sample_names():
    """The code, the English name and the Arabic name of every land use in the sample data mean the same."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'package', 'make_sample.py')
    if not os.path.exists(path):
        pytest.skip('only in the source tree')
    with open(path, encoding='utf-8') as f:
        text = f.read()
    names = ast.literal_eval(text[text.index('NAMES = {') + 8:text.index('}', text.index('NAMES = {')) + 1])
    for code, (english, arabic) in names.items():
        assert guess_use(code or '') == guess_use(english) == guess_use(arabic), code


@pytest.mark.parametrize('name', ['planning_words', 'more_names'])
def test_known_names(name):
    """Every planning word and everyday word, in 85 languages, is read the way the lists say."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'package', 'words', name + '.txt')
    if not os.path.exists(path):
        pytest.skip('only in the source tree')
    code = {'HOME': 'NONE', 'MIXED': 'MIX_HOME', 'CENTRE': 'MIX_OFFICE'}
    wrong, n = [], 0
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip() and not line.startswith('#'):
                language, use, names = line.strip().split('|')
                for x in (x.strip() for x in names.split(';')):
                    n += 1
                    if code.get(guess_use(x), guess_use(x)) not in {code.get(u, u) for u in use.split('/')}:
                        wrong.append((language, x, use, guess_use(x)))
    assert n > 3000 and len(wrong) <= n * 0.005, wrong


def test_names_in_the_film():
    """The film shows how the tool reads some names. The tool must really read them like that."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'video', 'film', 'film.js')
    if not os.path.exists(path):
        pytest.skip('only in the source tree')
    with open(path, encoding='utf-8') as f:
        text = f.read()
    names = re.search(r"^(\[\[.+?\]\])\.forEach\(\(\[word, use\]", text, re.M).group(1)
    names = ast.literal_eval(names)
    assert len(names) >= 9
    for name, use in names:
        assert guess_use(name) == use, name
