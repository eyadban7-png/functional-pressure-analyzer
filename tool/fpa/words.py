"""Reads land use names in many languages with a small word model.

The model learned the names of land uses, shops, offices, schools and so on in about 100 languages. It looks at pieces
of words, so it also understands forms it has never seen, for example "Gewerbegebiet Nord".
"""
import os
import re
import unicodedata
import zlib

import numpy as np

USES = ('HOME', 'NONE', 'MIXED', 'RETAIL', 'OFFICE', 'INDUSTRY', 'LOGISTICS', 'PUBLIC', 'COMMUNITY', 'EDUCATION', 'HEALTH',
        'WORSHIP', 'LEISURE', 'HOTEL', 'OTHER', 'UNKNOWN', 'CENTRE')                      # CENTRE: the centre of a city
SIZE = 1 << 19
FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'words.npz')
MODEL = None

_LETTERS = str.maketrans({'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ٱ': 'ا', 'ى': 'ي', 'ی': 'ي', 'ې': 'ي', 'ک': 'ك', 'ڪ': 'ك', 'ة': 'ه',
                          'ۀ': 'ه', 'ہ': 'ه', 'ؤ': 'و', 'ـ': None, '\u200c': ' ', '\u200b': None, 'ß': 'ss', 'ı': 'i',
                          'ø': 'o', 'ł': 'l', 'đ': 'd', 'æ': 'ae', 'œ': 'oe', 'ə': 'e', 'ʻ': "'", 'ʼ': "'", '’': "'", '‘': "'"})
# Marks that change nothing for the reader: accents, Hebrew points, Arabic vowel signs, direction signs.
_MARKS = re.compile('[\u0300-\u036f\u0591-\u05c7\u064b-\u065f\u0670\u200e\u200f\u202a-\u202e]')
_WIDE = re.compile('[\u0e00-\u0fff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]')   # scripts without spaces
_SPLIT = re.compile(r"[^\w\u0300-\u036f\u0900-\u0fff\u1000-\u109f\u1780-\u17ff']+")


def normalise(text):
    """Lower case, one form for every letter, no accents, single spaces."""
    t = unicodedata.normalize('NFKC', str(text)).lower().translate(_LETTERS)
    t = unicodedata.normalize('NFC', _MARKS.sub('', unicodedata.normalize('NFD', t)))
    return re.sub(r'\d+', ' ', _SPLIT.sub(' ', t).replace('_', ' ')).strip()


def has_no_spaces(text):
    """True for Chinese, Japanese, Thai and other scripts in which one or two signs can be a whole name."""
    return bool(_WIDE.search(text))


def features(text):
    """Numbers of the word pieces in a name."""
    out = set()
    for word in normalise(text).split():
        w = '<%s>' % word
        out.add('=' + word)
        for n in (1, 2, 3, 4) if _WIDE.search(word) else (3, 4, 5, 6):
            for i in range(len(w) - n + 1):
                out.add(w[i:i + n])
    return np.array(sorted(zlib.crc32(x.encode('utf-8')) % SIZE for x in out), dtype=np.int64)


def _load():
    global MODEL
    with np.load(FILE) as f:
        coef = np.zeros((SIZE, f['coef'].shape[1]), dtype=np.float32)
        coef[f['used']] = f['coef'] * f['scale']
        MODEL = coef, f['bias']


def classify(text):
    """Best use of a name and how sure the model is (0 to 1)."""
    if MODEL is None:
        _load()
    f = features(text)
    if not len(f):
        return 'NONE', 0.0
    score = MODEL[0][f].sum(axis=0) / np.sqrt(len(f)) + MODEL[1]
    p = np.exp(score - score.max())
    p /= p.sum()
    k = int(p.argmax())
    return USES[k], float(p[k])
