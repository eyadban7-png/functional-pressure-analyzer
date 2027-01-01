"""Reads chosen columns and chosen parts of a remote Parquet file.

The Python that ships with ArcGIS Pro cannot open the building files of Overture Maps, because they are packed with ZSTD.
ArcGIS Pro has the ZSTD library itself (zstd.dll), so this module calls it and unpacks the pages with NumPy. Only what the
building files use is supported: flat columns, one level of lists, plain and dictionary pages.
"""
import ctypes
import os
import struct
import sys

import numpy as np

from .net import SourceUnavailable, get_range, get_ranges

FOOTER = 1 << 20                        # bytes read at the end of a file: enough for its description
BOOLEAN, INT32, INT64, INT96, FLOAT, DOUBLE, BYTES = range(7)
KINDS = {INT32: '<i4', INT64: '<i8', FLOAT: '<f4', DOUBLE: '<f8'}
PLAIN, PLAIN_DICTIONARY, RLE, RLE_DICTIONARY = 0, 2, 3, 8
ZSTD, NONE = 6, 0


# ---------------------------------------------------------------- ZSTD

class _Zstd(object):
    """The ZSTD library of ArcGIS Pro, found next to its programs or in its Python."""

    def __init__(self):
        self.lib = None
        for path in self.places():
            try:
                lib = ctypes.CDLL(path)
                lib.ZSTD_decompress.restype = lib.ZSTD_getFrameContentSize.restype = ctypes.c_size_t
                lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
                lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
                self.lib = lib
                return
            except (OSError, AttributeError):
                continue

    @staticmethod
    def places():
        """Where the library can be. The folders of ArcGIS Pro only, never the search path of Windows."""
        roots = [sys.prefix, sys.base_prefix, os.path.dirname(sys.executable)]
        out = [os.path.join(r, *p) for r in roots for p in (('Library', 'bin', 'zstd.dll'), ('Library', 'bin', 'libzstd.dll'),
                                                            ('zstd.dll',), ('..', 'zstd.dll'))]
        up = os.path.abspath(sys.prefix)
        for _ in range(5):                                      # ...\Pro\bin\Python\envs\arcgispro-py3 -> ...\Pro\bin
            up = os.path.dirname(up)
            out.append(os.path.join(up, 'zstd.dll'))
        return [p for i, p in enumerate(out) if os.path.isfile(p) and p not in out[:i]]

    def __call__(self, raw, size):
        if self.lib is None:
            return self.other(raw, size)
        out = ctypes.create_string_buffer(max(size, 1))
        n = self.lib.ZSTD_decompress(out, size, raw, len(raw))
        if self.lib.ZSTD_isError(n) or n != size:
            raise SourceUnavailable('A block of the building map is damaged.')
        return out.raw[:size]

    @staticmethod
    def other(raw, size):
        """Newer versions of Python and of ArcGIS Pro can unpack ZSTD themselves."""
        try:
            from compression import zstd                        # Python 3.14
            return zstd.decompress(raw)
        except ImportError:
            pass
        try:
            import pyarrow
            return pyarrow.decompress(raw, decompressed_size=size, codec='zstd', asbytes=True)
        except Exception:
            raise SourceUnavailable('This version of ArcGIS Pro cannot unpack the original building files.')


_unpacker = []


def unzstd(raw, size):
    if not _unpacker:
        _unpacker.append(_Zstd())
    return _unpacker[0](raw, size)


# ---------------------------------------------------------------- descriptions (Thrift, compact form)

def _varint(b, p):
    v = b[p]
    p += 1
    if v < 128:
        return v, p
    v &= 127
    shift = 7
    while True:
        x = b[p]
        p += 1
        v |= (x & 127) << shift
        if x < 128:
            return v, p
        shift += 7


def _value(b, p, kind):
    if kind in (4, 5, 6):                                       # whole numbers, zigzag
        v, p = _varint(b, p)
        return (v >> 1) ^ -(v & 1), p
    if kind == 8:
        n, p = _varint(b, p)
        return b[p:p + n], p + n
    if kind == 12:
        return _struct(b, p)
    if kind in (9, 10):
        head = b[p]
        p += 1
        n, kind = head >> 4, head & 15
        if n == 15:
            n, p = _varint(b, p)
        out = []
        for _ in range(n):
            if kind in (1, 2):
                v, p = b[p] == 1, p + 1
            else:
                v, p = _value(b, p, kind)
            out.append(v)
        return out, p
    if kind == 7:
        return struct.unpack_from('<d', b, p)[0], p + 8
    if kind == 3:
        return b[p], p + 1
    raise SourceUnavailable('The building files have a new form that this version cannot read.')


def _struct(b, p):
    """{number of the field: value}"""
    out, at = {}, 0
    while True:
        head = b[p]
        p += 1
        if head == 0:
            return out, p
        kind, step = head & 15, head >> 4
        if step:
            at += step
        else:
            v, p = _varint(b, p)
            at = (v >> 1) ^ -(v & 1)
        if kind in (1, 2):
            out[at] = kind == 1
        else:
            out[at], p = _value(b, p, kind)


# ---------------------------------------------------------------- pages

def _hybrid(b, p, end, width, count):
    """Runs of repeated values and of packed bits, the way Parquet stores levels and dictionary numbers."""
    if width == 0:
        return np.zeros(count, dtype=np.int32)
    parts, have, size = [], 0, (width + 7) // 8
    while have < count and p < end:
        head, p = _varint(b, p)
        if head & 1:
            n = (head >> 1) * 8
            bits = np.unpackbits(np.frombuffer(b, np.uint8, min((head >> 1) * width, end - p), p), bitorder='little')
            bits = bits[:len(bits) // width * width].reshape(-1, width)
            parts.append(bits.astype(np.int32) @ (1 << np.arange(width, dtype=np.int32)))
            p += (head >> 1) * width
            n = min(n, len(parts[-1]))
        else:
            n = min(head >> 1, count - have)
            parts.append(np.full(n, int.from_bytes(b[p:p + size], 'little'), dtype=np.int32))
            p += size
        have += n
    return np.concatenate(parts)[:count] if parts else np.zeros(count, dtype=np.int32)


def _plain(b, p, kind, count):
    if kind == BOOLEAN:
        return np.unpackbits(np.frombuffer(b, np.uint8, (count + 7) // 8, p), bitorder='little')[:count].astype(bool)
    if kind in KINDS:
        return np.frombuffer(b, KINDS[kind], count, p)
    if kind != BYTES:
        raise SourceUnavailable('The building files have a new form that this version cannot read.')
    out, read = np.empty(count, dtype=object), struct.Struct('<I').unpack_from
    for i in range(count):
        n = read(b, p)[0]
        out[i] = b[p + 4:p + 4 + n]
        p += 4 + n
    return out


class Column(object):
    """Values of one column in one part of a file: `values` holds the known ones, `row` the row of each of them."""

    def __init__(self, values, row, rows):
        self.values, self.row, self.rows = values, row, rows

    def full(self, missing):
        """One value per row."""
        kind = object if self.values.dtype == object else np.result_type(self.values.dtype, type(missing))
        out = np.full(self.rows, missing, dtype=kind)
        out[self.row] = self.values
        return out


def _column(raw, about, levels, rows):
    """Unpack all pages of one column."""
    kind, codec, total = about[1], about[4], about[5]
    deepest, repeats = levels
    p, seen, table, values, level, again = 0, 0, None, [], [], []
    while seen < total:
        head, p = _struct(raw, p)
        body, p = raw[p:p + head[3]], p + head[3]
        form = head[1]
        if form == 2:                                           # dictionary
            table = _plain(_open(body, codec, head[2]), 0, kind, head[7][1])
            continue
        if form == 0:
            about_page = head[5]
            n, encoding, at = about_page[1], about_page[2], 0
            b = _open(body, codec, head[2])
            found = []
            for top in (repeats, deepest):
                if top:
                    size = struct.unpack_from('<I', b, at)[0]
                    found.append(_hybrid(b, at + 4, at + 4 + size, int(top).bit_length(), n))
                    at += 4 + size
                else:
                    found.append(None)
        elif form == 3:
            about_page = head[8]
            n, encoding = about_page[1], about_page[4]
            a, c = about_page[6], about_page[5]                 # bytes of the repetition and of the definition levels
            found = [_hybrid(body, 0, a, int(repeats).bit_length(), n) if repeats else None,
                     _hybrid(body, a, a + c, int(deepest).bit_length(), n) if deepest else None]
            b = body[a + c:]
            if about_page.get(7, True):
                b = _open(b, codec, head[2] - a - c)
            at = 0
        else:
            continue
        rep, deep = found
        known = n if deep is None else int((deep == deepest).sum())
        if encoding in (PLAIN_DICTIONARY, RLE_DICTIONARY):
            v = table[_hybrid(b, at + 1, len(b), b[at], known)] if known else table[:0]
        elif encoding == RLE and kind == BOOLEAN:
            v = _hybrid(b, at + 4, len(b), 1, known).astype(bool)
        elif encoding == PLAIN:
            v = _plain(b, at, kind, known)
        else:
            raise SourceUnavailable('The building files have a new form that this version cannot read.')
        values.append(v)
        level.append(np.ones(n, bool) if deep is None else deep == deepest)
        again.append(np.zeros(n, bool) if rep is None else rep > 0)
        seen += n
    if not values:
        return Column(np.zeros(0, KINDS.get(kind, object)), np.zeros(0, np.int64), rows)
    row = np.cumsum(~np.concatenate(again)) - 1
    values = [v for v in values if len(v)] or values[:1]
    return Column(np.concatenate(values), row[np.concatenate(level)], rows)


def _open(body, codec, size):
    if codec == ZSTD:
        return unzstd(body, size)
    if codec == NONE:
        return body
    raise SourceUnavailable('The building files are packed in a new way that this version cannot read.')


# ---------------------------------------------------------------- files

class ParquetFile(object):
    """One remote file. Reading its description takes one or two small requests."""

    def __init__(self, url, size):
        self.url, self.size = url, int(size)
        n = min(FOOTER, self.size)
        tail = get_range(url, self.size - n, n)
        if tail[-4:] != b'PAR1':
            raise SourceUnavailable('The building files have a new form that this version cannot read.')
        length = struct.unpack('<I', tail[-8:-4])[0]
        if length + 8 > n:
            tail = get_range(url, self.size - length - 8, length + 8)
        about, _ = _struct(tail[len(tail) - 8 - length:-8], 0)
        self.levels, self.columns = {}, []
        self._tree(about[2], 1, about[2][0].get(5, 0), '', 0, 0)
        self.parts = [(g[3], {self._name(c[3]): c[3] for c in g[1]}) for g in about[4]]        # rows, columns of every part

    @staticmethod
    def _name(column):
        return '.'.join(v.decode('utf-8') for v in column[3])

    def _tree(self, schema, i, children, path, deep, again):
        """Number of definition and repetition levels of every column."""
        for _ in range(children):
            e = schema[i]
            name = path + e[4].decode('utf-8')
            kind = e.get(3, 0)
            d, r = deep + (kind > 0), again + (kind == 2)
            if e.get(5):
                i = self._tree(schema, i + 1, e[5], name + '.', d, r)
            else:
                self.levels[name] = d, r
                self.columns.append(name)
                i += 1
        return i

    def span(self, part, name):
        """Smallest and largest number of a column in one part, or None when the file does not tell."""
        about = self.parts[part][1].get(name, {}).get(12) or {}
        kind = {DOUBLE: '<d', FLOAT: '<f', INT32: '<i', INT64: '<q'}.get(self.parts[part][1].get(name, {}).get(1))
        low, high = about.get(6, about.get(2)), about.get(5, about.get(1))
        if not kind or low is None or high is None:
            return None
        return struct.unpack(kind, low)[0], struct.unpack(kind, high)[0]

    def read(self, parts, names, progress=None):
        """[{name: Column}] for the chosen parts."""
        names = [n for n in names if n in self.levels]
        ranges = []
        for k in parts:
            for n in names:
                c = self.parts[k][1][n]
                start = min(c[9], c.get(11) or c[9])
                ranges.append((start, c[7]))
        got = get_ranges(self.url, ranges, gap=1 << 17, block=6 << 20, progress=progress)
        out = []
        for i, k in enumerate(parts):
            rows, about = self.parts[k]
            out.append({n: _column(got[i * len(names) + j], about[n], self.levels[n], rows) for j, n in enumerate(names)})
        return out
