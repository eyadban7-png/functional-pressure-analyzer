"""What the tool does when an online source fails or changes. Nothing here needs the internet."""
import datetime
import http.server
import os
import struct
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from fpa import net, overture, parquet, sentinel


def _item(day, first=True):
    """One image as the two archives describe it."""
    names = {k: k if first else sentinel.OTHER[k] for k in sentinel.OTHER}
    asset = {'href': 'https://example.org/x.tif', 'proj:transform': [10, 0, 499980, 0, -10, 4200000]}
    p = {'datetime': day + 'T18:58:09Z', 'eo:cloud_cover': 3.0, 'proj:code': 'EPSG:32610', 'view:sun_elevation': 27.7,
         'view:sun_azimuth': 164.4}
    if first:
        p.update({'mgrs:utm_zone': 10, 'mgrs:latitude_band': 'S', 'mgrs:grid_square': 'EG'})
    return {'id': 'S2B_MSIL2A_X_R113_T10SEG_Y', 'properties': p, 'assets': {v: asset for v in names.values()}}


def _archives(monkeypatch, one, two):
    """Answers of the two archives: a list of days, or None when it does not answer."""
    asked = []

    def answer(url, body=None):
        k = [a for a, _ in sentinel.SEARCH].index(url)
        asked.append(k)
        days = (one, two)[k]
        if days is None:
            raise net.SourceUnavailable('no answer')
        return {'features': [_item(d, k == 0) for d in days] + [{'id': 'broken'}]}
    monkeypatch.setattr(sentinel, 'get_json', answer)
    return asked


END = datetime.datetime(2026, 12, 25)


def test_the_first_archive_is_enough_when_it_has_new_images(monkeypatch):
    asked = _archives(monkeypatch, ['2026-12-21', '2026-12-14'], ['2026-12-24'])
    assert [s.day for s in sentinel.search((0, 0), until=END)] == ['2026-12-21', '2026-12-14'] and asked == [0]


@pytest.mark.parametrize('one', [None, [], ['2026-06-01']])
def test_the_second_archive_steps_in(monkeypatch, one):
    """The first archive is down, empty, or gets no new images any more."""
    asked = _archives(monkeypatch, one, ['2026-12-21'])
    got = sentinel.search((0, 0), until=END)
    assert [s.day for s in got] == ['2026-12-21'] and asked == [0, 1]
    assert got[0].tile == '10SEG' and got[0].epsg == 32610 and got[0].offset == 1000 and got[0].sure


def test_older_images_are_used_when_nothing_is_newer(monkeypatch):
    _archives(monkeypatch, ['2026-06-01'], None)
    assert [s.day for s in sentinel.search((0, 0), until=END)] == ['2026-06-01']
    _archives(monkeypatch, None, None)
    with pytest.raises(net.SourceUnavailable):
        sentinel.search((0, 0), until=END)


def test_an_image_that_cannot_be_read_is_passed_over(monkeypatch):
    items = [_item('2026-12-21'), _item('2026-12-14')]
    items[0]['assets'] = {k: dict(v, href='s3://bucket/x.jp2') for k, v in items[0]['assets'].items()}
    monkeypatch.setattr(sentinel, 'get_json', lambda url, body=None: {'features': items})
    assert [s.day for s in sentinel.search((0, 0), until=END)] == ['2026-12-14']

    def clear(scene, r0, r1, c0, c1):
        if scene in broken:
            raise net.SourceUnavailable('no answer')
        return np.ones(((r1 - r0) // 2, (c1 - c0) // 2), dtype=bool)
    monkeypatch.setattr(sentinel, 'clear', clear)
    broken = ['b']
    with ThreadPoolExecutor(2) as pool:
        assert [v.mean() for v in sentinel.skies(pool, ['a', 'b', 'c'], 0, 20, 10, 40)] == [1, 0, 1]
        broken.append('d')
        with pytest.raises(net.SourceUnavailable):
            sentinel.skies(pool, ['b', 'd'], 0, 20, 10, 40)
        assert sentinel.skies(pool, [], 0, 20, 10, 40) == []


def _tiff(values, bits):
    """A small TIFF of one block, packed the way the archives do it."""
    side = values.shape[0]
    if bits in (8, 16):
        raw = values.astype('<u%d' % (bits // 8)).tobytes()
    else:
        parts = np.unpackbits(values.astype('>u2').view(np.uint8).reshape(side, side, 2), axis=2)[:, :, 16 - bits:]
        raw = np.packbits(parts.reshape(side, -1), axis=1).tobytes()
    data = zlib.compress(raw)
    tags = [(256, 3, side), (257, 3, side), (258, 3, bits), (259, 3, 8), (317, 3, 1), (322, 3, side), (323, 3, side),
            (324, 4, 200), (325, 4, len(data))]
    head = b'II*\x00' + struct.pack('<I', 8) + struct.pack('<H', len(tags))
    head += b''.join(struct.pack('<HHII', t, k, 1, v) for t, k, v in tags) + struct.pack('<I', 0)
    return head.ljust(200, b'\x00') + data


@pytest.mark.parametrize('bits', [8, 15, 16])
def test_pictures_of_both_archives_are_read(monkeypatch, bits):
    values = np.random.default_rng(1).integers(0, 1 << min(bits, 15), size=(32, 32)).astype(np.uint16)
    file = _tiff(values, bits)
    monkeypatch.setattr(sentinel, 'get_range', lambda url, a, n: file[a:a + n])
    monkeypatch.setattr(sentinel, 'get_ranges', lambda url, parts, workers=4: [file[a:a + n] for a, n in parts])
    picture = sentinel.Picture('https://example.org/%d.tif' % bits)
    assert (picture.read(0, 32, 0, 32) == values).all()
    part = picture.read(-4, 10, 20, 40)
    assert (part[4:, :12] == values[:10, 20:]).all() and not part[:4].any() and not part[:, 12:].any()


def test_the_building_map_is_found_without_its_catalogue(monkeypatch):
    """The catalogue is down: the newest release is read from the list of the store, and its copy for display is used."""
    def none(url, body=None):
        raise net.SourceUnavailable('no answer')
    listing = '<Prefix>tiles/2026-11-18.0/</Prefix><Prefix>tiles/2026-12-16.0/</Prefix>'
    monkeypatch.setattr(overture, 'get_json', none)
    monkeypatch.setattr(overture, 'get_text', lambda url: listing)
    release, urls = overture.latest_release()
    assert release == '2026-12-16.0' and urls[-1] == overture.STORE + 'tiles/2026-12-16.0/buildings.pmtiles'

    def archive(url):
        if url != urls[-1]:
            raise net.SourceUnavailable('no answer')
        return 'opened'
    monkeypatch.setattr(overture, 'PMTiles', archive)
    monkeypatch.setattr(overture, '_from_tiles', lambda release, archive, boxes, progress: (release, archive, len(boxes)))
    assert overture.fetch((0, 0, 1, 1)) == ('2026-12-16.0', 'opened', 1)


@pytest.mark.parametrize('error', [net.SourceUnavailable('gone'), KeyError('geometry'), ValueError('new form')])
def test_files_in_a_new_form_do_not_stop_the_tool(monkeypatch, error):
    def files(release, boxes, progress):
        raise error
    monkeypatch.setattr(overture, 'latest_release', lambda: ('r', ['one']))
    monkeypatch.setattr(overture, '_from_files', files)
    monkeypatch.setattr(overture, 'PMTiles', lambda url: url)
    monkeypatch.setattr(overture, '_from_tiles', lambda release, archive, boxes, progress: archive)
    assert overture.fetch((0, 0, 1, 1)) == 'one'
    monkeypatch.setattr(overture, 'PMTiles', lambda url: files(0, 0, 0))
    if isinstance(error, net.SourceUnavailable):
        with pytest.raises(net.SourceUnavailable):
            overture.fetch((0, 0, 1, 1))


@pytest.mark.skipif(not parquet._Zstd().lib, reason='needs the ZSTD library of ArcGIS Pro')
@pytest.mark.parametrize('name', ['buildings_one', 'buildings_two'])
def test_the_building_files_are_read(monkeypatch, name):
    """Two tiny files in the form of the real ones: pages of the first and of the second kind."""
    with open(os.path.join(os.path.dirname(__file__), 'data', name + '.parquet'), 'rb') as f:
        raw = f.read()
    monkeypatch.setattr(parquet, 'get_range', lambda url, start, length: raw[start:start + length])
    monkeypatch.setattr(parquet, 'get_ranges', lambda url, ranges, **more: [raw[a:a + n] for a, n in ranges])
    f = parquet.ParquetFile('', len(raw))
    assert [rows for rows, _ in f.parts] == [300, 300, 100] and f.span(1, 'bbox.xmin') == pytest.approx((39.03, 39.0599), abs=1e-5)
    second, last = f.read([1, 2], overture.COLUMNS)
    assert second['id'].values[0] == b'b00300' and last['id'].rows == 100 and 'subtype' not in second
    height = second['height'].full(np.nan)
    assert height[:4].tolist()[::3] == pytest.approx([30, 30.3]) and np.isnan(height[1:3]).all()
    assert second['num_floors'].full(-1)[:6].tolist() == [300 % 7, -1, -1, -1, -1, 305 % 7]
    assert np.flatnonzero(second['has_parts'].full(False))[0] == 8                          # 308 = 28 x 11

    whole = (39.03, 21, 39.03452, 22)                                                   # buildings 300 to 345
    shapes, ids, tall, floors, kind, source, day, parted = overture._rows(second, whole)
    assert ids[0] == 'b00300' and len(ids) == 46 and overture.Polygons.from_wkb(shapes).n == 46
    assert kind[:5].tolist() == ['house', '', '', '', 'retail'] and source[:2].tolist() == ['Microsoft ML Buildings', 'OpenStreetMap']
    assert day[:2].tolist() == ['2026-04-01', '2026-05-01'] and parted[8]
    out = overture._rows(second, (39.03487, 21, 39.035, 22))
    assert dict(zip(out[1].tolist(), out[5].tolist()))['b00349'] == ''                  # it names no source


def test_open_connections_are_used_again(monkeypatch):
    """Ten times eight pieces need no more than four connections. A broken line and a pause only cost a new one."""
    lines, broken = set(), []

    class Answer(http.server.BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def do_GET(self):
            lines.add(self.client_address)
            if broken:
                broken.pop()
                self.close_connection = True
                return
            a, b = map(int, self.headers['Range'][6:].split('-'))
            self.send_response(206)
            self.send_header('Content-Length', str(b - a + 1))
            self.end_headers()
            self.wfile.write(bytes(b - a + 1))

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Answer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = 'http://127.0.0.1:%d/file' % server.server_port
        for _ in range(10):
            assert net.get_ranges(url, [(k * 1000, 10) for k in range(8)], gap=0, workers=4) == [bytes(10)] * 8
        assert len(lines) <= 4
        broken.append(True)
        assert net.get_range(url, 0, 10) == bytes(10)
        assert len(lines) <= 5
        monkeypatch.setattr(net, 'FRESH', 0)
        before = len(lines)
        assert net.get_range(url, 0, 10) == bytes(10)
        assert len(lines) == before + 1
        net.close()
        assert not net._idle and net.get_range(url, 0, 10) == bytes(10)
    finally:
        server.shutdown()
        server.server_close()
