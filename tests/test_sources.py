"""What the tool does when an online source fails or changes. Nothing here needs the internet."""
import datetime
import struct
import zlib

import numpy as np
import pytest

from fpa import net, overture, sentinel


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
    assert overture.open_archive() == ('2026-12-16.0', 'opened')
