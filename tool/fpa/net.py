"""Small HTTP layer: ranged reads with retries, connection reuse and merging of nearby ranges.

Uses only `requests`, which ships with ArcGIS Pro. The Windows certificate store is loaded as well as
certifi, so the tool also works behind office networks that inspect TLS traffic.
"""
import functools
import json
import re
import ssl
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import requests
from requests.adapters import HTTPAdapter

from . import __version__

USER_AGENT = 'FunctionalPressureAnalyzer/%s (ArcGIS Pro toolbox)' % __version__
TIMEOUT = (10, 60)
RETRY_STATUS = {429, 500, 502, 503, 504}


class SourceUnavailable(RuntimeError):
    """An online source could not be read. The message is written for the person running the tool."""


class TooLarge(RuntimeError):
    """The study area is too large for one run."""


@functools.lru_cache(1)
def _certificates():
    """The certificates of certifi as bytes, which are read much faster than its text file."""
    with open(requests.certs.where(), encoding='utf-8') as f:
        found = re.findall('-----BEGIN CERTIFICATE-----.+?-----END CERTIFICATE-----', f.read(), re.S)
    return b''.join(ssl.PEM_cert_to_DER_cert(c) for c in found)


def _trust():
    """The certificates that a server is checked against: those of Windows and those of certifi."""
    context = ssl.create_default_context()
    try:
        context.load_verify_locations(cadata=_certificates())
    except (ValueError, ssl.SSLError):
        context.load_verify_locations(requests.certs.where())
    return context


class _SystemTrustAdapter(HTTPAdapter):
    """Loads the certificates once. `requests` alone loads them for every connection, which takes ArcGIS Pro 3.0 a second."""

    def init_poolmanager(self, *args, **kwargs):
        kwargs['ssl_context'] = _trust()
        return super().init_poolmanager(*args, **kwargs)

    def proxy_manager_for(self, *args, **kwargs):
        kwargs['ssl_context'] = _trust()
        return super().proxy_manager_for(*args, **kwargs)

    def cert_verify(self, conn, url, verify, cert):
        super().cert_verify(conn, url, verify, cert)
        if verify is True:                      # not when an office names a file of its own
            conn.ca_certs = None


FRESH = 60                       # seconds after which nobody knows whether an unused connection still stands
_idle = {}                       # for every host the sessions that no thread uses now, and when they were used last


def _session(idle):
    """A session for one request. A new connection takes several trips to the server, so an open one is used again."""
    try:
        used, s = idle.pop()
        if time.time() - used < FRESH:
            return s
    except IndexError:
        pass
    s = requests.Session()
    s.headers['User-Agent'] = USER_AGENT
    s.mount('https://', _SystemTrustAdapter(pool_connections=4, pool_maxsize=4))
    return s


def _request(url, headers=None, attempts=4, body=None):
    host, error = _host(url), None
    idle = _idle.setdefault(host, [])
    for i in range(attempts):
        s = _session(idle)
        try:
            if body is None:
                r = s.get(url, headers=headers, timeout=TIMEOUT)
            else:
                r = s.post(url, json=body, timeout=TIMEOUT)
        except requests.RequestException as ex:
            error = type(ex).__name__
            s.close()
            idle.clear()                        # the line may be broken for all of them
        else:
            idle.append((time.time(), s))
            if r.status_code < 400:
                return r
            if r.status_code not in RETRY_STATUS:
                raise SourceUnavailable('%s refused the request (%s).' % (host, r.status_code))
            error = 'HTTP %d' % r.status_code
        if i < attempts - 1:
            time.sleep(0.6 * 2 ** i)
    raise SourceUnavailable('%s did not respond (%s).' % (host, error))


def close():
    """Close the connections that wait for another request."""
    while _idle:
        for _, s in _idle.popitem()[1]:
            s.close()


def _host(url):
    return url.split('/')[2] if '//' in url else url


def get_json(url, body=None):
    r = _request(url, body=body)
    try:
        return json.loads(r.content.decode('utf-8'))
    except ValueError:
        raise SourceUnavailable('%s returned something other than the expected catalogue.' % _host(url))


def get_text(url):
    return _request(url).content.decode('utf-8', 'replace')


def get_file(url):
    """A whole small file, or None when the source has no such file."""
    try:
        return _request(url).content
    except SourceUnavailable as ex:
        if '(404)' in str(ex) or '(403)' in str(ex):
            return None
        raise


def get_range(url, start, length):
    """Return exactly `length` bytes from `start`."""
    r = _request(url, {'Range': 'bytes=%d-%d' % (start, start + length - 1)})
    if r.status_code != 206:
        raise SourceUnavailable('%s does not support partial reads.' % _host(url))
    if len(r.content) != length:
        raise SourceUnavailable('%s returned an incomplete block.' % _host(url))
    return r.content


def merge_ranges(ranges, gap):
    """Merge (start, length) ranges that are at most `gap` bytes apart. Returns [(start, length, [index, ...])]."""
    order = sorted(range(len(ranges)), key=lambda i: ranges[i][0])
    out = []
    for i in order:
        a, n = ranges[i]
        if out and a <= out[-1][0] + out[-1][1] + gap:
            last = out[-1]
            last[1] = max(last[1], a + n - last[0])
            last[2].append(i)
        else:
            out.append([a, n, [i]])
    return [(a, n, idx) for a, n, idx in out]


def get_ranges(url, ranges, gap=65536, block=8 << 20, workers=8, progress=None):
    """Read many (start, length) ranges with few requests. Returns a list of bytes in the order given."""
    result = [b''] * len(ranges)
    jobs = []
    for _, _, idx in merge_ranges(ranges, gap):
        # Cut very long merged ranges so one slow transfer cannot stall the whole read.
        part = []
        for i in idx:
            s, m = ranges[i]
            if part and s + m - lo > block:
                jobs.append((lo, hi - lo, part))
                part = []
            if not part:
                lo, hi = s, s + m
            part.append(i)
            hi = max(hi, s + m)
        jobs.append((lo, hi - lo, part))

    def read(job):
        lo, n, idx = job
        data = get_range(url, lo, n)
        for i in idx:
            s, m = ranges[i]
            result[i] = data[s - lo:s - lo + m]
        return n

    done = 0
    pool = ThreadPoolExecutor(min(workers, max(1, len(jobs))))
    try:
        waiting = {pool.submit(read, job) for job in jobs}
        while waiting:
            # Reports at least twice a second, which is also when a click on Cancel is noticed.
            ready, waiting = wait(waiting, timeout=0.5, return_when=FIRST_COMPLETED)
            done += sum(f.result() for f in ready)
            if progress:
                progress(len(jobs) - len(waiting), len(jobs), done)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)      # a cancelled run does not wait for the other blocks
    return result
