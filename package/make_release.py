"""Builds the two ZIP files in release/: the package for users and the source code.

    python make_release.py

Needs Python 3 with the `markdown` library, git, and the sample made by make_sample.py. The guides are written once, in
Markdown, and become web pages here so that they open with a double click.
"""
import base64
import hashlib
import mimetypes
import os
import re
import subprocess
import zipfile

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = 'Functional Pressure Analyzer'
VERSION = re.search(r"__version__ = '(.+?)'", open(os.path.join(ROOT, 'tool', 'fpa', '__init__.py')).read()).group(1)
OUT = os.path.join(ROOT, 'release')

# Page in the package: Markdown source. Links between the sources are turned into links between the pages.
PAGES = {
    'Start here.html': 'README.md', 'Documents/Guide.html': 'docs/GUIDE.md', 'Documents/Method.html': 'docs/METHOD.md',
    'Documents/Validation.html': 'docs/VALIDATION.md', 'Documents/Notice.html': 'NOTICE.md', 'Licence.html': 'LICENSE.md',
    'Documents/Changes.html': 'CHANGELOG.md', 'Documents/Contributors.html': 'CONTRIBUTORS.md',
}
STYLE = '''
:root{--navy:#0B1F3A;--gold:#B4862B;--line:#DCE1E8;--soft:#F5F7FA}
body{margin:0;background:#fff;color:#1C2733;font:16px/1.75 "Segoe UI",Tahoma,Arial,sans-serif}
main{max-width:860px;margin:0 auto;padding:40px 28px 72px}
h1{color:var(--navy);font-size:32px;line-height:1.3;margin:0 0 16px;padding-bottom:14px;border-bottom:3px solid var(--gold)}
h2{color:var(--navy);font-size:23px;margin:44px 0 10px}h3{color:var(--navy);font-size:18px;margin:28px 0 6px}
a{color:#14508C}img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:6px}
code{background:var(--soft);border:1px solid var(--line);border-radius:4px;padding:1px 5px;font:14px Consolas,monospace;
direction:ltr;unicode-bidi:isolate}
pre{background:var(--soft);border:1px solid var(--line);border-radius:6px;padding:14px 16px;overflow:auto;direction:ltr;text-align:left}
pre code{background:none;border:0;padding:0}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:15px}
th,td{border-bottom:1px solid var(--line);padding:8px 10px;text-align:start;vertical-align:top}
th{background:var(--soft);color:var(--navy)}[style*="text-align: right"]{text-align:end!important}
blockquote{margin:14px 0;padding:10px 18px;border-inline-start:4px solid var(--gold);background:var(--soft)}
'''


def page(target, source):
    """One self-contained web page."""
    here = os.path.join(ROOT, source)
    text = open(here, encoding='utf-8').read()
    if '{{' in text:
        raise SystemExit('%s still has a figure to fill in' % source)
    body = markdown.markdown(text, extensions=['tables', 'fenced_code', 'sane_lists'])

    def link(m):
        address = m.group(1)
        if re.match(r'(https?:|#)', address):
            return m.group(0)
        file = os.path.relpath(os.path.join(os.path.dirname(here), address), ROOT).replace(os.sep, '/')
        found = next((t for t, s in PAGES.items() if s == file), None)
        if found is None:
            raise SystemExit('%s links to %s, which is not in the package' % (source, address))
        return 'href="%s"' % (os.path.relpath(found, os.path.dirname(target) or '.').replace(os.sep, '/'))

    def picture(m):
        path = os.path.join(os.path.dirname(here), m.group(1))
        kind = mimetypes.guess_type(path)[0]
        return 'src="data:%s;base64,%s"' % (kind, base64.b64encode(open(path, 'rb').read()).decode())
    body = re.sub(r'href="([^"]+)"', link, body)
    body = re.sub(r'src="([^"]+)"', picture, body)
    title = re.search(r'^# (.+)$', text, re.M).group(1)
    return ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>%s</title>'
            '<meta name="viewport" content="width=device-width,initial-scale=1"><style>%s</style></head>'
            '<body><main>\n%s\n</main></body></html>\n' % (title, STYLE, body))


def files_under(folder):
    for base, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d != '__pycache__')
        for n in sorted(names):
            if not n.endswith(('.pyc', '.lock')):
                yield os.path.join(base, n)


def user_package():
    path = os.path.join(OUT, 'Functional_Pressure_Analyzer_%s.zip' % VERSION)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in files_under(os.path.join(ROOT, 'tool')):
            z.write(f, '%s/%s' % (NAME, os.path.relpath(f, os.path.join(ROOT, 'tool')).replace(os.sep, '/')))
        sample = os.path.join(ROOT, 'package', 'sample')
        for f in files_under(sample):
            z.write(f, 'Sample data/' + os.path.relpath(f, sample).replace(os.sep, '/'))
        for target, source in PAGES.items():
            z.writestr(target, page(target, source))
        z.write(os.path.join(ROOT, 'CITATION.cff'), 'Documents/CITATION.cff')
    return path


def source_package():
    """What is committed in git, nothing else."""
    if subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True).stdout.strip():
        print('Note: uncommitted changes are not in the source package.')
    path = os.path.join(OUT, 'Functional_Pressure_Analyzer_%s_source.zip' % VERSION)
    subprocess.run(['git', 'archive', '--format=zip', '--prefix=%s source/' % NAME, '-o', path, 'HEAD'], cwd=ROOT, check=True)
    return path


def check_private(path):
    """Stops when a file in the ZIP holds the home folder of this computer, for example in the log of a geodatabase."""
    home = re.escape(os.path.basename(os.path.expanduser('~')))
    words = re.compile((r'users[\\/]+%s\b' % home).encode(), re.I)
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if words.search(z.read(name).replace(b'\0', b'')):              # without zeros, wide text is found as well
                raise SystemExit('%s: %s holds a folder name of this computer' % (os.path.basename(path), name))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    lines = []
    for p in (user_package(), source_package()):
        check_private(p)
        digest = hashlib.sha256(open(p, 'rb').read()).hexdigest()
        lines.append('%s  %s' % (digest, os.path.basename(p)))
        print('%-52s %6.1f MB  %s' % (os.path.basename(p), os.path.getsize(p) / 1e6, digest))
    with open(os.path.join(OUT, 'SHA256.txt'), 'w', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
