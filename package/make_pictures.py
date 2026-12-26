"""Takes the picture of the front page from a real report of the tool.

    python make_pictures.py <results folder> <out.png>

Needs Python 3 with playwright and Google Chrome.
"""
import os
import sys

from playwright.sync_api import sync_playwright


def main(folder, target):
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='chrome')
        page = browser.new_page(viewport={'width': 1080, 'height': 1400}, device_scale_factor=1.5)
        page.goto('file:///' + os.path.abspath(os.path.join(folder, 'Report.html')).replace(os.sep, '/'))
        page.wait_for_timeout(500)
        head = page.locator('h2', has_text='Job heat map and pressure zones').first
        box = head.evaluate('''h => { h.nextElementSibling.style.display = 'none';   // the text speaks of the table below it
            let last = h, e = h.nextElementSibling;
            while (e && e.tagName !== 'H2') { last = e; e = e.nextElementSibling; }
            const a = h.getBoundingClientRect(), b = last.getBoundingClientRect(), y = window.scrollY;
            return {x: Math.min(a.left, b.left) - 24, y: a.top + y - 20, width: Math.max(a.width, b.width) + 48, height: b.bottom - a.top + 40}; }''')
        page.screenshot(path=target, clip=box, full_page=True)
        browser.close()


if __name__ == '__main__':
    main(*sys.argv[1:3])
