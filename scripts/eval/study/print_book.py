"""Check every offline page, then print a paginated local PDF with a navigable outline."""
import argparse
import json
from pathlib import Path
import re

import pymupdf
from playwright.sync_api import sync_playwright

from .book import digest

LAYOUT = """() => ({
    width:document.documentElement.scrollWidth, expected:window.innerWidth,
    broken:[...document.images].filter(x=>!x.complete||x.naturalWidth<1).map(x=>x.alt),
    anchors:[...document.links].map(x=>x.getAttribute('href')),
    missing:[...document.links].filter(a=>a.hash&&a.getAttribute('href').startsWith('#')
      &&!document.getElementById(a.hash.slice(1))).map(a=>a.hash),
    pages:[...document.querySelectorAll('article')].map(p=>{
      const bottom=p.querySelector('main').getBoundingClientRect().bottom;
      const footer=p.querySelector('footer').getBoundingClientRect();
      const b=p.getBoundingClientRect();
      return {key:p.id,height:Math.round(b.height),margin:Math.round(b.bottom-footer.bottom),
        blank:Math.round(footer.top-bottom),spill:Math.round(p.scrollWidth-p.clientWidth),
        tables:[...p.querySelectorAll('.wrap')].map(x=>x.scrollWidth-x.clientWidth),
        title:p.querySelector('h1,h2').textContent};
    })
})"""


def load(browser, source, w, h):
    context = browser.new_context(viewport=dict(width=w, height=h), locale='zh-CN',
                                  reduced_motion='reduce', offline=True)
    page = context.new_page()
    errors = []
    page.on('pageerror', lambda err: errors.append(str(err)))
    page.on('request', lambda req: errors.append(req.url) if req.url.startswith(('http:', 'https:')) else None)
    page.goto(source.as_uri(), wait_until='load')
    page.evaluate('() => document.fonts.ready')
    if errors:
        raise ValueError(errors)
    return context, page


def check_layout(page, info, *, printing=False):
    layout = page.evaluate(LAYOUT)
    records = layout['pages']
    if (layout['broken'] or layout['missing'] or layout['width'] > layout['expected']+1 or
            [p['key'] for p in records] != [p['key'] for p in info['pages']] or
            any(r['spill'] > 1 for r in records)):
        raise ValueError(layout)
    if printing:
        print('PRINT', ' '.join(f"{r['key']}({r['margin']},{r['blank']},{max(r['tables'] or [0])})"
                                for r in records))
        if any(p['margin'] < 30 or p['blank'] < -1 or max(p['tables'] or [0]) > 1 for p in records):
            raise ValueError('A table or page overflows in print')
    return layout


def normalize_pdf(raw, path, info, folder):
    doc = pymupdf.open(stream=raw, filetype='pdf')
    if len(doc) != len(info['pages']):
        raise ValueError(f'Expected {len(info["pages"])} pages, printed {len(doc)}')
    doc.set_toc([[1, p['title'], i+1] for i, p in enumerate(info['pages'])])
    doc.set_metadata(dict(title=info['title'], author='InternNav', subject='DualVLN',
                          creator='Chromium and PyMuPDF'))
    doc.save(str(path), garbage=4, deflate=True)
    doc.close()
    stats = []
    with pymupdf.open(path) as pdf:
        if len(pdf.get_toc()) != len(pdf):
            raise ValueError('Missing outline')
        for index, page in enumerate(pdf):
            meta = info['pages'][index]
            plain = re.sub(r'\s+', '', page.get_text())
            title = re.sub(r'\s+', '', meta['title'])
            if (abs(page.rect.width-595.28) > 2 or abs(page.rect.height-841.89) > 2 or
                    title not in plain or '\ufffd' in plain or f'{index+1:02d}/{len(pdf):02d}' not in plain):
                raise ValueError((index+1, title, plain[:95], plain[-65:]))
            if any('file' in a or a.get('uri', '').startswith('file:') for a in page.get_links()):
                raise ValueError('Private file reference in printed PDF')
            stats.append(dict(key=meta['key'], characters=len(plain), links=len(page.get_links())))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(1.15, 1.15), alpha=False)
            pix.save(str(folder/(path.stem+'_'+meta['key']+'.png')))
    return dict(sha256=digest(path.read_bytes()), bytes=path.stat().st_size, pages=stats)


def run(html, chrome, *, proof=False):
    html = html.resolve()
    info = json.loads(html.with_suffix('.json').read_bytes())
    result = dict(source=digest(html.read_bytes()))
    if result['source'] != info['sha256']:
        raise ValueError('HTML was edited after generation')
    folder = html.parent.parent/'ui_checks'
    folder.mkdir(exist_ok=True, parents=True)
    pdf = html.with_suffix('.pdf')
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=str(chrome), headless=True,
                                         args=['--disable-gpu', '--disable-dev-shm-usage'])
        try:
            for width, height, label in ((390, 844, 'mobile'), (1366, 900, 'desktop')):
                ctx, page = load(browser, html, width, height)
                result[label] = check_layout(page, info)
                page.screenshot(path=str(folder/(html.stem+'_'+label+'.png')))
                nav = page.locator('.contents a')
                if nav.count():
                    nav.last.click()
                    if not page.url.endswith('#'+info['pages'][-1]['key']):
                        raise ValueError('Broken contents link')
                    page.locator('article').last.locator('header a').click()
                    if not page.url.endswith('#overview'):
                        raise ValueError('Broken return link')
                ctx.close()
            if not proof:
                for a in set(result['desktop']['anchors']):
                    if a.startswith(('#', 'https://')):
                        continue
                    if not re.fullmatch(r'[a-z]+\.html', a.split('#')[0]) or not (html.parent/a.split('#')[0]).is_file():
                        raise ValueError(f'Unexpected or absent viewer: {a}')
            ctx, page = load(browser, html, 1366, 910)
            page.emulate_media(media='print')
            page.evaluate("() => document.querySelectorAll('[data-local]').forEach(a=>a.removeAttribute('href'))")
            result['print'] = check_layout(page, info, printing=True)
            raw = page.pdf(prefer_css_page_size=True, print_background=True, tagged=True)
            ctx.close()
        finally:
            browser.close()
    result['pdf'] = normalize_pdf(raw, pdf, info, folder)
    (folder/(html.stem+'.json')).write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print('VERIFIED', pdf.name, len(result['pdf']['pages']), result['pdf']['bytes'], result['pdf']['sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--html', type=Path, required=True)
    parser.add_argument('--chrome', type=Path, required=True)
    parser.add_argument('--proof', action='store_true', help='Permit a partial preview without all viewers')
    args = parser.parse_args()
    run(args.html, args.chrome, proof=args.proof)
