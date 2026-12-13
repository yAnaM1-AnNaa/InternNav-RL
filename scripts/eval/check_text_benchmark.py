"""Offline browser test with authoritative denominators and interaction checks."""
import argparse
import json
from pathlib import Path

from scripts.eval.predict_start_outlines import digest
from scripts.eval.run_interactive import write_record


def check_page(browser, source, tag, size, meta, out):
    context = browser.new_context(offline=True, viewport=size, accept_downloads=True, locale='zh-CN')
    errors, requests = [], []
    page = context.new_page()
    page.set_default_timeout(8000)
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.on('request', lambda req: requests.append(req.url) if req.url.startswith(('http:', 'https:')) else None)
    head = source.stem+'_'+tag
    page.goto(source.as_uri())

    def require(test, what):
        if not test:
            page.screenshot(path=str(out/(head+'_fail.png')))
            raise ValueError(f'{what} {errors} {requests}')

    def snapshot(key):
        page.evaluate('document.fonts.ready')
        require(page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1'), 'Document overflow')
        page.screenshot(path=str(out/(head+'_'+key+'.png')))

    def count():
        return int(page.inner_text('#count').split('/')[-1].strip().replace(',', ''))

    def total(k):
        return int(page.locator(f'#leader tr[data-method="{k}"] td:nth-child(3)').inner_text().replace(',', ''))

    def choose(k, v):
        page.locator('#'+k).select_option(v)

    def click(k):
        page.locator('#'+k).click()

    require(count() == 4173 and total('frozen') == 2916 and total('lora') == 3284, 'Test controls')
    require(page.inner_text('#diff') == '+8.82' and page.inner_text('#loss') == '-0.02026', 'Differences')
    snapshot('summary')
    for case, n in [('gained', 480), ('lost', 112), ('discordant', 11)]:
        page.locator(f'#quick button[data-which="{case}"]').click()
        require(count() == n, case)
    uid = page.inner_text('#uid').split()[0]
    click('next')
    require(uid != page.inner_text('#uid').split()[0], 'Next')
    click('prev')
    require(uid == page.inner_text('#uid').split()[0], 'Previous')
    page.locator('#details').evaluate('node=>node.scrollIntoView()')
    snapshot('detail')
    click('every')
    with page.expect_download() as export:
        click('save')
    row = json.loads(export.value.path().read_bytes())
    require(row['uid'] == uid and row['text'] == ''.join(row['units']), 'Export')
    require(len(row['models']) == len(meta['methods']) and page.locator('#gaps tr').count() == len(row['units'])-1,
            'Gap display')
    click('route')
    require(count() == 3 and uid == page.inner_text('#uid').split()[0], 'Paraphrases')
    click('route')
    click('swap')
    require(page.inner_text('#diff') == '-8.82', 'Swap')
    click('distinct')
    require(count() == 4160, 'Distinct')
    click('distinct')
    choose('filter', 'cap')
    require(count() == 163, 'Long instructions')
    click('clear')
    choose('left', 'context')
    choose('right', 'stack')
    require(total('stack') == 3329 and page.inner_text('#diff') == '-0.22', 'Stack')
    choose('scene', uid.split('/')[0])
    page.fill('#find', uid)
    require(count() == 1, 'Search by ID')
    page.fill('#find', 'no_matching_case_123')
    require(count() == 0 and page.is_visible('#empty') and page.is_disabled('#save'), 'Empty search')
    click('clear')
    for panel in ('held', 'val_seen', 'test'):
        choose('panel', panel)
        require(count() == meta['n'][panel], 'Panel size')
        if panel == 'held':
            require(page.is_visible('#nav') != meta['standalone'] and total('context') == 1089, 'Navigation link')
            page.fill('#find', 'tbhjrupsajp/93')
            require(count() == 1 and page.locator('#uid').inner_text().startswith('TbHJrupSAjP/93 '),
                    'A complete episode ID must win over longer numeric prefixes')
            page.fill('#find', '')
            click('free')
            require(total('context') == 1117, 'Expanded')
            click('free')
        for key in meta['methods']:
            choose('right', key)
            require(page.input_value('#left') != key and page.locator('#clauses .parts').count() == 3, 'Pair')
    page.goto(source.as_uri()+f'#a=frozen&b=lora&uid={uid}')
    page.reload()
    require(page.inner_text('#uid').split()[0] == uid, 'Deep link')
    require(not errors and not requests and not page.is_visible('#scriptError'), 'Runtime errors')
    context.close()
    return dict(size=size, remote=requests, errors=errors, preview=uid, corrected=480, broken=112,
                improved_loss_but_lost=11, methods=len(meta['methods']))


def run(root, chrome, name):
    from playwright.sync_api import sync_playwright

    page = root/'exhibits'/(name+'.html')
    meta = json.loads(page.with_suffix('.json').read_bytes())
    if meta['sha256'] != digest(page):
        raise ValueError('Page digest changed')
    out = root/'ui_checks'
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as driver:
        browser = driver.chromium.launch(headless=True, executable_path=str(chrome),
                                         args=['--disable-gpu', '--disable-dev-shm-usage'])
        result = dict(browser=browser.version, sha256=meta['sha256'])
        for tag, size in [('desktop', dict(width=1440, height=936)), ('mobile', dict(width=390, height=844))]:
            result[tag] = check_page(browser, page, tag, size, meta, out)
            print(tag, result[tag], flush=True)
        browser.close()
    write_record(out/(name+'.json'), result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--chrome', type=Path, required=True)
    parser.add_argument('--name', required=True)
    run(**vars(parser.parse_args()))
