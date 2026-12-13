"""Offline Chromium check on narrow and wide screens for the navigation review page."""
import argparse
import json
from pathlib import Path

from scripts.eval.predict_start_outlines import digest
from scripts.eval.run_interactive import write_record


def check_page(browser, source, tag, size, meta, folder):
    context = browser.new_context(offline=True, viewport=size, accept_downloads=True, locale='zh-CN')
    errors, requests = [], []
    page = context.new_page()
    page.on('pageerror', lambda err: errors.append(str(err)))
    page.on('request', lambda req: requests.append(req.url) if req.url.startswith(('http:', 'https:')) else None)
    page.set_default_timeout(6500)

    def no_overflow():
        diff = page.evaluate('() => document.documentElement.scrollWidth-innerWidth')
        if diff > 1 or page.locator('#scriptError').is_visible():
            raise ValueError(f'Overflow {diff} or JS error {errors}')

    def snapshot(name):
        no_overflow()
        page.screenshot(path=str(folder/f'{source.stem}_{tag}_{name}.png'), full_page=True)

    def visible_count():
        return int(page.locator('#matches').inner_text().split(' /')[0].replace(',', ''))

    page.goto(source.resolve().as_uri())
    if errors:
        raise ValueError(f'Page load failed {errors}')
    page.wait_for_selector('#track path')
    page.wait_for_function("() => [...document.querySelectorAll('img')].every(i => i.complete && i.naturalWidth===288)")
    if visible_count() != 8 or page.locator('#signals img').count() != 2:
        raise ValueError('Missing audit samples')
    snapshot('motion')
    item = page.locator('#uid').inner_text().split()[0]
    page.locator('#diff').click()
    step = int(page.locator('#time').input_value())
    page.locator('#back').click()
    if int(page.locator('#time').input_value()) != step-1:
        raise ValueError('Time slider is out of sync')
    page.locator('#gate').check()
    if page.locator('#recovery').is_hidden():
        raise ValueError('Hidden stop treatment')
    page.locator('#finish').click()
    page.locator('#play').click()
    page.wait_for_function("() => Number(document.getElementById('time').value)>=2")
    page.locator('#play').click()
    if page.locator('#play').inner_text() != '播放':
        raise ValueError('Playback did not pause')
    page.locator('#next').click()
    if item in page.locator('#uid').inner_text():
        raise ValueError('Failed to select next row')
    page.locator('#prev').click()
    with page.expect_download() as captured:
        page.locator('#download').click()
    record = json.loads(captured.value.path().read_bytes())
    if (record['uid'] != item or record['models'] != meta['tags'] or record['first']['action'] != step
            or record['category'] != '01' or record['text'] != page.locator('#instruction').inner_text()):
        raise ValueError('Downloaded row and selected example differ')
    page.locator('#reset').click()
    if visible_count() != meta['n']:
        raise ValueError('Incomplete unfiltered cohort')
    if meta['through'] > 1:
        page.locator('#related').click()
        if visible_count() != meta['through']:
            raise ValueError('Missing other phrasings')
        page.locator('#related').click()
        page.locator('#phrasing').select_option(str(meta['through']))
        if visible_count() != 444:
            raise ValueError('Unexpected stratum size')
        page.locator('#reset').click()
    page.locator('#nextPage').click()
    if not page.locator('#page').inner_text().startswith('33'):
        raise ValueError('Pagination failed')
    page.locator('#find').fill('zzzzzz_no_match')
    if not page.locator('#empty').is_visible() or page.locator('#download').is_enabled():
        raise ValueError('Incorrect empty state')
    if meta['through'] == 3:
        page.locator('#find').fill('TbHJrupSAjP/93')
        if visible_count() != 1 or page.locator('#uid').inner_text().split()[0] != 'TbHJrupSAjP/93':
            raise ValueError('A complete episode ID must win over longer numeric prefixes')
    page.locator('#find').fill(item)
    if visible_count() != 1:
        raise ValueError('Could not find exact episode')
    page.locator('#find').fill('')
    page.locator('#filter').select_option('diverge')
    flips = visible_count()
    if flips < 1 or not page.locator('#text').is_visible():
        raise ValueError('Missed cases in the CE regression filter')
    page.locator('#sort').select_option('loss')
    snapshot('loss')
    tabs = page.locator('#sourceTabs button')
    if tabs.count() != len(meta['tags']):
        raise ValueError('Missing outline methods')
    for i in range(tabs.count()):
        tabs.nth(i).click()
        if page.locator('#blocks section').count() != 2:
            raise ValueError('Missing split reference')
        no_overflow()
    page.locator('#tabMotion').click()
    for key in ('won', 'lost', 'excluded', 'active', 'missed', '11', '01', '10', '00'):
        page.locator('#filter').select_option(key)
        no_overflow()
    if meta['through'] == 3:
        page.locator('#reset').click()
        page.locator('#filter').select_option('rescued')
        n = visible_count()
        page.locator('#stopPolicy').select_option('joint')
        if not n or visible_count() == n or '组合规则' not in page.locator('#recovery').inner_text():
            raise ValueError('Stop rule switch must change both cases and explanation')
        page.locator('#phrasing').select_option('3')
        page.locator('#trigger').click()
        with page.expect_download() as sample:
            page.locator('#download').click()
        saved = json.loads(sample.value.path().read_bytes())
        cut = min(m['joint']['cut'] for m in saved['pair'] if m['joint']['cut'] is not None)
        if (int(page.locator('#time').input_value()) != cut or saved['part'] != 3 or
                not any(not m['ok'] and m['joint']['gated'] for m in saved['pair'])):
            raise ValueError('Selected joint stop not reproduced')
        no_overflow()
        snapshot('joint')
        for f in ('harmed', 'extraFalse'):
            page.locator('#filter').select_option(f)
            if not visible_count():
                raise ValueError('Missing tradeoff')
            no_overflow()
    page.goto(source.resolve().as_uri()+'#view=loss&uid='+item)
    page.reload()
    page.wait_for_selector('#table td')
    if item != page.locator('#uid').inner_text().split()[0]:
        raise ValueError('Deep link mismatch')
    if errors or requests:
        raise ValueError(f'JS errors {errors}, HTTP requests {requests}')
    context.close()
    return dict(size=size, case=item, action_change=step, primary_loss_regressions=flips,
                errors=errors, remote=requests, methods=len(meta['tags']))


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
