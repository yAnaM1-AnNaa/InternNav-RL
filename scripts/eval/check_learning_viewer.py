"""Check every training run and both CSV exports offline in Chromium."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def download(page, selector):
    with page.expect_download() as pending:
        page.locator(selector).click()
    with pending.value.path().open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check(browser, source, folder, mobile, runs):
    name = 'mobile' if mobile else 'desktop'
    context = browser.new_context(offline=True, accept_downloads=True, locale='zh-CN',
                                  viewport=dict(width=375, height=865) if mobile else dict(width=1380, height=990))
    page = context.new_page()
    errors, web = [], []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.on('request', lambda r: web.append(r.url) if r.url.startswith(('https:', 'http:')) else None)
    page.set_default_timeout(5500)
    page.goto(source.as_uri())
    print('OPEN', name, errors, flush=True)
    page.wait_for_selector('#loss svg')
    page.screenshot(path=folder/f'learning_{name}.png')
    assert page.locator('#loss path').count() == 2
    page.locator('#online').check()
    assert page.locator('#loss path').count() == 3
    page.locator('#show0').check()
    page.locator('#logaxis').check()
    page.locator('#loss').focus()
    page.keyboard.press('ArrowLeft')
    assert int(page.locator('#epochRange').input_value()) == runs[0]['selected']-1
    page.locator('#epochs tr[data-epoch="0"] button').click()
    assert page.locator('#epochRange').input_value() == '0'
    page.locator('#window').select_option('1')
    for metric in ['norm', 'lr', 'loss']:
        page.locator('#trace').select_option(metric)
        assert page.locator('#traceGraph path').count()
    raw = download(page, '#downloadSteps')
    assert len(raw) == sum(map(len, runs[0]['steps']))
    assert sum(int(x['tokens']) for x in raw) == sum(x[0] for e in runs[0]['steps'] for x in e)
    table = download(page, '#download')
    assert len(table) == sum(len(r['rows']) for r in runs)
    assert sum(int(r['selected']) for r in table) == len(runs)
    assert sum(int(r['primary']) for r in table) == 1
    for r in runs:
        result = page.evaluate("""([task,model,seed])=>{
            changeTask(task,model,seed);
            const views = Array.from(document.querySelectorAll('#views button'),b=>b.dataset.code);
            const counts = views.map(k=>{
                document.querySelector('#views button[data-code="'+k+'"]').click();
                return document.querySelectorAll('#loss path').length;
            });
            return {counts, selected:document.querySelector('#epochs tr.selected')?.dataset.epoch,
                n:document.querySelectorAll('#epochs tbody tr').length,
                m:document.querySelectorAll('#test tbody tr').length,
                over:document.documentElement.scrollWidth-innerWidth,
                valid:[...document.querySelectorAll('svg path')].every(p=>!/(?:NaN|Infinity)/.test(p.getAttribute('d'))),
                invalid:/undefined|NaN|Infinity/.test(document.body.innerText)}
            }""", [r['task'], r['model'], r['seed']])
        if (result['over'] > 1 or result['invalid'] or not result['valid'] or not all(result['counts'])
                or result['n'] != len(r['rows']) or result['m'] != len(r['results'])
                or result['selected'] != str(r['selected'])):
            raise ValueError((r['task'], r['model'], r['seed'], result))
    page.locator('#task').select_option('text')
    page.locator('#models button[data-code="full"]').click()
    page.locator('#seed').select_option('314')
    page.locator('#views button[data-code="models"]').click()
    page.evaluate('window.scrollTo(0,0)')
    page.screenshot(path=folder/f'learning_{name}_compare.png')
    page.reload()
    page.wait_for_selector('#loss svg')
    assert page.locator('#seed').input_value() == '314'
    assert page.locator('#models button[aria-pressed="true"]').get_attribute('data-code') == 'full'
    if errors or web:
        raise ValueError((errors, web))
    context.close()
    return dict(runs=len(runs), exports=[len(raw), len(table)], network=web, errors=errors)


def run(root, chrome):
    from playwright.sync_api import sync_playwright

    source = root/'exhibits/learning.html'
    runs = json.loads(source.with_suffix('.json').read_bytes())['runs']
    folder = root/'ui_checks'
    folder.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path=str(chrome),
                                    args=['--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage'])
        results = {tag: check(browser, source, folder, tag == 'mobile', runs) for tag in ('desktop', 'mobile')}
        browser.close()
    results['sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    (folder/'learning.json').write_text(json.dumps(results, indent=2)+'\n')
    print('PASS', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--chrome', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.chrome)
