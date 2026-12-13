"""Check the offline model in Chromium with no HTTP access and compare exported commands with Python."""
import argparse
import json
from pathlib import Path

from internnav.model.utils.selective_outline import RobustOutline
from internnav.model.utils.tagged_outline import ContextOutline
from scripts.eval.predict_start_outlines import digest
from scripts.eval.run_interactive import write_record


def no_overflow(page):
    width, scroll = page.evaluate('() => [innerWidth, document.documentElement.scrollWidth]')
    if scroll > width+1:
        raise ValueError(f'Page width {scroll} exceeds viewport {width}')


def same_output(page, planner, *, force=None):
    instruction = page.locator('#source').input_value()
    page.wait_for_function("() => document.querySelector('#preview').textContent === document.querySelector('#source').value")
    with page.expect_download() as capture:
        page.locator('#save').click()
    download = capture.value
    payload = json.loads(download.path().read_bytes())
    method = force or 'augment'
    model, sha = planner[method]
    result = model.partition(instruction)
    if payload['method'] != method:
        raise ValueError('Incorrect model selected')
    if method == 'augment':
        target = model.predict(instruction)['text_confidence']
        if abs(payload['text_confidence']-target) > 1.e-5:
            raise ValueError('Calibration differs')
    elif payload['text_confidence'] is not None:
        raise ValueError('Should hide confidence outside calibrated settings')
    spans = [s['text'] for s in result['spans']]
    if (download.suggested_filename != 'route-steps.json' or payload['model'] != sha
            or payload['instruction'] != instruction or abs(payload['threshold']-model.segmenter.threshold) > 1.e-6
            or payload['spans'] != spans or payload['cuts'] != result['cuts']
            or payload['commands'] != model.commands(result) or payload['rejection'] is not None
            or payload['commands'] != page.locator('#steps li').all_text_contents()):
        raise ValueError('Downloaded JSON and Python result differ')
    err = max((abs(x-y) for x, y in zip(payload['probabilities'], result['probabilities'], strict=True)), default=0.)
    if err > 1.e-5:
        raise ValueError('Probabilities differ')
    return dict(steps=len(spans), method=method, max_error=err, gaps=len(result['probabilities']))


def check(browser, root, size, tag):
    ctx = browser.new_context(viewport=size, offline=True, locale='zh-CN', accept_downloads=True)
    page = ctx.new_page()
    page.set_default_timeout(7000)
    errors, remote = [], []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.on('request', lambda req: remote.append(req.url) if req.url.startswith(('http:', 'https:')) else None)
    page.goto((root/'exhibits/segmenter.html').resolve().as_uri())
    page.wait_for_selector('#steps li')
    folder = root/'ui_checks'
    folder.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(folder/('segmenter_'+tag+'.png')), full_page=True)
    no_overflow(page)
    if page.locator('#banner').is_visible() or page.locator('#match').inner_text() != '80.71%':
        raise ValueError('Unexpected benchmark or model failed to load')
    weights = root/'format/augment.pt'
    context = root/'context/context.pt'
    planner = dict(augment=(RobustOutline(weights, root/'robust/calibration.json'), digest(weights)),
                   context=(ContextOutline(context), digest(context)))
    examples = page.locator('#pick button')
    if examples.count() != 5:
        raise ValueError('Could not find all examples')
    exports = []
    for i in range(examples.count()):
        examples.nth(i).click()
        no_overflow(page)
        exports.append(same_output(page, planner))
    if exports[-1]['steps'] != 6:
        raise ValueError('Six-step limit example changed')
    page.locator('#copy').click()
    page.wait_for_function("() => document.querySelector('#copied').textContent.length > 0")
    clipboard = page.locator('#copied').inner_text()
    before = page.locator('#scores > *').count()
    page.locator('#expand').click()
    if page.locator('#scores > *').count() <= before:
        raise ValueError('Failed to reveal all scores')
    page.locator('#threshold').focus()
    page.keyboard.press('End')
    if page.locator('#thresh').inner_text() != '0.95':
        raise ValueError('Editing threshold failed')
    if '仅格式增强' not in page.locator('#confidence').inner_text():
        raise ValueError('Uncalibrated threshold needs a warning')
    page.locator('#reset').click()
    examples.nth(1).click()
    page.locator('#mode').select_option('context')
    exports.append(same_output(page, planner, force='context'))
    if page.locator('#match').inner_text() != '81.76%':
        raise ValueError('Benchmark did not update for context weights')
    if page.locator('#mode option[value=action]').count():
        active = root/'action_lora/action.pt'
        planner['action'] = (ContextOutline(active), digest(active))
        page.locator('#mode').select_option('action')
        exports.append(same_output(page, planner, force='action'))
        if page.locator('#match').inner_text() != '43.71%' or '行动' not in page.locator('#metric').inner_text():
            raise ValueError('Wrong action benchmark')
        no_overflow(page)
        page.screenshot(path=folder/f'segmenter_{tag}_action.png')
        page.locator('#mode').select_option('context')
        exports.append(same_output(page, planner, force='context'))
        if page.locator('#match').inner_text() != '81.76%':
            raise ValueError('Original mode changed after applying the adapter')
    page.locator('#mode').select_option('augment')
    source = page.locator('#source')
    source.fill('Walk through the dark arch. Turn right and stop near the sink.')
    exports.append(same_output(page, planner))
    source.fill('go to the desk turn left walk out the door')
    page.wait_for_function("() => document.querySelector('#preview').textContent === document.querySelector('#source').value")
    before_period = page.locator('#confidence').inner_text()
    source.fill(source.input_value()+'.')
    exports.append(same_output(page, planner))
    if page.locator('#confidence').inner_text() != before_period:
        raise ValueError('Final period changed confidence')
    source.fill('NEXT walk.')
    page.wait_for_function("() => document.querySelector('#status').classList.contains('warn')")
    if page.locator('#copy').is_enabled():
        raise ValueError('Rejected command could be copied')
    source.fill('')
    page.wait_for_function("() => document.querySelector('#save').disabled && !document.querySelector('#steps').children.length")
    if errors or remote:
        raise ValueError(f'Page errors {errors}, remote requests {remote}')
    ctx.close()
    return dict(size=size, exports=exports, copy=clipboard, offline=True, errors=errors)


if __name__ == '__main__':
    import torch
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'chrome'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with sync_playwright() as driver:
        browser = driver.chromium.launch(headless=True, executable_path=str(args.chrome),
                                         args=['--disable-gpu', '--disable-dev-shm-usage'])
        results = dict(browser=browser.version, page=digest(args.root/'exhibits/segmenter.html'))
        for tag, size in [('desktop', dict(width=1366, height=880)), ('mobile', dict(width=390, height=844))]:
            results[tag] = check(browser, args.root, size, tag)
            print(tag, results[tag], flush=True)
        write_record(args.root/'ui_checks/segmenter.json', results)
        browser.close()
