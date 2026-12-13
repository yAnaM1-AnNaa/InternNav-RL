"""Bundle two immutable taggers with one calibration map and test the JS implementation."""

import argparse
import json
from pathlib import Path

import torch

from internnav.model.utils.context_boundaries import decode
from internnav.model.utils.instruction_spans import partition
from internnav.model.utils.route_outline import InvalidOutline
from internnav.model.utils.selective_outline import SelectiveOutline, adjusted, joint, select_model
from internnav.model.utils.tagged_outline import ContextOutline
from scripts.eval.export_context_lab import ENGINE, javascript, render, serialize, with_benchmark
from scripts.eval.predict_start_outlines import digest
from scripts.eval.run_interactive import write_record
from scripts.eval.score_outline_confidence import PANELS
from scripts.train.fit_text_formats import transform


def bundle_pair(root):
    context = root/'context/context.pt'
    augment = root/'format/augment.pt'
    calibration = root/'selective/calibration.json'
    planner = SelectiveOutline(context, augment, calibration)
    test = json.loads((root/'selective/test/clean/summary.json').read_bytes())
    if (test['calibration'] != digest(calibration) or tuple(test['sources']) != PANELS['test']
            or test['n'] != 4173):
        raise ValueError('Wrong calibration benchmark')
    points = test['confidence']['calibrated']['retained']['0.9']
    card = dict(params=planner.card['params'], sha256=digest(calibration), metrics=dict(total=test['n'], **points))
    data = with_benchmark(serialize(context), root/'context')
    return dict(data, robust=serialize(augment), calibration=card)


def verify(root, bundle, panel, style, method):
    path = root/'transfer/inputs'/(panel+'.json')
    folder = root/'selective'/panel/style
    other = root/'format'/panel/style
    weights = bundle if method == 'context' else bundle['robust']
    fmt = json.loads((other/'summary.json').read_bytes())
    saved = json.loads((folder/'summary.json').read_bytes())
    if (digest(path) != PANELS[panel][0] or fmt['inference_sha256'] != digest(other/'predictions.json')
            or saved['values'] != digest(folder/'values.json')
            or saved['calibration'] != bundle['calibration']['sha256']):
        raise ValueError('Mismatched predictions')
    inputs = json.loads(path.read_bytes())['rows']
    texts = [transform(r['instruction'], style) for r in inputs]
    if not all(t.isascii() and select_model(t) == method for t in texts):
        raise ValueError('Not a uniform ASCII text condition')
    predictions = json.loads((other/'predictions.json').read_bytes())['scores'][method]['probabilities']
    recorded = json.loads((folder/'values.json').read_bytes())
    results = javascript(dict(weights, calibration=bundle['calibration']), texts)
    stats = dict(n=len(texts), gaps=0, rejected=0, probability_error=0., confidence_error=0.,
                 model=weights['sha256'], input_sha256=digest(path))
    for t, r, p, row, out in zip(texts, inputs, predictions, recorded, results, strict=True):
        if 'error' in out:
            raise ValueError((r['uid'], out['error']))
        cuts = decode(p, .4)
        spans = partition(t, cuts)
        try:
            commands = ContextOutline.commands(dict(spans=spans))
        except InvalidOutline:
            commands = None
        value = adjusted(joint(p), **bundle['calibration']['params']) if commands else 0.
        if (r['uid'] != row['uid'] or method != row['model'] or cuts != out['cuts']
                or [s['text'] for s in spans] != out['spans'] or commands != out['commands']
                or abs(value-row['calibrated']) > 1.e-5 or bool(commands) != bool(row['valid'])):
            raise ValueError(f"Invalid browser output for {panel}, {style}, {r['uid']}")
        for x, y in zip(p, out['probs'], strict=True):
            stats['probability_error'] = max(stats['probability_error'], abs(x-y))
        stats['confidence_error'] = max(stats['confidence_error'], abs(out['confidence']-value))
        stats['gaps'] += len(p)
        stats['rejected'] += int(not commands)
    if max(stats['probability_error'], stats['confidence_error']) > 2.e-5:
        raise ValueError('Exceeded numerical error limit')
    return stats


def export(root, destination):
    torch.set_num_threads(1)
    bundle = bundle_pair(root)
    results = dict(engine=digest(ENGINE), card=bundle['calibration']['sha256'], panels={})
    for panel in ('held', 'test'):
        for style, method in [('clean', 'context'), ('plain', 'augment')]:
            key = panel+'_'+style
            results['panels'][key] = verify(root, bundle, panel, style, method)
            print('PARITY', key, results['panels'][key], flush=True)
    render(bundle, destination)
    results.update(html_sha256=digest(destination), bytes=destination.stat().st_size)
    write_record(destination.with_suffix('.parity.json'), results)
    print('HTML', destination.name, results['bytes'], results['html_sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export(args.root, args.output)
