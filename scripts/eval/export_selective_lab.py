"""Bundle two immutable taggers with one calibration map and test the JS implementation."""

import argparse
import json
from pathlib import Path

import torch

from internnav.model.utils.context_boundaries import decode
from internnav.model.utils.instruction_spans import partition
from internnav.model.utils.route_outline import InvalidOutline
from internnav.model.utils.selective_outline import RobustOutline, adjusted, joint
from internnav.model.utils.tagged_outline import ContextOutline
from scripts.eval.export_context_lab import ENGINE, javascript, render, serialize, with_benchmark
from scripts.eval.predict_start_outlines import digest
from scripts.eval.run_interactive import write_record
from scripts.eval.score_outline_confidence import PANELS
from scripts.train.fit_text_formats import transform


def bundle_pair(root):
    context = root/'context/context.pt'
    augment = root/'format/augment.pt'
    calibration = root/'robust/calibration.json'
    planner = RobustOutline(augment, calibration)
    stats = {}
    for style in ('clean', 'plain'):
        test = json.loads((root/'robust/test'/style/'summary.json').read_bytes())
        if (test['calibration'] != digest(calibration) or test['n'] != 4173 or
                test['source'] != digest(root/'partial/test'/style/'summary.json')):
            raise ValueError('Wrong calibration benchmark')
        stats[style] = dict(total=test['n'], **test['confidence']['calibrated']['retained']['0.9'])
    card = dict(params=planner.card['params'], sha256=digest(calibration), metrics=stats)
    data = with_benchmark(serialize(context), root/'context')
    ref = json.loads((root/'partial/held/clean/summary.json').read_bytes())
    if ref['n'] != 1332 or ref['routes'] != 444:
        raise ValueError('Unexpected reference')
    enhanced = serialize(augment)
    enhanced.update(stats=dict(routes=ref['routes'], total=ref['n'], correct=ref['methods']['augment']['correct']))
    return dict(data, robust=enhanced, calibration=card)


def verify(root, bundle, panel, style, method):
    path = root/'transfer/inputs'/(panel+'.json')
    folder = root/'robust'/panel/style
    other = root/'partial'/panel/style
    weights = bundle if method == 'context' else bundle['robust']
    fmt = json.loads((other/'summary.json').read_bytes())
    saved = json.loads((folder/'summary.json').read_bytes())
    if (digest(path) != PANELS[panel][0] or fmt['predictions'] != digest(other/'predictions.json')
            or saved['values'] != digest(folder/'values.json')
            or saved['calibration'] != bundle['calibration']['sha256']):
        raise ValueError('Mismatched predictions')
    inputs = json.loads(path.read_bytes())['rows']
    texts = [transform(r['instruction'], style) for r in inputs]
    if not all(t.isascii() for t in texts):
        raise ValueError('Not a uniform ASCII text condition')
    predictions = json.loads((other/'predictions.json').read_bytes())['probabilities'][method]
    recorded = json.loads((folder/'values.json').read_bytes())
    decisions = json.loads((other/'values.json').read_bytes())
    if digest(other/'values.json') != fmt['values']:
        raise ValueError('Task decisions changed')
    results = javascript(dict(weights, calibration=bundle['calibration']), texts)
    stats = dict(n=len(texts), gaps=0, rejected=0, probability_error=0., confidence_error=0.,
                 model=weights['sha256'], input_sha256=digest(path))
    for i, (t, r, p, row, out) in enumerate(zip(texts, inputs, predictions, recorded, results, strict=True)):
        if 'error' in out:
            raise ValueError((r['uid'], out['error']))
        cuts = decode(p, .4)
        spans = partition(t, cuts)
        try:
            commands = ContextOutline.commands(dict(spans=spans))
        except InvalidOutline:
            commands = None
        value = adjusted(joint(p), **bundle['calibration']['params']) if commands else 0.
        if (r['uid'] != row['uid'] or cuts != decisions[i]['cuts'][method] or cuts != out['cuts']
                or [s['text'] for s in spans] != out['spans'] or commands != out['commands']
                or bool(commands) != bool(decisions[i]['scores'][method]['valid'])
                or (method == 'augment' and abs(value-row['calibrated']) > 1.e-5)):
            raise ValueError(f"Invalid browser output for {panel}, {style}, {r['uid']}")
        for x, y in zip(p, out['probs'], strict=True):
            stats['probability_error'] = max(stats['probability_error'], abs(x-y))
        if method == 'augment':
            stats['confidence_error'] = max(stats['confidence_error'], abs(out['confidence']-value))
        stats['gaps'] += len(p)
        stats['rejected'] += int(not commands)
    if max(stats['probability_error'], stats['confidence_error']) > 2.e-5:
        raise ValueError('Exceeded numerical error limit')
    return stats


def export(root, destination, action_data=None):
    torch.set_num_threads(1)
    bundle = bundle_pair(root)
    results = dict(engine=digest(ENGINE), card=bundle['calibration']['sha256'], panels={})
    for panel in ('held', 'test'):
        for style, method in [('clean', 'context'), ('clean', 'augment'), ('plain', 'augment')]:
            key = panel+'_'+style+'_'+method
            results['panels'][key] = verify(root, bundle, panel, style, method)
            print('PARITY', key, results['panels'][key], flush=True)
    if action_data is not None:
        from scripts.eval.export_action_lab import bundle_action, verify_action

        adapter = bundle_action(root, bundle)
        for panel in ('g2', 'g3', 'held'):
            item = verify_action(root, action_data, bundle, adapter, panel)
            results['panels'][panel+'_action'] = item
            print('ACTION', panel, item, flush=True)
        bundle['action'] = adapter
    render(bundle, destination)
    results.update(html_sha256=digest(destination), bytes=destination.stat().st_size)
    write_record(destination.with_suffix('.parity.json'), results)
    print('HTML', destination.name, results['bytes'], results['html_sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--action-data', type=Path, help='Include the optional action LoRA with parity checks')
    args = parser.parse_args()
    export(args.root, args.output, args.action_data)
