"""Fit and evaluate a calibration curve for the augmented model without a punctuation switch."""
import argparse
import json
from pathlib import Path

import torch

from internnav.model.utils.selective_outline import RobustOutline, adjusted, joint
from scripts.eval.predict_start_outlines import digest
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import write_record
from scripts.eval.score_outline_confidence import delta, fit, reliability
from scripts.eval.score_partial_formats import PROBES
from scripts.eval.score_text_formats import SOURCES, load_models
from scripts.eval.score_text_panels import measure
from scripts.train.fit_fgr_boundaries import registered_corpus
from scripts.train.fit_text_formats import transform


def prepare(args):
    model = load_models(args.root)['augment']
    if model.threshold != .4:
        raise ValueError('Wrong augmented cutoff')
    _, dev = registered_corpus(args)
    result = []
    for style in ('clean', 'plain'):
        texts = [transform(r['goal'], style) for r in dev]
        scores = [p for i in range(0, len(texts), 128) for p in model.scores(texts[i:i+128])]
        for i, (t, q) in enumerate(zip(texts, scores, strict=True)):
            verdict = measure(t, dev[i]['splits'], q, .4)
            result.append(dict(style=style, index=i, usable=verdict['executable'],
                               valid=verdict['valid'], raw=joint(q) if verdict['valid'] else 0.))
    folder = args.root/'robust'
    write_once(folder/'development.json', result)
    valid = [r for r in result if r['valid']]
    weights = args.root/'format/augment.pt'
    card = dict(version='augmented-logit-v1', weights=digest(weights), valid=len(valid), total=len(result),
                base_rate=sum(r['usable'] for r in result)/len(result), development=digest(folder/'development.json'),
                params=fit([r['raw'] for r in valid], [r['usable'] for r in valid]))
    write_once(folder/'calibration.json', card)
    print('CURVE', card['params'], flush=True)
    return RobustOutline(weights, folder/'calibration.json').card


def score(root, card, panel, style):
    source = root/'partial'/panel/style
    folder = root/'robust'/panel/style
    prior = json.loads((source/'summary.json').read_bytes())
    if (prior['predictions'] != digest(source/'predictions.json')
            or prior['values'] != digest(source/'values.json')):
        raise ValueError('Prediction or reference changed')
    saved = json.loads((source/'predictions.json').read_bytes())
    if saved['checkpoints'][1] != card['weights'] or saved['source'] != SOURCES[panel][0]:
        raise ValueError('Checkpoint identity mismatch')
    judged = json.loads((source/'values.json').read_bytes())
    rows = []
    for row, p in zip(judged, saved['probabilities']['augment'], strict=True):
        outcome = row['scores']['augment']
        valid = outcome['valid']
        raw = joint(p) if valid else 0.
        adjusted_score = adjusted(raw, **card['params']) if valid else 0.
        rows.append(dict(uid=row['uid'], scene=row['scene'], route=row['route'], valid=valid,
                         usable=outcome['executable'], raw=raw, calibrated=adjusted_score,
                         fixed=card['base_rate'] if valid else 0.))
    result = dict(n=len(rows), calibration=digest(root/'robust/calibration.json'),
                  delta=delta(rows), source=digest(source/'summary.json'),
                  confidence={k: reliability(rows, k) for k in ('fixed', 'raw', 'calibrated')})
    write_record(folder/'values.json', rows)
    write_record(folder/'summary.json', dict(result, values=digest(folder/'values.json')))
    q = result['confidence']['calibrated']
    print(panel, style, len(rows), round(q['logloss'], 5), q['retained']['0.9'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'train', 'dev', 'starts', 'manifest'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--exclude', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    card = prepare(args)
    for panel in SOURCES:
        for style in PROBES:
            score(args.root, card, panel, style)
