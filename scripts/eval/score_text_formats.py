"""Audit and score synthetic formatting interventions without counting them as extra test cases."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.context_boundaries import ContextSegmenter
from scripts.eval.predict_start_outlines import digest
from scripts.eval.predict_text_panels import FIXED
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import write_record
from scripts.eval.score_clause_transfer import normalize
from scripts.eval.score_route_boundaries import HELD_INPUTS, HELD_LABELS
from scripts.eval.score_text_panels import measure, report
from scripts.train.fit_fgr_boundaries import registered_corpus
from scripts.train.fit_text_formats import ARMS, FORMATS, transform

SOURCES = {'test': ('601560ad6534c0048a50c22f0ec4d5ec4e1381fece54a708c0c4da0dffe869e2',
                    '5339c533017f1bf0d4a19b2f5c03eb12b292adbe27ad08beaa72ba8b8f6b7c2c'),
           'held': (HELD_INPUTS, HELD_LABELS)}
METHODS = ('context', *ARMS, 'control04', 'augment04')


def load_models(root):
    folder = root/'format'
    src = root/'context/context.pt'
    summary = json.loads((folder/'summary.json').read_bytes())
    if digest(src) != FIXED['context'] or digest(folder/'config.json') != summary['config']:
        raise ValueError('Changed model or training setup')
    models = dict(context=ContextSegmenter.load(src))
    for name in ARMS:
        dest = folder/(name+'.pt')
        if digest(dest) != summary['models'][name]['weight']['sha256']:
            raise ValueError('Model identity changed')
        models[name] = ContextSegmenter.load(dest)
    return models


def inputs(root, panel):
    src = root/'transfer/inputs'/(panel+'.json')
    if digest(src) != SOURCES[panel][0]:
        raise ValueError('Incompatible instruction sample')
    return json.loads(src.read_bytes())['rows']


def predict(root, models, panel, style):
    examples = inputs(root, panel)
    texts = [transform(r['instruction'], style) for r in examples]
    predictions = {}
    for name, model in models.items():
        probs = [s for j in range(0, len(texts), 128) for s in model.scores(texts[j:j+128])]
        predictions[name] = dict(threshold=model.threshold, probabilities=probs)
    folder = root/'format'/panel/style
    write_once(folder/'predictions.json', dict(source=SOURCES[panel][0], style=style,
                                             training=digest(root/'format/summary.json'), scores=predictions))
    print('PREDICT', panel, style, len(texts), flush=True)


def overlap(known, texts, targets):
    counts = Counter(normalize(s) for s in texts)
    groups = defaultdict(set)
    for text, ref in zip(texts, targets, strict=True):
        groups[normalize(text)].add(tuple(ref))
    seen = [normalize(t) in known for t in texts]
    repeated = [counts[normalize(t)] > 1 for t in texts]
    usable = [not (a or b) for a, b in zip(seen, repeated, strict=True)]
    return dict(known=sum(seen), repeated=sum(repeated), duplicate_groups=sum(n > 1 for n in counts.values()),
                conflicting_labels=sum(len(y)>1 for y in groups.values()), unique_unseen=sum(usable)), usable


def bce_gap(rows):
    """The pooled gap denominator must be resampled with the two sums of losses."""
    totals = defaultdict(lambda: np.zeros(3))
    for r in rows:
        a, b = (r['scores'][name] for name in ARMS)
        if a['gaps'] != b['gaps']:
            raise ValueError('Gap denominators differ')
        totals[r['scene']] += [a['nll'], b['nll'], b['gaps']]
    sums = np.array([totals[k] for k in sorted(totals)])
    index = np.random.default_rng(42).integers(len(sums), size=(5000, len(sums)))
    values = sums[index].sum(1)
    diff = (values[:, 1]-values[:, 0])/values[:, 2]
    a, b, n = sums.sum(0)
    return dict(delta=float((b-a)/n), ci95=np.quantile(diff, [.025, .975]).tolist(), gaps=int(n))


def score(root, panel, style, known):
    examples = inputs(root, panel)
    reference = root/'transfer/scores/fixed'/panel/'values.json'
    if digest(reference) != SOURCES[panel][1]:
        raise ValueError('Reference labels changed')
    refs = json.loads(reference.read_bytes())
    texts = [transform(r['instruction'], style) for r in examples]
    duplicates, keep = overlap(known, texts, [r['reference'] for r in refs])
    folder = root/'format'/panel/style
    pred = folder/'predictions.json'
    saved = json.loads(pred.read_bytes())
    if (saved['style'] != style or saved['source'] != SOURCES[panel][0]
            or saved['training'] != digest(root/'format/summary.json')):
        raise ValueError('Prediction origin changed')
    items = []
    for i, (r, ref) in enumerate(zip(examples, refs, strict=True)):
        if any(r[k] != ref[k] for k in ('scene', 'route', 'uid')):
            raise ValueError('Wrong evaluation identity')
        labels, scores = ref['reference'], {}
        for key in METHODS:
            method = saved['scores'][key.removesuffix('04')]
            threshold = method['threshold'] if not key.endswith('04') else .4
            scores[key] = measure(texts[i], labels, method['probabilities'][i], threshold)
        if style == 'clean' and scores['context']['complete'] != ref['scores']['context']['complete']:
            raise ValueError('Frozen clean prediction mismatch')
        items.append(dict(uid=r['uid'], scene=r['scene'], route=r['route'], reference=labels, scores=scores,
                          distinct=keep[i]))
    write_record(folder/'values.json', items)
    clean = [r for r in items if r['distinct']]
    result = report(items, METHODS)
    result.update(overlap=duplicates, distinct=report(clean, METHODS) if clean else None,
                  bce_delta=bce_gap(items), file_sha256=digest(folder/'values.json'), inference_sha256=digest(pred))
    write_record(folder/'summary.json', result)
    print('FORMAT_SCORE', panel, style, duplicates,
          {k: (v['correct'], round(v['gap_bce'], 5)) for k, v in result['methods'].items()}, flush=True)
    return items


def compare_styles(data):
    output = {}
    for name in METHODS:
        rows = []
        for i, row in enumerate(data['clean']):
            if any(entries[i]['uid'] != row['uid'] for entries in data.values()):
                raise ValueError('Different samples between interventions')
            values = {key: items[i]['scores'][name] for key, items in data.items()}
            rows.append(dict(row, scores=values))
        output[name] = report(rows, FORMATS)['paired']
    return output


def evaluate(args):
    models = load_models(args.root)
    for panel in SOURCES:
        for style in FORMATS:
            predict(args.root, models, panel, style)
    train, dev = registered_corpus(args)
    known = {s: {normalize(transform(item['goal'], s)) for item in train+dev} for s in FORMATS}
    for panel in SOURCES:
        groups = {s: score(args.root, panel, s, known[s]) for s in FORMATS}
        write_record(args.root/'format'/panel/'contrasts.json', compare_styles(groups))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'train', 'dev', 'starts', 'manifest'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--exclude', type=Path, nargs='+', required=True)
    torch.set_num_threads(2)
    evaluate(parser.parse_args())
