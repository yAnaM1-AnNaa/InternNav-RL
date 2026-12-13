"""Independent exact-list confidence audit for two unmodified text models."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from internnav.model.utils.selective_outline import FLOOR, REGISTRY, adjusted, joint, select_model
from scripts.eval.predict_start_outlines import digest
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import write_record
from scripts.eval.score_text_formats import SOURCES, load_models
from scripts.eval.score_text_panels import measure, report
from scripts.train.fit_fgr_boundaries import registered_corpus
from scripts.train.fit_text_formats import FORMATS, transform

PANELS = {**SOURCES, 'val_seen': ('d440e74f5aefcd65b14ecd3cd5c4772399b9625f807f240cd4c2b6eeab4e2286',
                                'bf683c66481b69093c89ea5252105590b30a22dff32fc1c00d86ed84934ca523')}
MODELS = ('context', 'augment')


def fit(probabilities, correct):
    """Penalize departure from the identity rather than favoring a constant."""
    raw, y = np.asarray(probabilities, dtype=float), np.asarray(correct, dtype=float)
    if (raw.ndim != 1 or not raw.size or raw.shape != y.shape or not np.isin(y, [0, 1]).all()
            or not ((raw > 0) & (raw < 1)).all()):
        raise ValueError('Invalid calibration sample')
    design = np.column_stack((np.log(raw)-np.log1p(-raw), np.ones_like(raw)))
    start = np.array([1., 0.])

    def objective(x):
        z, penalty = design @ x, x-start
        loss = (np.logaddexp(0., z)-z*y).sum() + penalty @ penalty / 2
        grad = design.T @ (expit(z)-y) + penalty
        return loss, grad

    result = minimize(objective, start, method='L-BFGS-B', jac=True,
                      bounds=[(0, None), (None, None)], options={'ftol': 1e-14})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    return dict(slope=float(result.x[0]), intercept=float(result.x[1]))


def inference(models, texts):
    return {m: [row for i in range(0, len(texts), 128) for row in models[m].scores(texts[i:i+128])]
            for m in MODELS}


def train(args, models):
    if any(models[m].threshold != .4 for m in MODELS):
        raise ValueError('Expected frozen model cutoffs of 0.4')
    _, dev = registered_corpus(args)
    entries = []
    for style in ('clean', 'plain'):
        texts = [transform(row['goal'], style) for row in dev]
        probs = inference(models, texts)
        for i, (t, row) in enumerate(zip(texts, dev, strict=True)):
            selected = select_model(t)
            scores = probs[selected][i]
            flags = measure(t, row['splits'], scores, .4)
            entries.append(dict(index=i, style=style, model=selected, valid=flags['valid'],
                                usable=flags['executable'], raw=joint(scores) if flags['valid'] else 0.))
    root = args.root
    rows = [r for r in entries if r['valid']]
    params = fit([r['raw'] for r in rows], [r['usable'] for r in rows])
    paths = dict(context=root/'context/context.pt', augment=root/'format/augment.pt')
    folder = root/'selective'
    write_once(folder/'development.json', entries)
    card = dict(version=REGISTRY, params=params, total=len(entries), valid=len(rows),
                base_rate=sum(r['usable'] for r in entries)/len(entries),
                development=digest(folder/'development.json'), manifest=digest(args.manifest),
                weights={k: digest(p) for k, p in paths.items()})
    write_once(folder/'calibration.json', card)
    print('FROZEN', card['total'], card['valid'], card['params'], flush=True)
    return card


def loss(y, p):
    py = p if y else 1-p
    return -math.log(max(FLOOR, min(1-FLOOR, py))), (y-p)**2


def reliability(rows, field):
    groups = [[] for _ in range(10)]
    for r in rows:
        p = r[field]
        if not 0 <= p <= 1:
            raise ValueError('Probabilities out of range')
        groups[min(9, int(p*10))].append((p, r['usable']))
    bins = []
    for i, pairs in enumerate(groups):
        predicted, observed = np.mean(pairs, axis=0).tolist() if pairs else (None, None)
        bins.append(dict(bin=i, count=len(pairs), mean=predicted, frequency=observed))
    values = [loss(r['usable'], r[field]) for r in rows]
    nll, brier = np.mean(values, axis=0).tolist()
    return dict(bins=bins, logloss=nll, brier=brier, retained={
        str(level): retained(rows, field, level) for level in (.9, .95)})


def retained(rows, field, level):
    kept = [r for r in rows if r['valid'] and r[field] >= level]
    good = int(sum(r['usable'] for r in kept))
    return dict(count=len(kept), usable=good, errors=len(kept)-good, coverage=len(kept)/len(rows),
                precision=good/len(kept) if kept else None)


def delta(rows, draws=5000):
    grouped = defaultdict(lambda: np.zeros(3))
    for r in rows:
        a, b = loss(r['usable'], r['raw'])
        c, d = loss(r['usable'], r['calibrated'])
        grouped[r['scene']] += np.array([c-a, d-b, 1])
    totals = np.stack([grouped[k] for k in sorted(grouped)])
    idx = np.random.default_rng(42).integers(len(totals), size=(draws, len(totals)))
    sample = totals[idx].sum(1)
    low_high = np.quantile(sample[:, :2]/sample[:, 2:], [.025, .975], axis=0)
    return {name: dict(delta=float(totals[:, j].sum()/len(rows)), ci95=low_high[:, j].tolist())
            for j, name in enumerate(('logloss', 'brier'))}


def evaluate(root, models, card, panel):
    in_path = root/'transfer/inputs'/(panel+'.json')
    ref_path = root/'transfer/scores/fixed'/panel/'values.json'
    if (digest(in_path), digest(ref_path)) != PANELS[panel]:
        raise ValueError('Changed evaluation sample')
    inputs = json.loads(in_path.read_bytes())['rows']
    refs = {r['uid']: r for r in json.loads(ref_path.read_bytes())}
    source = [r for r in inputs if r['uid'] in refs]
    if len(source) != len(refs) or len(inputs)-len(source) != (4 if panel == 'val_seen' else 0):
        raise ValueError('Unexpected label omissions')
    for style in FORMATS:
        dest = root/'selective'/panel/style
        texts = [transform(r['instruction'], style) for r in source]
        probs = inference(models, texts)
        rows = []
        for i, (r, t) in enumerate(zip(source, texts, strict=True)):
            ref = refs[r['uid']]
            if any(r[key] != ref[key] for key in ('scene', 'route')):
                raise ValueError('Sample mismatch')
            selected = select_model(t)
            scores = {key: measure(t, ref['reference'], probs[key][i], .4) for key in MODELS}
            switch = scores['switch'] = scores[selected]
            if style == 'clean' and scores['context']['complete'] != ref['scores']['context']['complete']:
                raise ValueError('Clean result changed')
            valid = switch['valid']
            raw = joint(probs[selected][i]) if valid else 0.
            rows.append(dict(uid=r['uid'], scene=r['scene'], route=r['route'], reference=ref['reference'],
                             model=selected, scores=scores, valid=valid, usable=switch['executable'], raw=raw,
                             calibrated=adjusted(raw, **card['params']) if valid else 0.,
                             fixed=card['base_rate'] if valid else 0.))
        summary = report(rows, (*MODELS, 'switch'))
        write_record(dest/'values.json', rows)
        summary.update(models=dict(Counter(r['model'] for r in rows)), sources=PANELS[panel],
                       calibration=digest(root/'selective/calibration.json'), values=digest(dest/'values.json'),
                       missing=[r['uid'] for r in inputs if r['uid'] not in refs], delta=delta(rows),
                       confidence={field: reliability(rows, field) for field in ('fixed', 'raw', 'calibrated')})
        write_record(dest/'summary.json', summary)
        print(panel, style, summary['n'], summary['methods']['switch']['correct'],
              summary['delta']['logloss'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'train', 'dev', 'starts', 'manifest'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--exclude', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    models = load_models(args.root)
    card = train(args, models)
    for key in PANELS:
        evaluate(args.root, models, card, key)
