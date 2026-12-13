"""Score fixed encoder combinations by complete lists and gap-level log loss."""
from collections import defaultdict
import json

import numpy as np

from scripts.eval.predict_start_outlines import digest
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import write_record
from scripts.eval.score_clause_transfer import normalize
from scripts.eval.score_outline_confidence import PANELS
from scripts.eval.score_text_panels import load_predictions, measure, report
from scripts.train.fit_context_boundaries import fingerprint
from scripts.train.fit_encoder_stack import BASES, COMBINATIONS, combine, features, options
from scripts.train.fit_fgr_boundaries import registered_corpus
from scripts.train.fit_wordpiece_boundaries import DATA_ID

ALL = (*BASES, *COMBINATIONS)


def gap_difference(rows, base, trial, draws=5000):
    """Recompute the ratio from pooled numerator and denominator on every draw."""
    totals = defaultdict(lambda: np.zeros(2))
    for r in rows:
        left, right = r['scores'][base], r['scores'][trial]
        if left['gaps'] != right['gaps']:
            raise ValueError('Mismatch between gap counts')
        totals[r['scene']] += np.array([right['nll']-left['nll'], left['gaps']])
    sums = np.stack([totals[s] for s in sorted(totals)])
    idx = np.random.default_rng(42).integers(len(sums), size=(draws, len(sums)))
    resampled = sums[idx].sum(1)
    if (resampled[:, 1] <= 0).any():
        raise ValueError('Empty resample')
    nll, n = sums.sum(0)
    values = resampled[:, 0]/resampled[:, 1]
    return dict(delta=float(nll/n), gaps=int(n), ci95=np.quantile(values, [.025, .975]).tolist())


def describe(rows):
    summary = report(rows, ALL)
    summary['gap_delta'] = {k+'_minus_'+b: gap_difference(rows, b, k)
                            for k in COMBINATIONS for b in ALL[:ALL.index(k)]}
    return summary


def combine_panel(args, panel, card):
    root, archive = args.root, args.archive
    path = root/'transfer/inputs'/(panel+'.json')
    if digest(path) != PANELS[panel][0]:
        raise ValueError('Different inference inputs')
    texts = json.loads(path.read_bytes())['rows']
    bases, info = load_predictions(root, archive, panel, path, texts, BASES)
    if any(q['weights'] != card['sources'][k]['weights'] or q['threshold'] != card['sources'][k]['threshold']
           for k, q in info.items()):
        raise ValueError('Immutable ensemble changed')
    x, ends = features({k: v[1] for k, v in bases.items()})
    bundle = {}
    for k in COMBINATIONS:
        method = card['models'][k]
        cutoff = method['development']['chosen']['threshold']
        scores = combine(x, ends, method['params'])
        bundle[k] = dict(threshold=cutoff, probabilities=scores)
        bases[k] = (cutoff, scores)
    folder = root/'combination'/panel
    write_once(folder/'predictions.json', dict(source=PANELS[panel][0], info=info,
                                             card=digest(root/'combination/card.json'), outputs=bundle))
    return texts, bases


def score(args, panel, material, known, keys):
    texts, predictions = material
    ref_file = args.root/'transfer/scores/fixed'/panel/'values.json'
    if digest(ref_file) != PANELS[panel][1]:
        raise ValueError('Changed reference')
    labels = {r['uid']: r for r in json.loads(ref_file.read_bytes())}
    rows, excluded = [], []
    for i, r in enumerate(texts):
        ref = labels.get(r['uid'])
        if ref is None:
            excluded.append(r['uid'])
            continue
        if (ref['scene'], ref['route']) != (r['scene'], r['route']):
            raise ValueError('Wrong route')
        text = r['instruction']
        values = {k: measure(text, ref['reference'], p[i], t) for k, (t, p) in predictions.items()}
        if values['context'] != ref['scores']['context']:
            raise ValueError('Changed reference model')
        rows.append(dict(uid=r['uid'], scene=r['scene'], route=r['route'], reference=ref['reference'],
                         distinct=normalize(text) not in known and (r['scene'], str(r['route'])) not in keys,
                         scores=values))
    if len(rows) != len(labels) or len(excluded) != (4 if panel == 'val_seen' else 0):
        raise ValueError('Invalid label count')
    folder = args.root/'combination'/panel
    write_record(folder/'values.json', rows)
    summary = describe(rows)
    summary.update(panel=panel, excluded=excluded, distinct=describe([r for r in rows if r['distinct']]),
                   values=digest(folder/'values.json'), reference=digest(ref_file),
                   predictions=digest(folder/'predictions.json'), card=digest(folder.parent/'card.json'))
    write_record(folder/'summary.json', summary)
    print('SCORED', panel, len(rows), {k: (v['correct'], round(v['gap_bce'], 6))
                                      for k, v in summary['methods'].items()}, flush=True)


def evaluate(args):
    training, dev = registered_corpus(args)
    folder = args.root/'combination'
    card = json.loads((folder/'card.json').read_bytes())
    if (tuple(card['bases']) != BASES or card['inputs'] != digest(folder/'dev_inputs.json')
            or card['data'] != DATA_ID or fingerprint([training, dev]) != DATA_ID):
        raise ValueError('Training data mismatch')
    known = {normalize(r['goal']) for r in training+dev}
    keys = {tuple(r['key'][:2]) for r in training+dev}
    combined = {k: combine_panel(args, k, card) for k in PANELS}
    for panel, material in combined.items():
        score(args, panel, material, known, keys)


if __name__ == '__main__':
    evaluate(options())
