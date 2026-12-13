"""Compare exact joint decoding and marginal classifiers with the independent text control."""
from collections import Counter
import json

import numpy as np

from internnav.model.utils.previous_cut import METHODS, joint_loss, marginals
from scripts.eval.predict_previous_cut import decisions, extract
from scripts.eval.predict_start_outlines import digest
from scripts.eval.run_interactive import write_record
from scripts.eval.score_clause_transfer import normalize
from scripts.eval.score_encoder_stack import gap_difference
from scripts.eval.score_outline_confidence import PANELS
from scripts.eval.score_text_panels import measure, report
from scripts.train.fit_context_boundaries import fingerprint
from scripts.train.fit_encoder_stack import options
from scripts.train.fit_fgr_boundaries import registered_corpus
from scripts.train.fit_wordpiece_boundaries import DATA_ID

MODELS = ('context', 'duration', 'duration_marg', 'pair', 'pair_marg')
PAIRS = (('context', 'duration'), ('context', 'pair'), ('duration', 'pair'),
         ('duration_marg', 'duration'), ('pair_marg', 'pair'), ('context', 'pair_marg'))


def summarize(rows):
    base = report(rows, MODELS)
    conditional = [dict(scene=r['scene'], scores={k: dict(gaps=m['gaps'], nll=m['joint'])
                                                  for k, m in r['scores'].items()}) for r in rows]
    scenes = sorted({r['scene'] for r in rows})
    sizes = Counter(s for s, _ in {(r['scene'], r['route']) for r in rows})
    weights = np.array([sizes[s] for s in scenes])
    index = np.random.default_rng(42).integers(len(scenes), size=(5000, len(scenes)))
    differences = {}
    for left, right in PAIRS:
        counts = Counter((r['scores'][left]['complete'], r['scores'][right]['complete']) for r in rows)
        key = right+'_minus_'+left
        effect = np.array([base['methods'][right]['by_scene'][s]['complete']-
                           base['methods'][left]['by_scene'][s]['complete'] for s in scenes])
        values = (effect*weights)[index].sum(1)/weights[index].sum(1)
        interval = np.quantile(values, [.025, .975])
        differences[key] = dict(gained=counts[0, 1], lost=counts[1, 0],
                                delta=float(np.average(effect, weights=weights)), ci95=interval.tolist(),
                                gap_bce=gap_difference(rows, left, right),
                                conditional=gap_difference(conditional, left, right))
    base['differences'] = differences
    for k, row in base['methods'].items():
        row['joint_per_gap'] = sum(r['scores'][k]['joint'] for r in rows)/row['gaps']
        row['unbounded_over_six'] = sum(r['scores'][k]['unbounded'] for r in rows if len(r['reference']) > 5)
    return base


def outcomes(text, ref, p, chosen, alternate):
    marginal = marginals(p)
    independent = measure(text, ref, marginal, alternate)
    if (independent['complete'] != int(chosen['independent'] == ref)
            or independent['unbounded'] != int(chosen['unlimited'] == ref)):
        raise ValueError('Different marginal decisions')
    independent['joint'] = joint_loss(p, ref)
    # Use the validator on the actual MAP cuts. Loss and Brier use the unadjusted marginals.
    joint = measure(text, ref, [float(j in chosen['cuts']) for j in range(1, len(p)+1)], .5)
    joint['unbounded'] = int(chosen['free'] == ref)
    for key in ('nll', 'gaps', 'brier', 'mean_instruction_bce', 'joint'):
        joint[key] = independent[key]
    return joint, independent


def validate(out, panel, info):
    records = {}
    for model in METHODS:
        spec = info['models'][model]
        cfg = json.loads((out/panel/(model+'.json')).read_bytes())
        table = out/panel/(model+'.npy')
        if (cfg['inputs'] != PANELS[panel][0] or cfg['probabilities'] != digest(table)
                or cfg['weight'] != spec['weight'] or digest(out/(model+'.pt')) != spec['weight']
                or cfg['threshold'] != spec['decoder']['chosen']['threshold']
                or cfg['alternate'] != spec['independent']['chosen']['threshold']):
            raise ValueError('Mismatched prediction data')
        flat = np.load(table, mmap_mode='r', allow_pickle=False)
        pos, entries = 0, {}
        for r in cfg['rows']:
            n = r['n']
            stop = pos+n*(n+1)//2
            if r['uid'] in entries:
                raise ValueError('Repeated instruction')
            entries[r['uid']] = (r, flat[pos:stop])
            pos = stop
        if pos != len(flat):
            raise ValueError('Truncated model output')
        records[model] = (cfg, entries)
    return records


def score(root, panel, records, known, keys):
    out = root/'previous'/panel
    source = root/'transfer/inputs'/(panel+'.json')
    baseline = root/'transfer/scores/fixed'/panel/'values.json'
    if (digest(source), digest(baseline)) != PANELS[panel]:
        raise ValueError('Changed text panel or baseline')
    texts = json.loads(source.read_bytes())['rows']
    labels = {r['uid']: r for r in json.loads(baseline.read_bytes())}
    ids = [r['uid'] for r in texts]
    if any(list(index) != ids for _, index in records.values()):
        raise ValueError('Inconsistent predictions')
    rows = []
    for r in texts:
        uid = r['uid']
        if uid not in labels:
            continue
        true = labels[uid]
        ctx = true['scores']['context']
        values = dict(context=dict(ctx, joint=ctx['nll']))
        text, reference = r['instruction'], true['reference']
        for method, (spec, index) in records.items():
            chosen, flat = index[uid]
            if chosen['n'] != ctx['gaps']:
                raise ValueError('Wrong number of candidate boundaries')
            matrix = extract(flat, chosen['n'])
            audit = decisions(matrix, spec['threshold'], spec['alternate'])
            if any(chosen[k] != v for k, v in audit.items()):
                raise ValueError('Cannot reproduce saved predictions')
            values[method], values[method+'_marg'] = outcomes(text, reference, matrix, chosen, spec['alternate'])
        distinct = normalize(text) not in known and (r['scene'], str(r['route'])) not in keys
        rows.append(dict(uid=uid, scene=r['scene'], route=r['route'], reference=reference,
                         scores=values, distinct=distinct))
    if len(labels) != len(rows) or len(texts)-len(rows) != (4 if panel == 'val_seen' else 0):
        raise ValueError('Reference panel mismatch')
    write_record(out/'values.json', rows)
    result = dict(main=summarize(rows), distinct=summarize([r for r in rows if r['distinct']]),
                  reference=digest(baseline), source=digest(source), values=digest(out/'values.json'),
                  predictions={m: digest(out/(m+'.json')) for m in METHODS})
    write_record(out/'summary.json', result)
    print('SCORED', panel, len(rows), {k: (m['correct'], round(m['gap_bce'], 6))
                                      for k, m in result['main']['methods'].items()}, flush=True)


def evaluate(args):
    training, dev = registered_corpus(args)
    out = args.root/'previous'
    header = json.loads((out/'summary.json').read_bytes())
    if header['config'] != digest(out/'config.json') or fingerprint([training, dev]) != DATA_ID:
        raise ValueError('Changed model or training data')
    known = {normalize(r['goal']) for r in training+dev}
    keys = {tuple(r['key'][:2]) for r in training+dev}
    tables = {panel: validate(out, panel, header) for panel in PANELS}
    for panel, records in tables.items():
        score(args.root, panel, records, known, keys)


if __name__ == '__main__':
    evaluate(options())
