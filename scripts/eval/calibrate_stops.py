"""Audit calibration before policy selection, first-hit yield and sensitivity to false STOP costs."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from internnav.model.utils.early_stop import SPECS, TARGETS, predict, signals
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_early_stop import POLICY, losses
from scripts.eval.score_route_panel import load, load_run, panel_file
from scripts.train.fit_early_stop import first, sequence, supervision

COSTS = (0., .25, .5, 1.)
POLICIES = ('history_gain', 'history_fixed')
SCORES = ('success', 'false_stop', 'strict_1m', 'spl')


def bins(p, y):
    """Raw counts and probability mass for one trajectory of unit weight."""
    if (p.ndim != 1 or not p.size or p.shape != y.shape or not np.isin(y, (0., 1.)).all()
            or not ((p >= 0) & (p <= 1)).all()):
        raise ValueError('Expected valid probabilities and binary outcomes')
    idx = np.minimum((p*10).astype(int), 9)
    count = np.bincount(idx, minlength=10)
    sums = [np.bincount(idx, weights=a, minlength=10) for a in (p, y)]
    return np.column_stack([count, count/len(y), sums[0]/len(y), sums[1]/len(y)])


def reliability(values):
    totals = np.array(values).sum(axis=0)
    if not np.isclose(totals[:, 1].sum(), len(values)) or not values:
        raise ValueError('Unbalanced calibration weights')
    rows = []
    for i, (n, weight, est, act) in enumerate(totals):
        rows.append(dict(left=i/10, right=(i+1)/10, observations=int(n), mass=weight/len(values),
                         predicted=est/weight if n else None, observed=act/weight if n else None))
    return dict(ece=float(np.abs(totals[:, 2]-totals[:, 3]).sum()/len(values)), bins=rows)


def impacts(changes):
    """Utility differences operate on matched pairs before any averaging."""
    return {f'cost_{c:g}': changes['success']-c*changes['false_stop'] for c in COSTS}


def extract(raw, ref, card):
    meters, features = sequence(raw)
    target = supervision(raw)
    pairs, evaluated, effects = {}, {}, {}
    probabilities = {k: predict(card['models'][k], features[k]) for k in SPECS}
    probabilities['constant'] = np.broadcast_to(card['models']['distance']['base'], target.shape)
    for model, prob in probabilities.items():
        evaluated[model] = losses(target, prob)
        for j, head in enumerate(TARGETS):
            pairs[model+'_'+head] = bins(prob[:, j], target[:, j])
            for m, val in evaluated[model][head].items():
                if abs(val-ref['losses'][model][head][m]) > 1.e-12:
                    raise ValueError('Per-episode scores disagree')
    for head in TARGETS:
        for metric in ('bce', 'brier'):
            effects[f'{head}_{metric}'] = evaluated['history'][head][metric]-evaluated['distance'][head][metric]
    trigger = None
    prob = probabilities['history']
    for key, cutoff in zip(POLICIES, (.15, .20), strict=True):
        decision = first(meters, signals(prob)['gain'], cutoff)
        if decision != ref['cuts'][key] or len(meters) != ref['n']:
            raise ValueError('First triggering decision not reproduced')
        score, baseline = ref['scores'][key], ref['scores']['original']
        delta = {metric: score[metric]-baseline[metric] for metric in SCORES}
        delta.update(impacts(delta))
        effects.update({key+'_'+k: v for k, v in delta.items()})
        if key == 'history_gain' and decision is not None:
            now, future = map(int, target[decision])
            if now-future != delta['success'] or not score['calls']:
                raise ValueError('Gain target disagrees with truncated success')
            trigger = dict(index=decision, near=now, finish=future, moved=int(score['earlier']),
                           p_near=float(prob[decision, 0]), p_finish=float(prob[decision, 1]))
    note = {k: ref[k] for k in ('uid', 'route', 'scene', 'part')}
    return dict(note, trigger=trigger, effects=effects), pairs


def yield_at_trigger(rows):
    called = [r['trigger'] for r in rows if r['trigger'] is not None]
    result = dict(calls=len(called), changed=sum(r['moved'] for r in called),
                  both=sum(r['near'] == r['finish'] == 1 for r in called),
                  neither=sum(r['near'] == r['finish'] == 0 for r in called),
                  gained=sum(r['near'] > r['finish'] for r in called),
                  lost=sum(r['near'] < r['finish'] for r in called))
    if called:
        for label in ('near', 'finish', 'p_near', 'p_finish'):
            result[label] = float(np.mean([r[label] for r in called]))
        result.update(predicted=result['p_near']-result['p_finish'], observed=result['near']-result['finish'])
    return result


def paired(rows, through):
    """One mean within each scene of equally replicated routes."""
    groups = defaultdict(list)
    columns = list(rows[0]['effects'])
    for r in rows:
        groups[(r['scene'], r['route'])].append(r)
    by_scene = defaultdict(list)
    for (scene, _), seq in groups.items():
        if sorted(r['part'] for r in seq) != list(range(1, through+1)):
            raise ValueError('Missing or duplicated phrasing')
        by_scene[scene].append(np.mean([[r['effects'][col] for col in columns] for r in seq], 0))
    matrix = np.array([np.mean(by_scene[s], 0) for s in sorted(by_scene)])
    idx = np.random.default_rng(42).integers(0, len(matrix), (10000, len(matrix)))
    bounds = np.quantile(matrix[idx].mean(axis=1), [.025, .975], axis=0)
    return {k: dict(delta=float(v), ci95=ci.tolist()) for k, v, ci in zip(columns, matrix.mean(0), bounds.T, strict=True)}


def summarize(rows, reference, through):
    triggered = yield_at_trigger(rows)
    effects = paired(rows, through)
    balance = {}
    for policy in POLICIES:
        initial = reference['methods'][policy]
        for field in SCORES:
            orig = initial['paired']
            now = effects[policy+'_'+field]
            if (abs(now['delta']-orig['difference'][field]) > 1.e-10 or
                    not np.allclose(now['ci95'], orig['ci95'][field], rtol=0., atol=1.e-10)):
                raise ValueError('Changed matched outcomes')
        if policy == 'history_gain':
            for field, k in [('calls', 'calls'), ('changed', 'changed'), ('gained', 'wins'), ('lost', 'losses')]:
                if triggered[field] != initial[k]:
                    raise ValueError('Trigger totals changed')
        gain = effects[policy+'_success']['delta']
        extra = effects[policy+'_false_stop']['delta']
        balance[policy] = gain/extra if gain > 0 and extra > 0 else None
    return dict(n=len(rows), triggered=triggered, changes=effects, breakeven=balance)


def run(root, archive, through):
    folder = root/'scores'/f'early_stop_held_{through}'
    saved = load(folder/'summary.json')
    policy = root/'early_stop/policy.json'
    if fingerprint(policy) != POLICY or saved['policy'] != POLICY:
        raise ValueError('Wrong early-stop policy')
    card = load(policy)
    files = root/'protocol/panels'
    arms, _, hashes = load_run(root/'nav/held', panel_file(files, 'held'), archive/'raw/val_unseen.json.gz',
                               through=through)
    if saved['sha256'] != hashes:
        raise ValueError('Source manifest changed')
    exclusive = set(load(panel_file(files, 'exclusive'))['uids'])
    dest = root/'scores'/f'calibration_held_{through}'
    output = dict(policy=POLICY, earlier=fingerprint(folder/'summary.json'), through=through, reports={},
                  bootstrap=dict(draws=10000, seed=42, unit='scene'))
    for name, records in arms.items():
        path = folder/(name+'.json')
        ref = saved['reports'][name]
        if fingerprint(path) != ref['values']:
            raise ValueError('Changed episode scores')
        pairs = [extract(records[r['uid']], r, card) for r in load(path)]
        rows, hist = zip(*pairs, strict=True)
        if len(rows) != len(records) or len({r['uid'] for r in rows}) != len(rows):
            raise ValueError('Incomplete calibration data')
        summary = summarize(rows, ref['main'], through)
        summary['calibration'] = {k: reliability([h[k] for h in hist]) for k in hist[0]}
        partial = [r for r in rows if r['uid'] in exclusive]
        path = dest/(name+'.json')
        write_record(path, rows)
        output['reports'][name] = dict(main=summary, exclusive=summarize(partial, ref['exclusive'], through),
                                       values=fingerprint(path))
        print('CALIBRATION', name, len(rows), summary['triggered'])
    write_record(dest/'summary.json', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--through', type=int, required=True, choices=(1, 3))
    args = parser.parse_args()
    run(args.root, args.archive, args.through)
