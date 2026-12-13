"""Train two stopping signals on previously evaluated routes, without opening held rollouts."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from internnav.model.utils.early_stop import MotionPrefix, SPECS, TARGETS, predict, signals
from scripts.eval.route_panel import read_panel, write_once
from scripts.eval.run_interactive import fingerprint
from scripts.eval.score_route_panel import panel_file
from scripts.eval.summarize_interactive import read_arm

GROUPS = [('ce_answer', 0, 66), ('ce_extra_answer', 6, 60), ('ce_distant', 0, 43)]


def sequence(record):
    if len(record['events']) > 120 or record['task']['radius'] != 3.:
        raise ValueError('Expected the 120-action primary protocol')
    motion = MotionPrefix(record['task']['instruction'])
    values = {key: [] for key in SPECS}
    meters = []
    for i, event in enumerate(record['events']):
        if event['index'] != i:
            raise ValueError('Non-sequential command prefix')
        for key in SPECS:
            values[key].append(motion.inputs(key))
        meters.append(motion.meters[-1])
        if i+1 < len(record['events']):
            motion.after(event['action'], event['moved_m'], event['collided'])
    return np.array(meters), {k: np.array(v) for k, v in values.items()}


def supervision(record):
    n = len(record['events'])
    near = np.array(record['distances'][:n]) < 3.
    return np.stack([near, np.full(n, record['stats']['success'])], axis=-1).astype(float)


def fit(inputs, targets):
    x = np.concatenate(inputs)
    y = np.concatenate(targets)
    w = np.concatenate([np.full(len(item), 1./len(item)) for item in inputs])
    if (len(inputs) != len(targets) or x.ndim != 2 or y.shape != (len(x), 2)
            or any(len(a) != len(b) for a, b in zip(inputs, targets))
            or not np.isfinite(x).all() or not np.isin(y, [0., 1.]).all()):
        raise ValueError('Invalid rows or labels')
    mu = np.average(x, axis=0, weights=w)
    std = np.sqrt(np.average((x-mu)**2, axis=0, weights=w))
    std[std < 1.e-6] = 1.
    matrix = np.column_stack((np.ones(len(x)), (x-mu)/std))
    base = np.average(y, axis=0, weights=w)
    if (base <= 0.).any() or (base >= 1.).any():
        raise ValueError('Both labels need at least two classes in training')

    def objective(z):
        coefs = z.reshape(-1, 2)
        score = matrix @ coefs
        penalty = coefs.copy()
        penalty[0] = 0
        loss = np.sum(w[:, None]*(np.logaddexp(0, score)-y*score)) + .5*np.sum(penalty**2)
        grad = matrix.T @ (w[:, None]*(expit(score)-y)) + penalty
        return loss, grad.ravel()

    params = np.zeros((matrix.shape[1], 2))
    params[0] = np.log(base/(1-base))
    result = minimize(objective, params.ravel(), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=1000, ftol=1.e-13))
    if not result.success:
        raise RuntimeError(result.message)
    coef = result.x.reshape(-1, 2)
    return dict(mean=mu.tolist(), scale=std.tolist(), weights=coef[1:].tolist(), bias=coef[0].tolist(),
                base=base.tolist(), steps=int(result.nit), objective=float(result.fun))


def first(meters, score, level):
    if level is None:
        return None
    hit = np.flatnonzero((meters >= 2.-1.e-5) & (score >= level))
    return int(hit[0]) if hit.size else None


def tune(rows, spec, key):
    search = list(range(40, 96, 5) if key == 'near' else range(0, 61, 5))
    results = []
    for level in [None]+[k/100. for k in search]:
        grouped = defaultdict(list)
        calls = wins = losses = 0
        for row in rows:
            i = first(row['meters'], signals(row['cv'][spec])[key], level)
            original = int(row['y'][0, 1])
            chosen = original if i is None else int(row['y'][i, 0])
            grouped[row['scene']].append(chosen-original)
            calls += int(i is not None)
            wins += int(chosen > original)
            losses += int(chosen < original)
        difference = float(np.mean([np.mean(v) for v in grouped.values()]))
        results.append(dict(threshold=level, calls=calls, gained=wins, lost=losses, difference=difference))
    best = max(results, key=lambda r: (round(r['difference'], 12), -r['calls'],
                                       2. if r['threshold'] is None else r['threshold']))
    return results, best


def controls(root, archive):
    _, old = read_panel(panel_file(root/'protocol/panels', 'extension'), archive/'raw/val_unseen.json.gz')
    existing = {(task.scene, task.route): task.uid for part, _, task in old if part == 1}
    rows, ids, config = [], {}, None
    for name, skip, count in GROUPS:
        folder = archive/name/'direct'
        records = read_arm(folder, skip=skip)
        if len(records) != count:
            raise ValueError(f'Incomplete {name}')
        for uid, r in sorted(records.items()):
            scene, route = r['task']['scene'], r['task']['route']
            c = dict(r['config'])
            c.pop('selection', None)
            if (c['budget'] != 120 or c['switches']['QUERY_ORDER'] != 'answer_first'
                    or c['switches']['VISUAL_HISTORY_MODE'] is not None or r['arm'] != 'direct'
                    or existing.pop((scene, route), None) != uid or (config is not None and config != c)):
                raise ValueError(f'Inconsistent policy or unexpected route for {uid}')
            config = c
            meters, x = sequence(r)
            ids[uid] = fingerprint(folder/(uid+'.json'))
            rows.append(dict(uid=uid, scene=scene, route=route, meters=meters, x=x, cv={}, y=supervision(r)))
    if existing or len(ids) != 169:
        raise ValueError('Expected all 169 old routes exactly once')
    return rows, ids


def fit_controls(rows):
    scenes = sorted(set(r['scene'] for r in rows))
    models, choices, grid = {}, {}, {}
    for spec in SPECS:
        for omit in scenes+[None]:
            data = [r for r in rows if r['scene'] != omit]
            model = fit([r['x'][spec] for r in data], [r['y'] for r in data])
            if omit is None:
                models[spec] = model
                continue
            for row in rows:
                if row['scene'] == omit:
                    row['cv'][spec] = predict(model, row['x'][spec])
        for key in ('near', 'gain'):
            name = spec+'_'+key
            grid[name], choices[name] = tune(rows, spec, key)
            print('CHOSEN', name, choices[name], flush=True)
    return models, choices, grid


def train(root, archive):
    rows, ids = controls(root, archive)
    output = root/'early_stop'
    models, choices, grid = fit_controls(rows)
    cv = [dict(uid=r['uid'], scene=r['scene'], route=r['route'], y=r['y'].tolist(), meters=r['meters'].tolist(),
               predictions={k: v.tolist() for k, v in r['cv'].items()}) for r in rows]
    write_once(output/'cv.json', cv)
    write_once(output/'selection.json', dict(digests=ids, grid=grid, cv=fingerprint(output/'cv.json')))
    write_once(output/'policy.json', dict(version=1, models=models, choices=choices, targets=list(TARGETS),
                                        selection=fingerprint(output/'selection.json')))
    print('SAVED', len(ids), sum(len(r['meters']) for r in rows), fingerprint(output/'policy.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    args = parser.parse_args()
    train(args.root, args.archive)
