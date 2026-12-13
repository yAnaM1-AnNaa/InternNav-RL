"""Pair the same frozen progress weights with observation-based and movement-based updates."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.motion_sampling import ARC, MotionSampler, MotionTracker, segment
from internnav.model.utils.temporal_progress import MODES
from scripts.eval.predict_start_outlines import digest
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import write_record
from scripts.eval.score_step_progress import automatic
from scripts.eval.score_temporal_progress import (
    CONDITIONS, evaluate_predictions, infer, load, restore,
)
from scripts.train.fit_step_progress import check_disjoint, read

METHODS = ('history', 'recurrent', 'recurrent_motion', 'chain', 'chain_motion')
RATES = ('full', 'every2', 'every3', 'same2', 'same3')


def train_spacing(rows):
    history = {}
    for r in rows:
        if r.key in history and not np.array_equal(history[r.key], r.poses):
            raise ValueError('Different poses for two descriptions of the same route')
        history[r.key] = r.poses
    increments = [segment(a, b)[1] for p in history.values() for a, b in zip(p[:-1], p[1:])]
    if not increments or min(increments) <= 0.:
        raise ValueError('Empty motion increments')
    return dict(routes=len(history), steps=len(increments), spacing=float(np.mean(increments)), arc=ARC)


def sample(poses, spacing):
    knots, mapping = [], []
    sampler = MotionSampler(spacing)
    for pose in poses:
        knots.extend(sampler.push(pose))
        mapping.append(len(knots)-1)
    return np.asarray(knots), np.asarray(mapping)


def predict(nets, spacing, steps, poses, check=None):
    update, index = sample(poses, spacing)
    counts = np.diff(index, prepend=-1)
    raw = infer(nets, steps, poses)
    spaced = infer(nets, steps, update)
    guesses = {k: raw[0][k] for k in ('history', *MODES)}
    probabilities = {k: raw[1][k] for k in ('history', *MODES)}
    for mode in MODES:
        name = mode+'_motion'
        guesses[name] = spaced[0][mode][index]
        probabilities[name] = spaced[1][mode][index]
        if check is not None:
            tracker = MotionTracker(nets[mode], spacing)
            tracker.reset(steps)
            ids, estimates = [], []
            for i, p in enumerate(poses):
                result = tracker.update(p)
                if result['updates'] != index[i]+1:
                    raise ValueError('Online sampling differs from observed prefix')
                ids.append(result['index'])
                estimates.append(result['probabilities'])
            error = float(np.max(np.abs(np.array(estimates)-probabilities[name])))
            if error > 2.e-5:
                raise ValueError('Online progress changed')
            check[mode]['max_error'] = max(check[mode]['max_error'], error)
            check[mode]['steps'] += len(poses)
            check[mode]['choices'] += int(np.sum(guesses[name] != np.array(ids)))
    return (guesses, probabilities), dict(input=len(poses), updates=len(update), peak=int(counts.max()),
                                          held=int(np.sum(counts == 0)))


def evaluate_row(r, spacing, nets, tagger, check):
    item = dict(uid=r.uid, scene=r.key[0], route=r.key[1], frames=len(r.poses), sampling={})
    automatic_steps, cuts, _ = automatic(tagger, r.instruction)
    for setting, steps, starts in [('reference', r.steps, r.cuts), ('automatic', automatic_steps, cuts)]:
        series = item[setting] = {}
        frame_ids = np.arange(len(r.poses))
        full, item['sampling']['full'] = predict(nets, spacing, steps, r.poses, check)
        for stride in (1, 2, 3):
            idx = frame_ids[::stride]
            series['full' if stride == 1 else 'same'+str(stride)] = evaluate_predictions(
                r, starts, full, setting == 'reference', idx)
            if stride == 1:
                continue
            key = 'every'+str(stride)
            thin, item['sampling'][key] = predict(nets, spacing, steps, r.poses[idx], check)
            series[key] = evaluate_predictions(r, starts, thin, setting == 'reference', idx)
    return item


def aggregate(rows, setting, draws=5000):
    routes = defaultdict(list)
    fields = list(rows[0][setting]['full']['history'])
    for r in rows:
        routes[r['scene'], r['route']].append(np.array([
            [[r[setting][rate][m][k] for k in fields] for m in METHODS] for rate in RATES]))
    scenes = sorted({s for s, _ in routes})
    sums = np.zeros((len(scenes), len(RATES), len(METHODS), len(fields)))
    sizes = np.zeros(len(scenes))
    for (s, _), block in routes.items():
        i = scenes.index(s)
        sums[i] += np.mean(block, axis=0)
        sizes[i] += 1
    mean = sums.sum(0)/len(routes)
    rng = np.random.default_rng(42).integers(len(scenes), size=(draws, len(scenes)))
    counts = np.column_stack([(rng == j).sum(1) for j in range(len(scenes))])
    sample = np.tensordot(counts, sums, axes=1)/(counts @ sizes)[:, None, None, None]

    def compare(i, j, k, m):
        x, y = RATES.index(i), RATES.index(j)
        a, b = METHODS.index(k), METHODS.index(m)
        difference = mean[x, a]-mean[y, b]
        q = np.quantile(sample[:, x, a]-sample[:, y, b], [.025, .975], axis=0)
        return {label: dict(delta=float(difference[t]), ci95=q[:, t].tolist()) for t, label in enumerate(fields)}

    effect = {s: {m: compare(s, s, m+'_motion', m) for m in MODES} for s in RATES[:3]}
    frequency = {s: {k: compare('every'+s, 'same'+s, k, k) for k in METHODS} for s in ('2', '3')}
    means = {rate: {k: dict(zip(fields, mean[i, j].tolist(), strict=True)) for j, k in enumerate(METHODS)}
             for i, rate in enumerate(RATES)}
    return dict(scenes=len(scenes), routes=len(routes), instructions=len(rows), means=means, effect=effect,
                frequency=frequency, bootstrap=dict(seed=42, draws=draws, unit='scene'))


def evaluate(data, root, stream):
    (train, a), (dev, b) = (read(data, s) for s in ('train', 'dev'))
    cfg = load(root/'temporal/config.json')
    if cfg['train'] != a or cfg['dev'] != b:
        raise ValueError('Data mismatch')
    hyper = train_spacing(train)
    nets, tagger, registered = restore(root)
    version = dict(hyper=hyper, train=a, weights=registered)
    write_once(root/'sampling'/'settings.json', version)
    print('SPACING', hyper, flush=True)
    for key in ('g2', 'g3'):
        rows, identity = read(data, key)
        check_disjoint(train, dev, rows)
        stats = {m: dict(max_error=0., steps=0, choices=0) for m in MODES} if stream else None
        folder = root/'sampling'/('stream' if stream else 'batch')/key
        measures = []
        for i, r in enumerate(rows, 1):
            measures.append(evaluate_row(r, hyper['spacing'], nets, tagger, stats))
            if not i % 25:
                print('CHECK', key, i, len(rows), flush=True)
        scores = {k: aggregate(measures, k) for k in CONDITIONS}
        ref = load(root/'temporal/batch'/key/'summary.json')
        if identity != ref['identity'] or registered != ref['weights']:
            raise ValueError('Changed weights or labels')
        for k, result in scores.items():
            for v, original in (('full', 'full'), ('every2', 'thin')):
                for m in ('history', *MODES):
                    if abs(result['means'][v][m]['correct']-
                           ref['results'][k]['means'][original][m]['correct']) > 1.e-10:
                        raise ValueError('Cannot reproduce unmodified progress score')
            print('SCORES', key, k, {s: [round(result['means'][s][t]['correct'], 5) for t in METHODS]
                                      for s in RATES[:3]}, flush=True)
        usage = {p: {k: int(sum(r['sampling'][p][k] for r in measures)) for k in ('input', 'updates', 'held')}
                 for p in RATES[:3]}
        for name, row in usage.items():
            row['peak'] = max(r['sampling'][name]['peak'] for r in measures)
        write_record(folder/'values.json', measures)
        write_record(folder/'summary.json', dict(results=scores, usage=usage, settings=version, runtime=stats,
                                               identity=identity, values=digest(folder/'values.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'root'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--stream', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(args))
