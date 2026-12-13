"""Keep the recorded poses as ground truth while perturbing only the lateral corrector's inputs."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.command_filter import commands
from internnav.model.utils.lateral_correction import CausalFeatures, LateralCorrector, apply_offsets
from scripts.eval.analyze_executed_motion import check_control
from scripts.eval.moving_replay import _arc, _distance, _prefix_error, _sample, _world_path
from scripts.eval.probe_memory_drift import integrate
from scripts.eval.replay_command_filter import GRIDS, aggregate
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_route_panel import load
from scripts.train.fit_lateral_correction import fit, panel_data

ORIGINAL = 'bd7d6d67d7ad1bdaa84252d6075621978599da2d3a0f77b209d5e854ab6da8d7'
CASES = {'clean': (0,), 'jitter': (-1, 1), 'drift': (-1, 1), 'heavy': (-1, 1), 'late': (0,)}
TRAIN = ('clean', 'jitter', 'drift')
PANELS = ('main', 'replication', 'repeat')


def pose_input(poses, resets, key, case, sign):
    if (poses.shape != (len(resets), 3) or not len(poses) or not resets[0] or not np.isfinite(poses).all()
            or case not in CASES or sign not in CASES[case]):
        raise ValueError('Invalid pose sequence or condition')
    original = np.array(poses, dtype=np.float64)
    result = original.copy()
    if case in ('jitter', 'heavy'):
        ident = 'lateral-noise-v1/'+str(key[0])+'/'+str(key[1])
        rng = np.random.default_rng(int(hashlib.sha256(ident.encode()).hexdigest()[:16], 16))
        scale = sign*(5 if case == 'heavy' else 1)*np.array([.01, .01, math.pi/180])
        result += rng.standard_normal(poses.shape)*scale
    elif case == 'late':
        idx = np.flatnonzero(~np.asarray(resets, dtype=bool))
        result[idx] = original[idx-1]
    elif case == 'drift':
        for block in np.split(np.arange(len(poses)), np.flatnonzero(resets)[1:]):
            result[block] = integrate(original[block], 5*sign)
    return result


def perturb(samples, key, case, sign):
    poses = pose_input(np.stack([obs.pose for obs in samples]), [s.reset for s in samples], key, case, sign)
    state = CausalFeatures()
    result = []
    for pose, obs in zip(poses, samples, strict=True):
        x = state.observe(obs.paths['center'], pose, obs.source, interrupted=obs.reset)
        if case == 'clean' and not np.array_equal(x.vector, obs.features.vector):
            raise ValueError('Changed original feature vector')
        result.append(replace(obs, features=x))
    return poses, result


def fit_robust(root, records):
    archive, folder = root/'motion/filter', root/'motion/uncertainty'
    prior = root/'motion/lateral/dev.json'
    if fingerprint(prior) != ORIGINAL:
        raise ValueError('Unexpected development regression')
    previous = load(prior)['models']['motion']
    data = panel_data(records, archive, 'dev')
    fitted = fit([obs for seq in data.values() for obs in seq], 'motion', .1, 1.)
    if not np.allclose(previous['weights'], fitted['weights'], rtol=0., atol=1.e-11):
        raise ValueError('Failed to reproduce clean model')
    train = []
    for k, sequence in data.items():
        for case in TRAIN:
            for sign in CASES[case]:
                train.extend(perturb(sequence, k, case, sign)[1])
    robust = fit(train, 'motion', .1, 1.)
    write_once(folder/'robust.json', robust)
    info = dict(model=fingerprint(folder/'robust.json'), original=ORIGINAL,
                scenes=sorted({s for s, _ in data}), routes=len(data), n=len(train),
                data=fingerprint(archive/'dev.json'), cases=list(TRAIN))
    write_once(folder/'training.json', info)
    print('FROZEN', info['model'], len(train), flush=True)


def prepare_runs(key, seq, models):
    result = {}
    for case, signs in CASES.items():
        for sign in signs:
            poses, samples = perturb(seq, key, case, sign)
            result[case, sign] = poses, samples, {k: LateralCorrector(m) for k, m in models.items()}
    return result


def average_complete(values, names):
    if any(v is None for series in values.values() for v in series):
        return None
    return [float(np.mean(values[k])) for k in names]


def assess(key, seq, models, names):
    runs = prepare_runs(key, seq, models)
    prior = {}
    possible, counts = Counter(), Counter()
    signals = defaultdict(list)
    squared, absolute = [], []
    for i, obs in enumerate(seq):
        if obs.reset:
            prior.clear()
        counts['frames'] += 1
        expected = commands(obs.paths['center'])
        plans = {('center', 0): obs.paths['center']}
        offsets = {'center': [np.zeros(4)]}
        for (case, sign), (poses, samples, policies) in runs.items():
            f = samples[i].features
            for method, controller in policies.items():
                label = case+'_'+method
                pred = f.vector @ controller.weights
                offsets.setdefault(label, []).append(pred)
                actual = controller.apply(f.path, poses[i], obs.source, interrupted=obs.reset)
                if not np.array_equal(actual, apply_offsets(f, pred)):
                    raise ValueError('Online prediction mismatch')
                check_control(f.path, actual, expected)
                counts['checks'] += 1
                counts['changed_curve_'+label] += int(not np.array_equal(actual, f.path))
                plans[label, sign] = actual
        errors = [np.asarray(offsets[k])[:, obs.valid]-obs.target[obs.valid] for k in names]
        if obs.valid.any():
            squared.extend(np.stack([(e**2).mean(0) for e in errors], axis=1))
            absolute.extend(np.stack([np.abs(e).mean(0) for e in errors], axis=1))
        # Only the scorer sees the original pose and the expert path.
        world = {k: _world_path(path, obs.pose) for k, path in plans.items()}
        for distance, grid in GRIDS.items():
            expert, prefix = defaultdict(list), defaultdict(list)
            for label, plan in plans.items():
                current = world[label]
                sampled = _sample(current, _arc(current), grid)
                expert[label[0]].append(_distance(obs.expert[distance], sampled))
                if prior:
                    prefix[label[0]].append(_prefix_error(prior[label], plan, obs.pose, grid))
            for outcome, series in [('expert', expert), ('prefix', prefix)]:
                if series:
                    name = outcome+distance
                    possible[name] += 1
                    averaged = average_complete(series, names)
                    if averaged is not None:
                        signals[name].append(averaged)
        prior = world
    if squared:
        signals['lateral_mse'] = squared
        signals['lateral_mae'] = absolute
        possible['lateral_mse'] = possible['lateral_mae'] = 4*len(seq)
    return dict(scene=key[0], route=key[1], counts=dict(counts), possible=dict(possible),
                support={k: len(v) for k, v in signals.items()},
                means={k: np.mean(v, axis=0).tolist() for k, v in signals.items()})


def run(root, records, panel):
    folder = root/'motion/uncertainty'
    card = load(folder/'training.json')
    if (card['original'] != ORIGINAL or card['model'] != fingerprint(folder/'robust.json') or
            fingerprint(root/'motion/lateral/dev.json') != ORIGINAL):
        raise ValueError('Unexpected model')
    old = load(root/'motion/lateral/dev.json')['models']['motion']
    models = dict(motion=old, robust=load(folder/'robust.json'))
    data = panel_data(records, root/'motion/filter', panel)
    if set(card['scenes']) & {s for s, _ in data}:
        raise ValueError('Training route overlap')
    names = ['center']+[case+'_'+k for case in CASES for k in models]
    rows = []
    for k, seq in data.items():
        rows.append(assess(k, seq, models, names))
        if len(rows) % 10 == 0:
            print('ROUTES', panel, len(rows), len(data), flush=True)
    res = aggregate(rows, names)
    if res['counts']['checks'] != res['counts']['frames']*sum(map(len, CASES.values()))*len(models):
        raise ValueError('Incorrect number of action checks')
    write_record(folder/(panel+'_rows.json'), rows)
    res.update(names=names, training=card, panel=panel, source=fingerprint(root/'motion/filter'/(panel+'.json')),
               values=fingerprint(folder/(panel+'_rows.json')), bootstrap=dict(seed=42, draws=5000, unit='scene'))
    write_record(folder/(panel+'.json'), res)
    for metric in ('expert50', 'prefix50'):
        s = res['summary'][metric]
        print('SCORED', panel, metric, s['support'], [round(s['means'][m]*1000., 3) for m in names], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--recordings', type=Path, required=True)
    parser.add_argument('--panel', required=True, choices=('fit', *PANELS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.panel == 'fit':
        fit_robust(args.root, args.recordings)
    else:
        run(args.root, args.recordings, args.panel)
