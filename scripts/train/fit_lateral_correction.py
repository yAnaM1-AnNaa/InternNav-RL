"""Scene-held-out ridge regression for lateral corrections of N1 plans, evaluated after action checks."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.command_filter import commands
from internnav.model.utils.lateral_correction import (CausalFeatures, Features, LateralCorrector,
                                                      STATIONS, WIDTH, apply_offsets)
from internnav.model.utils.trajectory_selection import TrajectorySelector, _rotation
from internnav.model.utils.vln_utils import traj_to_actions
from scripts.eval.exported_actions import HANDOFF
from scripts.eval.moving_replay import (_arc, _distance, _prefix_error, _read_recording,
                                        _sample, _world_path)
from scripts.eval.paired_prefix import _recording_paths
from scripts.eval.replay_command_filter import GRIDS, PANELS, aggregate
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_route_panel import load

BASES = ('center', 'recenter', 'handoff')
SEARCH = {f'{f}_{r:g}_{c:g}': (f, r, c) for f, r, c in product(WIDTH, (.01, .1), (0., .25, 1.))}


@dataclass(frozen=True)
class Observation:
    features: Features
    pose: np.ndarray
    source: int
    reset: bool
    paths: dict
    expert: dict
    target: np.ndarray
    valid: np.ndarray


def prepare(recording):
    selectors = {name: TrajectorySelector.from_settings(dict(adaptive_prefix=HANDOFF[name]), 'cpu')
                 for name in BASES}
    if recording.sensor_stride is None or recording.plan_sources is None:
        raise ValueError('Missing sensor stride or plan timestamps')
    context = CausalFeatures()
    expert = recording.expert_poses[:, :2]
    arc = _arc(expert)
    observations = []
    for j, i in enumerate(recording.indices):
        restart = j == 0 or i-recording.indices[j-1] > recording.sensor_stride
        if restart:
            for selector in selectors.values():
                selector.reset()
        pose = recording.poses[j]
        source = int(recording.plan_sources[j])
        samples = torch.tensor(recording.deltas[j], device='cpu', dtype=torch.float32)
        paths = {}
        for name, selector in selectors.items():
            result = selector.select(samples, None, pose, plan_source=source)
            if result is None:
                raise ValueError('Unexpected rejection in an archived recording')
            codes, paths[name] = traj_to_actions(result.clone(), return_trajectory=True)
            if commands(paths[name]) != codes[:4]:
                raise ValueError('Inconsistent command conversion')
        frame = context.observe(paths['center'], pose, source, interrupted=restart)
        # Future positions only enter the labels / the evaluation references below.
        future = arc[i:]-arc[i]
        local = (expert[i:]-pose[:2]) @ _rotation(pose[2])
        points = np.column_stack([np.interp(STATIONS, future, axis) for axis in local.T])
        target = frame.target(points)
        valid = (future[-1] >= STATIONS) & (frame.arc[-1] >= STATIONS)
        valid &= np.linalg.norm(frame.points, axis=1) > 1.e-6
        truth = {tag: _sample(expert[i:], future, grid) for tag, grid in GRIDS.items()}
        observations.append(Observation(frame, pose, source, restart, paths, truth, target, valid))
    return observations


def panel_data(records, archive, name):
    folder, n_routes, n_frames, _ = PANELS[name]
    saved = load(archive/(name+'.json'))
    ref = {(r['scene'], r['route']): r['sha256'] for r in saved['routes']}
    paths = _recording_paths(records/folder/'prefill')
    if len(paths) != n_routes or set(ref) != set(paths):
        raise ValueError('Unexpected recording group')
    data = {}
    for key, path in paths.items():
        if ref[key] != fingerprint(path):
            raise ValueError('Different recording')
        data[key] = prepare(_read_recording(path))
    if sum(map(len, data.values())) != n_frames:
        raise ValueError('Different frame count')
    return data


def fit(samples, features, ridge, consistency):
    """Solve four independent normalized, zero-intercept least-squares problems."""
    width = WIDTH[features]
    raw = np.array([o.features.vector[:width] for o in samples])
    coef = np.zeros((width, 4))
    support = []
    for k in range(4):
        valid = np.array([s.valid[k] for s in samples])
        if valid.sum() < width:
            raise ValueError('Insufficient training observations')
        x = raw[valid]
        scale = np.sqrt(np.mean(x*x, 0))
        scale[scale < 1.e-7] = 1.
        x = x/scale
        y = np.array([s.target[k] for s in samples])[valid]
        previous = np.array([s.features.prior[k] for s in samples])[valid]
        w = consistency*np.array([s.features.overlap[k] for s in samples])[valid]
        a = x.T @ ((1.+w[:, None])*x) + ridge*len(x)*np.eye(width)
        b = x.T @ (y + w*previous)
        coef[:, k] = np.linalg.solve(a, b)/scale
        support.append(int(valid.sum()))
    return dict(features=features, ridge=ridge, consistency=consistency,
                weights=coef.tolist(), samples=support)


def assess(samples, models, *, verify=False):
    weights = {k: np.asarray(m['weights']) for k, m in models.items()}
    online = {k: LateralCorrector(m) for k, m in models.items()} if verify else {}
    names = [*BASES, *models]
    prior = {}
    totals, possible = Counter(), Counter()
    metrics = defaultdict(list)
    loss = defaultdict(list)
    for obs in samples:
        if obs.reset:
            prior = {}
        f = obs.features
        plans = dict(obs.paths)
        estimates = {'center': np.zeros(4)}
        for name, matrix in weights.items():
            estimates[name] = f.vector[:len(matrix)] @ matrix
            plans[name] = apply_offsets(f, estimates[name])
            if verify:
                actual = online[name].apply(f.path, obs.pose, obs.source, interrupted=obs.reset)
                if not np.array_equal(actual, plans[name]):
                    raise ValueError('Deployment parity failed')
        for name, prediction in estimates.items():
            loss[name].extend((prediction-obs.target)[obs.valid].tolist())
        expected = commands(f.path)
        totals['frames'] += 1
        totals['empty'] += int(not expected)
        worlds = {}
        for name, path in plans.items():
            if commands(path) != expected:
                raise ValueError(f'Executed commands would change in {name}')
            counts = not np.array_equal(path, f.path)
            totals['edited_'+name] += int(counts)
            worlds[name] = _world_path(path, obs.pose)
        for tag, grid in GRIDS.items():
            possible['expert'+tag] += 1
            errors = [_distance(obs.expert[tag], _sample(worlds[k], _arc(worlds[k]), grid)) for k in names]
            if all(x is not None for x in errors):
                metrics['expert'+tag].append(errors)
            if prior:
                possible['prefix'+tag] += 1
                gaps = [_prefix_error(prior[k], plans[k], obs.pose, grid) for k in names]
                if all(x is not None for x in gaps):
                    metrics['prefix'+tag].append(gaps)
        prior = worlds
    return dict(counts=dict(totals), possible=dict(possible), support={k: len(v) for k, v in metrics.items()},
                means={k: np.mean(v, 0).tolist() for k, v in metrics.items() if v},
                loss={k: dict(n=len(e), sse=float(np.sum(np.square(e))), sae=float(np.sum(np.abs(e))))
                      for k, e in loss.items()})


def reduce_rows(rows, names):
    result = aggregate(rows, names)
    losses = {}
    for name in rows[0]['loss']:
        stats = Counter()
        for row in rows:
            stats.update(row['loss'][name])
        n = stats['n']
        losses[name] = dict(n=n, mse_m2=stats['sse']/n, mae_m=stats['sae']/n)
    return dict(result, losses=losses, names=names, routes=rows)


def criterion(summary, name):
    scores = {k: row['means'][name] for k, row in summary.items()}
    return scores['expert50'] + .5*scores['expert100'] + .5*scores['prefix50'] + .25*scores['prefix100']


def held_scene_training(data):
    scenes = sorted({s for s, _ in data})
    if len(scenes) != 4:
        raise ValueError('Expected four development scenes')
    folds, rows = {}, []
    for scene in scenes:
        train = [obs for (s, _), seq in data.items() if s != scene for obs in seq]
        models = {label: fit(train, *args) for label, args in SEARCH.items()}
        folds[scene] = dict(train_scenes=[s for s in scenes if s != scene], models=models)
        for (s, route), observations in data.items():
            if s == scene:
                rows.append(dict(scene=s, route=route, **assess(observations, models)))
    report = reduce_rows(rows, [*BASES, *SEARCH])
    scores = {k: criterion(report['summary'], k) for k in SEARCH}
    chosen = {name: min((k for k in SEARCH if SEARCH[k][0] == name), key=lambda k: (scores[k], k))
              for name in WIDTH}
    train = [obs for seq in data.values() for obs in seq]
    weights = {name: fit(train, *SEARCH[key]) for name, key in chosen.items()}
    return dict(report, scores=scores, folds=folds, chosen=chosen, models=weights)


def main(records, archive, output, panel):
    data = panel_data(records, archive, panel)
    if panel == 'dev':
        result = held_scene_training(data)
        chosen = result['chosen']
    else:
        trained = load(output/'dev.json')
        if {s for s, _ in data} & set(trained['folds']):
            raise ValueError('Training and evaluation scenes overlap')
        models = trained['models']
        rows = [dict(scene=s, route=r, **assess(seq, models, verify=True)) for (s, r), seq in data.items()]
        result = reduce_rows(rows, [*BASES, *models])
        result['dev_sha256'] = fingerprint(output/'dev.json')
        chosen = {k: k for k in models}
    result.update(panel=panel, source_sha256=fingerprint(archive/(panel+'.json')),
                  bootstrap=dict(seed=42, draws=5000, unit='scene'))
    write_record(output/(panel+'.json'), result)
    print(panel, result['counts']['frames'], chosen)
    for k, block in sorted(result['summary'].items()):
        print(k, block['support'], [round(1000*block['means'][m], 3) for m in [*BASES, *chosen.values()]])
    for name in ['center', *chosen.values()]:
        print('lateral', name, result['losses'][name])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('recordings', 'archive', 'output'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--panel', choices=PANELS, required=True)
    options = parser.parse_args()
    torch.set_num_threads(1)
    main(options.recordings, options.archive, options.output, options.panel)
