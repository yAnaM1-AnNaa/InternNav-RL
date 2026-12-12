"""Score the actual exported float32 commands and path handoffs of frozen N1 proposals."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.trajectory_selection import TrajectorySelector
from internnav.model.utils.vln_utils import traj_to_actions
from scripts.eval.moving_replay import (
    STATION_COUNT, _arc, _distance, _paired_comparisons, _prefix_error, _read_recording, _sample, _world_path,
)
from scripts.eval.paired_prefix import _recording_paths
from scripts.eval.run_interactive import write_record

VARIANTS = {
    'center': dict(max_blend=0.),
    'limited': dict(bearing_limit_deg=1.),
    'turn': dict(bearing_limit_deg=1., preserve_initial_turn=True),
    'block': dict(bearing_limit_deg=1., preserve_initial_turn=True, preserve_actions=4),
}


def assess(recording):
    controls = [TrajectorySelector.from_settings(dict(adaptive_prefix=cfg), 'cpu') for cfg in VARIANTS.values()]
    prior = [None]*len(controls)
    expert = recording.expert_poses[:, :2]
    arc = _arc(expert)
    stations = np.linspace(.5/STATION_COUNT, .5, STATION_COUNT)
    previous_index = None
    results, skipped = defaultdict(list), Counter()
    totals = Counter()
    for i, proposals, pose in zip(recording.indices, recording.deltas, recording.poses, strict=True):
        if (previous_index is not None and recording.sensor_stride is not None and
                i-previous_index > recording.sensor_stride):
            for control in controls:
                control.reset()
            prior = [None]*len(controls)
        previous_index = i
        totals['frames'] += 1
        deltas = torch.tensor(proposals, device='cpu', dtype=torch.float32)
        chosen = [control.select(deltas, None, pose) for control in controls]
        paths, actions = [], []
        for name, tensor in zip(VARIANTS, chosen):
            if tensor is None:
                skipped[name] += 1
                paths.append(None)
                actions.append(None)
            else:
                commands, path = traj_to_actions(tensor.clone(), return_trajectory=True)
                paths.append(path)
                actions.append(tuple(commands[:4]))
        if all(a is not None for a in actions):
            totals['common'] += 1
            if torch.isfinite(deltas).all():
                raw = tuple(traj_to_actions(deltas.clone())[:4])
                totals['raw_available'] += 1
                totals['filter_or_rounding_differences'] += int(raw != actions[0])
            totals['baseline_empty'] += int(not actions[0])
            for key, k in [('first_change', 1), ('block_change', 4)]:
                changed = [int(a[:k] != actions[0][:k]) for a in actions]
                results[key].append(changed)
                totals.update({f'{name}_{key}': x for name, x in zip(VARIANTS, changed)})
            for name, path in zip(VARIANTS, paths):
                totals[f'{name}_edited'] += int(not np.array_equal(path, paths[0]))
            truth = _sample(expert[i:], arc[i:]-arc[i], stations)
            if truth is not None:
                error = [_distance(truth, _sample(_world_path(p, pose), _arc(p), stations)) for p in paths]
                if all(x is not None for x in error):
                    results['expert_m'].append(error)
            if all(p is not None for p in prior):
                totals['adjacent'] += 1
                gap = [_prefix_error(a, p, pose, stations) for a, p in zip(prior, paths)]
                if all(x is not None for x in gap):
                    results['prefix_m'].append(gap)
        prior = [_world_path(p, pose) for p in paths]
    return dict(counts=dict(totals), rejected={name: skipped[name] for name in VARIANTS},
                n={k: len(v) for k, v in results.items()},
                means={k: np.mean(values, axis=0).tolist() for k, values in results.items()})


def evaluate(directory):
    rows = []
    groups = defaultdict(lambda: defaultdict(list))
    counts, rejected, ns = Counter(), Counter(), Counter()
    for (scene, key), path in sorted(_recording_paths(directory).items()):
        metrics = assess(_read_recording(path))
        rows.append(dict(scene=scene, route=key, **metrics))
        counts.update(metrics['counts'])
        rejected.update(metrics['rejected'])
        ns.update(metrics['n'])
        for name, means in metrics['means'].items():
            groups[name][scene].append(means)
    if not rows:
        raise ValueError('No route files')
    rng = np.random.default_rng(42)
    summary = {}
    for name, entries in groups.items():
        matrix = np.array([np.mean(group, axis=0) for scene, group in sorted(entries.items())])
        summary[name] = dict(n=ns[name], routes=sum(map(len, entries.values())), scenes=len(entries),
                             means=dict(zip(VARIANTS, matrix.mean(axis=0).tolist())),
                             comparisons=_paired_comparisons(matrix, rng, 5000, tuple(VARIANTS)))
    return dict(variants=VARIANTS, summary=summary, counts=dict(counts), rejected=dict(rejected), routes=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for i, path in enumerate(args.recordings):
        report = evaluate(path)
        write_record(args.output / f'{i}.json', report)
        print(path, report['counts'], report['rejected'], flush=True)
        for name, row in report['summary'].items():
            print(name, row['n'], {k: round(v, 6) for k, v in row['means'].items()}, flush=True)
