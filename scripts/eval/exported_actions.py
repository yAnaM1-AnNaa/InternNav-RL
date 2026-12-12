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
RESTORATION = {
    'center': VARIANTS['center'],
    'block': VARIANTS['block'],
    'recenter': dict(VARIANTS['block'], cross_track_restore=0.),
    'half': dict(VARIANTS['block'], cross_track_restore=.5),
}
HANDOFF = {
    'center': VARIANTS['center'],
    'recenter': RESTORATION['recenter'],
    'handoff': dict(RESTORATION['recenter'], reuse_gain=0.),
    'weak': dict(RESTORATION['recenter'], max_blend=.13),
    'mixed': dict(RESTORATION['recenter'], reuse_gain=.5),
    'uniform': dict(RESTORATION['recenter'], max_blend=.455),
}


def _strata(previous, pose, sources, index):
    """Post-hoc groups only. Missing observations break the pair, even within one plan."""
    if previous is None:
        return ()
    yaw = (pose[2] - previous[2] + np.pi) % (2*np.pi) - np.pi
    labels = ['turn' if abs(yaw) > np.deg2rad(7.5) else 'straight']
    if sources is not None:
        labels.append('fresh' if sources[index] != sources[index - 1] else 'reused')
    return labels


def assess(recording, variants=VARIANTS, *, stratify=False):
    controls = [TrajectorySelector.from_settings(dict(adaptive_prefix=cfg), 'cpu') for cfg in variants.values()]
    prior = [None]*len(controls)
    expert = recording.expert_poses[:, :2]
    arc = _arc(expert)
    stations = np.linspace(.5/STATION_COUNT, .5, STATION_COUNT)
    previous_index = previous_pose = None
    results, skipped = defaultdict(list), Counter()
    totals = Counter()
    stream = zip(recording.indices, recording.deltas, recording.poses, strict=True)
    for j, (i, proposals, pose) in enumerate(stream):
        if (previous_index is not None and recording.sensor_stride is not None and
                i-previous_index > recording.sensor_stride):
            for control in controls:
                control.reset()
            prior = [None]*len(controls)
            previous_pose = None
        labels = _strata(previous_pose, pose, recording.plan_sources, j) if stratify else ()
        previous_index, previous_pose = i, pose
        totals['frames'] += 1
        deltas = torch.tensor(proposals, device='cpu', dtype=torch.float32)
        source = recording.plan_sources[j] if recording.plan_sources is not None else None
        chosen = [control.select(deltas, None, pose, plan_source=source) for control in controls]
        paths, actions = [], []
        for name, tensor in zip(variants, chosen):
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
                totals.update({f'{name}_{key}': x for name, x in zip(variants, changed)})
            for name, path in zip(variants, paths):
                totals[f'{name}_edited'] += int(not np.array_equal(path, paths[0]))
            truth = _sample(expert[i:], arc[i:]-arc[i], stations)
            if truth is not None:
                error = [_distance(truth, _sample(_world_path(p, pose), _arc(p), stations)) for p in paths]
                if all(x is not None for x in error):
                    results['expert_m'].append(error)
                    for label in labels:
                        results[f'expert_{label}_m'].append(error)
            if all(p is not None for p in prior):
                totals['adjacent'] += 1
                gap = [_prefix_error(a, p, pose, stations) for a, p in zip(prior, paths)]
                if all(x is not None for x in gap):
                    results['prefix_m'].append(gap)
                    for label in labels:
                        results[f'prefix_{label}_m'].append(gap)
        prior = [_world_path(p, pose) for p in paths]
    return dict(counts=dict(totals), rejected={name: skipped[name] for name in variants},
                n={k: len(v) for k, v in results.items()},
                means={k: np.mean(values, axis=0).tolist() for k, values in results.items()})


def evaluate(directory, variants=VARIANTS, *, stratify=False):
    rows = []
    groups = defaultdict(lambda: defaultdict(list))
    counts, rejected, ns = Counter(), Counter(), Counter()
    for (scene, key), path in sorted(_recording_paths(directory).items()):
        metrics = assess(_read_recording(path), variants, stratify=stratify)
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
    # Preserve the original RNG stream for the primary comparisons.
    for name in sorted(groups, key=lambda key: key.count('_') > 1):
        entries = groups[name]
        matrix = np.array([np.mean(group, axis=0) for scene, group in sorted(entries.items())])
        summary[name] = dict(n=ns[name], routes=sum(map(len, entries.values())), scenes=len(entries),
                             means=dict(zip(variants, matrix.mean(axis=0).tolist())),
                             comparisons=_paired_comparisons(matrix, rng, 5000, tuple(variants)))
    return dict(variants=variants, summary=summary, counts=dict(counts), rejected=dict(rejected), routes=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument('--restoration', action='store_true', help='Compare residual lateral offsets')
    experiment.add_argument('--handoff', action='store_true', help='Compare conditional and uniform gains')
    args = parser.parse_args()
    variants = HANDOFF if args.handoff else RESTORATION if args.restoration else VARIANTS
    for i, path in enumerate(args.recordings):
        report = evaluate(path, variants, stratify=args.handoff or args.restoration)
        write_record(args.output / f'{i}.json', report)
        print(path, report['counts'], report['rejected'], flush=True)
        for name, row in report['summary'].items():
            print(name, row['n'], {k: round(v, 6) for k, v in row['means'].items()}, flush=True)
