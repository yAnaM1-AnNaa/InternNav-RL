"""Fit the action-preserving filter on development recordings and evaluate disjoint scene groups."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.command_filter import CommandPreservingFilter, FilterConfig, commands
from internnav.model.utils.trajectory_selection import TrajectorySelector
from internnav.model.utils.vln_utils import traj_to_actions
from scripts.eval.exported_actions import HANDOFF
from scripts.eval.moving_replay import (_arc, _distance, _paired_comparisons, _prefix_error,
                                        _read_recording, _sample, _world_path)
from scripts.eval.paired_prefix import _recording_paths
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_route_panel import load

CANDIDATES = {f'g{int(g*100)}_u{int(u*100)}_r{int(r*100)}': FilterConfig(g, u, r)
              for g, u, r in product((.35, .75), (0., .5), (0., .25))}
PANELS = {
    'dev': ('d_shared', 12, 793, 42), 'main': ('t4s', 42, 3594, 42),
    'replication': ('independent/t4s', 30, 2569, 314), 'repeat': ('seed314/t4s', 42, 3594, 314),
}
GRIDS = {'50': np.linspace(.05, .5, 10), '100': np.linspace(.1, 1., 10)}


def select(summary, counts):
    """Use only scene averages from the 12 development routes."""
    def mean(key, policy):
        return summary[key]['means'][policy]

    def key(name):
        return (mean('prefix50', name), mean('prefix100', name), mean('expert50', name), name)

    valid = [name for name in CANDIDATES if counts['changed_'+name] == 0]
    accepted = [name for name in valid if all(mean('expert'+tag, name) <= mean('expert'+tag, 'center')+margin
                                             for tag, margin in [('50', .0005), ('100', .001)])]
    if not valid:
        raise ValueError('No action-preserving method')
    winner = min(accepted, key=key) if accepted else min(valid, key=lambda n: (mean('expert50', n), n))
    return dict(name=winner, config=asdict(CANDIDATES[winner]), passed=bool(accepted), accepted=accepted)


def compare(recording, candidates):
    if recording.plan_sources is None or recording.sensor_stride is None:
        raise ValueError('Missing plan source or sensor stride')
    selectors = [TrajectorySelector.from_settings(dict(adaptive_prefix=HANDOFF[k]), 'cpu')
                 for k in ('center', 'handoff')]
    filters = [CommandPreservingFilter(c) for c in candidates.values()]
    names = ['center', 'handoff', *candidates]
    previous = None
    last = None
    expert = recording.expert_poses[:, :2]
    arc = _arc(expert)
    totals = Counter()
    values, possible = defaultdict(list), Counter()

    def store(key, row):
        possible[key] += 1
        if all(v is not None and np.isfinite(v) for v in row):
            values[key].append(row)

    for j, i in enumerate(recording.indices):
        pose = recording.poses[j]
        source = recording.plan_sources[j]
        if last is not None and i-last > recording.sensor_stride:
            for c in selectors + filters:
                c.reset()
            previous = None
        last = i
        samples = torch.tensor(recording.deltas[j], device='cpu', dtype=torch.float32)
        plans = [s.select(samples, None, pose, plan_source=source) for s in selectors]
        totals['frames'] += 1
        if any(p is None for p in plans):
            raise ValueError('Unexpected rejection in previously verified recordings')
        emitted = [traj_to_actions(p, return_trajectory=True) for p in plans]
        paths = [p for block, p in emitted]
        paths.extend(c.apply(paths[0], pose, source) for c in filters)
        base = emitted[0][0][:4]
        if any(commands(p) != block[:4] for block, p in emitted):
            raise ValueError('Controller did not reproduce the emitted actions')
        totals['empty'] += int(not base)
        for name, path in zip(names, paths, strict=True):
            totals['changed_'+name] += int(commands(path) != base)
            totals['edited_'+name] += int(not np.array_equal(path, paths[0]))
        worlds = [_world_path(p, pose) for p in paths]
        for tag, grid in GRIDS.items():
            target = _sample(expert[i:], arc[i:]-arc[i], grid)
            store('expert'+tag, [_distance(target, _sample(w, _arc(w), grid)) for w in worlds])
            if previous is not None:
                store('prefix'+tag, [_prefix_error(old, new, pose, grid)
                                     for old, new in zip(previous, paths, strict=True)])
        previous = worlds
    return dict(counts=dict(totals), possible=dict(possible), support={k: len(v) for k, v in values.items()},
                means={k: np.mean(v, 0).tolist() for k, v in values.items() if v})


def aggregate(rows, names):
    counts, support, possible = Counter(), Counter(), Counter()
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        counts.update(row['counts'])
        support.update(row['support'])
        possible.update(row['possible'])
        for k, average in row['means'].items():
            groups[k][row['scene']].append(average)
    stats = {}
    for k, by_scene in groups.items():
        matrix = np.array([np.mean(by_scene[s], 0) for s in sorted(by_scene)])
        stats[k] = dict(support=support[k], possible=possible[k], routes=sum(map(len, by_scene.values())),
                        scenes=len(by_scene), means=dict(zip(names, matrix.mean(0).tolist(), strict=True)),
                        comparisons=_paired_comparisons(matrix, np.random.default_rng(42), 5000, tuple(names)))
    return dict(counts=dict(counts), summary=stats)


def evaluate(root, output, panel):
    choice = None
    candidates = CANDIDATES
    dev = set()
    if panel != 'dev':
        report = load(output/'dev.json')
        choice = select(report['summary'], report['counts'])
        if choice != report['selection']:
            raise ValueError('Development selection changed')
        candidates = {'filtered': FilterConfig(**choice['config'])}
        dev = {r['scene'] for r in report['routes']}
    folder, expected_routes, expected_frames, seed = PANELS[panel]
    files = _recording_paths(root/folder/'prefill')
    if len(files) != expected_routes or dev & {s for s, _ in files}:
        raise ValueError('Wrong route group or shared development scene')
    rows = []
    for (scene, route), path in sorted(files.items()):
        with np.load(path, allow_pickle=False) as z:
            if int(z['seed'].item()) != seed:
                raise ValueError('Unexpected proposal seed')
        row = compare(_read_recording(path), candidates)
        rows.append(dict(scene=scene, route=route, sha256=fingerprint(path), **row))
    names = ['center', 'handoff', *candidates]
    report = aggregate(rows, names)
    if report['counts']['frames'] != expected_frames:
        raise ValueError('Incomplete recordings')
    if panel == 'dev':
        choice = select(report['summary'], report['counts'])
    if any(report['counts']['changed_'+name] for name in candidates):
        raise ValueError('Action-preservation constraint violated')
    report.update(variants={k: asdict(v) for k, v in candidates.items()}, names=names, selection=choice,
                  panel=panel, seed=seed, routes=rows, bootstrap=dict(seed=42, draws=5000, unit='scene'))
    if panel != 'dev':
        report['dev_sha256'] = fingerprint(output/'dev.json')
    write_record(output/(panel+'.json'), report)
    print(panel, expected_frames, choice['name'], 'passes', choice['passed'])
    for key, group in sorted(report['summary'].items()):
        print(key, group['support'], [round(v*1000, 3) for v in group['means'].values()])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--panel', required=True, choices=PANELS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.recordings, args.output, args.panel)
