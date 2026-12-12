"""Common-support prefix, near-turn and actuator diagnostics for one fixed proposal stream."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from internnav.model.utils.adaptive_prefix import AdaptivePrefixConfig, initial_turn_ticks
from internnav.model.utils.trajectory_selection import TrajectorySelector
from scripts.eval.compare_prefix import _plans
from scripts.eval.moving_replay import (
    STATION_COUNT, _arc, _distance, _paired_comparisons, _prefix_error, _read_recording, _sample, _world_path,
)
from scripts.eval.paired_prefix import _recording_paths


CONFIGS = {
    'adaptive': AdaptivePrefixConfig(),
    'limited': AdaptivePrefixConfig(bearing_limit_deg=1.),
    'lock': AdaptivePrefixConfig(bearing_limit_deg=0., bearing_mode='rotate'),
    'turn': AdaptivePrefixConfig(preserve_initial_turn=True),
    'limited_turn': AdaptivePrefixConfig(preserve_initial_turn=True, bearing_limit_deg=1.),
}
METHODS = ('raw', 'temporal', *CONFIGS)


def bearing(points, origin, yaw=0.):
    if points is None:
        return None
    vector = points[-1]-origin
    if np.linalg.norm(vector) <= 1e-6:
        return None
    return math.remainder(math.atan2(vector[1], vector[0])-yaw, 2*math.pi)


def joint_plans(recording):
    settings = TrajectorySelector.from_settings({'continuity': {}}, 'cpu')
    resets = np.zeros(len(recording.indices), dtype=bool)
    if recording.sensor_stride is not None:
        resets[1:] = np.diff(recording.indices) > recording.sensor_stride
    streams = [_plans(recording.deltas, recording.poses, resets, settings, config) for config in CONFIGS.values()]
    for index, plans in enumerate(zip(*streams, strict=True)):
        yield resets[index], (plans[0]['default_mean'], plans[0]['temporal_mean'],
                              *(p['adaptive_prefix'] for p in plans))


def route_metrics(recording, horizons):
    stations = {h: np.linspace(h/STATION_COUNT, h, STATION_COUNT) for h in horizons}
    expert = recording.expert_poses[:, :2]
    arc = _arc(expert)
    previous = (None,)*len(METHODS)
    values = defaultdict(list)
    available = defaultdict(int)

    def store(key, row):
        available[key] += 1
        if all(v is not None for v in row):
            values[key].append(row)

    for (reset, paths), i, pose in zip(joint_plans(recording), recording.indices, recording.poses, strict=True):
        if reset:
            previous = (None,)*len(METHODS)
        turns = [initial_turn_ticks(path) for path in paths]
        store('first_turn_change', [t != turns[0] if t is not None else None for t in turns])
        if all(p is not None for p in paths):
            store('first_turn_support_change', [(t is None) != (turns[0] is None) for t in turns])
        worlds = tuple(_world_path(p, pose) for p in paths)
        arcs = [_arc(p) if p is not None else None for p in worlds]
        for h, grid in stations.items():
            if any(p is not None for p in previous):
                diffs = [_prefix_error(old, curr, pose, grid) for old, curr in zip(previous, paths)]
                store(f'{h:g}/prefix_m', diffs)
            truth = _sample(expert[i:], arc[i:]-arc[i], grid)
            if truth is None:
                continue
            estimates = [_sample(path, length, grid) if path is not None else None for path, length in zip(worlds, arcs)]
            store(f'{h:g}/expert_m', [_distance(truth, p) for p in estimates])
            angle = bearing(truth, expert[i], pose[2])
            if angle is None or abs(angle) < math.radians(20)-1e-10:
                continue
            angles = [bearing(p, pose[:2], pose[2]) for p in estimates]
            store(f'{h:g}/turn_deg', [abs(math.degrees(math.remainder(v-angle, math.tau)))
                                      if v is not None else None for v in angles])
        previous = worlds
    return {k: dict(eligible=n, matched=len(values[k]),
                    means=np.mean(values[k], axis=0).tolist() if values[k] else None) for k, n in available.items()}


def evaluate(directory, *, horizons=(.25, .5, .75, 1.), draws=2000, seed=42):
    if not horizons or any(not 0 < h < math.inf for h in horizons) or len(set(horizons)) != len(horizons):
        raise ValueError('Expected unique finite positive horizons')
    routes = []
    by_metric = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(lambda: [0, 0])
    for (scene, route), path in sorted(_recording_paths(directory).items()):
        result = route_metrics(_read_recording(path), horizons)
        routes.append(dict(scene=scene, route=route, results=result))
        for metric, row in result.items():
            counts[metric][0] += row['eligible']
            counts[metric][1] += row['matched']
            if row['matched']:
                by_metric[metric][scene].append(row['means'])
    rng = np.random.default_rng(seed)
    summary = {}
    for metric, grouped in by_metric.items():
        averages = np.array([np.mean(v, axis=0) for v in grouped.values()])
        summary[metric] = dict(eligible=counts[metric][0], matched=counts[metric][1],
                               scenes=len(grouped), routes=sum(map(len, grouped.values())),
                               means=dict(zip(METHODS, averages.mean(axis=0).tolist())),
                               comparisons=_paired_comparisons(averages, rng, draws, METHODS))
    return dict(methods=METHODS, seed=seed, bootstrap_scenes=draws, routes=routes, summary=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.recordings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False)+'\n', encoding='utf8')
    for name, item in result['summary'].items():
        print(name, item['matched'], [round(v, 5) for v in item['means'].values()])
