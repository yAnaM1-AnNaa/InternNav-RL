"""Check whether an S2 handoff correction merely moves the jump to the next tick."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.trajectory_selection import TrajectorySelector
from internnav.model.utils.vln_utils import traj_to_actions
from scripts.eval.exported_actions import HANDOFF
from scripts.eval.moving_replay import (
    STATION_COUNT, _arc, _distance, _paired_comparisons, _prefix_error, _read_recording, _sample, _world_path,
)
from scripts.eval.paired_prefix import _recording_paths
from scripts.eval.run_interactive import write_record

POLICIES = ('center', 'late', 'now')
FIELDS = ('seam_t', 'seam_next', 'seam_last', 'expert_t', 'expert_next', 'seam_mean', 'expert_mean')


def emit(deltas, poses, sources):
    """Simulate the same snapshot stream. Delay the update signal, never the DiT input."""
    controls = [TrajectorySelector.from_settings(dict(adaptive_prefix=HANDOFF[k]), 'cpu')
                for k in ('center', 'handoff', 'handoff')]
    paths = []
    previous = sources[0]
    for frame, pose, source in zip(deltas, poses, sources, strict=True):
        tensor = torch.as_tensor(frame, dtype=torch.float32)
        current, blocks = [], []
        for controller, identifier in zip(controls, (source, previous, source), strict=True):
            command = controller.select(tensor, None, pose, plan_source=identifier)
            if command is None:
                return None
            actions, path = traj_to_actions(command.clone(), return_trajectory=True)
            current.append(path)
            blocks.append(actions[:4])
        if not (blocks[0] == blocks[1] == blocks[2]):
            raise ValueError('Command changed in a matched handoff window')
        paths.append(current)
        previous = source
    return paths


def window(paths, poses, truth, stations):
    """Require common support for every junction and both expert measurements."""
    world = [[_world_path(p, pose) for p in ps] for ps, pose in zip(paths, poses, strict=True)]
    seams = [[_prefix_error(a, b, poses[t], stations) for a, b in zip(world[t-1], paths[t])]
             for t in (1, 2, 3)]
    errors = [[_distance(target, _sample(p, _arc(p), stations)) for p in world[t]]
              for t, target in enumerate(truth, 1)]
    if any(None in row for row in seams + errors):
        return None
    return np.vstack([seams, errors, np.mean(seams, axis=0), np.mean(errors, axis=0)])


def assess(recording):
    sources = recording.plan_sources
    if sources is None or recording.sensor_stride is None:
        raise ValueError('Source identifiers and sensor stride are required')
    counts, valid = Counter(), []
    stations = np.linspace(.5/STATION_COUNT, .5, STATION_COUNT)
    expert = recording.expert_poses[:, :2]
    arc = _arc(expert)
    for t in np.flatnonzero(sources[1:] != sources[:-1]) + 1:
        counts['updates'] += 1
        sl = slice(t-1, t+3)
        indices, poses, ids = recording.indices[sl], recording.poses[sl], sources[sl]
        if len(ids) < 4 or np.any(np.diff(indices) != recording.sensor_stride) or np.any(ids[1:] != ids[1]):
            counts['incomplete'] += 1
            continue
        paths = emit(recording.deltas[sl], poses, ids)
        if paths is None:
            counts['rejected'] += 1
            continue
        edited = [not np.array_equal(paths[tick][arm], paths[tick][0]) for arm, tick in [(1, 2), (2, 1)]]
        for tick, row in enumerate(paths):
            for arm, allowed in ((1, 2), (2, 1)):
                if tick != allowed and not np.array_equal(row[0], row[arm]):
                    raise ValueError('Unexpected edit outside the intervention tick')
        truth = [_sample(expert[i:], arc[i:]-arc[i], stations) for i in indices[1:3]]
        values = window(paths, poses, truth, stations)
        if values is None:
            counts['short'] += 1
            continue
        counts.update(matched=1, late_edits=int(edited[0]), now_edits=int(edited[1]))
        valid.append(values)
    return counts, np.mean(valid, axis=0) if valid else None


def evaluate(directory):
    groups, totals = defaultdict(list), Counter()
    for (scene, _), path in sorted(_recording_paths(directory).items()):
        counts, route = assess(_read_recording(path))
        totals.update(counts)
        if route is not None:
            groups[scene].append(route)
    if not groups:
        raise ValueError('No supported windows')
    result = dict(scenes=len(groups), routes=sum(map(len, groups.values())), counts=dict(totals),
                  unit='metres', seed=42, resamples=5000, summary={})
    scores = np.stack([np.mean(rows, axis=0) for _, rows in sorted(groups.items())])
    rng = np.random.default_rng(result['seed'])
    for i, field in enumerate(FIELDS):
        section = scores[:, i, :]
        result['summary'][field] = dict(means=dict(zip(POLICIES, section.mean(axis=0).tolist())),
                                         paired=_paired_comparisons(section, rng, result['resamples'], POLICIES))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    results = []
    for path in args.recordings:
        results.append(evaluate(path))
        print(path, results[-1]['counts'], flush=True)
    write_record(args.output, dict(groups=results))
