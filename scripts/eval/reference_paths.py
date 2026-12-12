"""Score completed R2R rollouts against independent dense VLN-CE paths.

The evaluator imports this only while summarizing existing action logs. Neither the
policy nor the simulator consumes the preprocessed reference locations.
"""
import gzip
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from scripts.eval.interactive_vln import route_episodes


def points(values):
    path = np.asarray(values, dtype=np.float64)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 1 or not np.isfinite(path).all():
        raise ValueError('Expected a nonempty finite sequence of 3D locations')
    return path


def ndtw(positions, reference, radius=3.):
    """Exact DTW with Euclidean costs. Rotations and repeated stationary poses add no points."""
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('Expected a positive success distance')
    track, target = points(positions), points(reference)
    keep = np.r_[True, np.any(track[1:] != track[:-1], axis=1)]
    previous = [0.] + [math.inf] * len(target)
    for position in track[keep]:
        current = [math.inf]
        for j, cost in enumerate(np.linalg.norm(target - position, axis=1)):
            current.append(float(cost) + min(current[-1], previous[j], previous[j+1]))
        previous = current
    return math.exp(-previous[-1] / (len(target) * radius))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(task):
    # Persisted records use lists. In-memory episodes have tuples in these fields.
    return {**task, 'start': list(task['start']), 'goal': list(task['goal'])}


class ReferencePaths:
    """Bind a rollout manifest and every episode to one verified preprocessed split."""
    def __init__(self, episodes, reference_dir):
        episodes = Path(episodes)
        reference_dir = Path(reference_dir)
        if not episodes.name.endswith('.json.gz'):
            raise ValueError('Specify the original split file (e.g. val_unseen.json.gz)')
        split = episodes.name[:-8]
        processed = reference_dir / episodes.name
        locations = reference_dir / (split + '_gt.json.gz')
        if processed.resolve() == episodes.resolve():
            raise ValueError('Supply separate original and preprocessed sources')
        self.meta = dict(manifest=sha256(episodes), preprocessed=sha256(processed),
                         ground_truth=sha256(locations), split=split, distance='euclidean_3d',
                         matching='exact_dtw_no_repeated_agent_locations')
        def by_id(path):
            tasks = {}
            for task in route_episodes(path):
                if task.key in tasks:
                    raise ValueError('Ground truth requires unique episode IDs across scenes')
                tasks[task.key] = task
            return tasks

        self.tasks = by_id(episodes)
        other = by_id(processed)
        with gzip.open(locations, 'rt', encoding='utf8') as stream:
            dense = json.load(stream)
        if not self.tasks or self.tasks != other or self.tasks.keys() != dense.keys():
            raise ValueError('Inconsistent reference task IDs, poses, instructions or destinations')
        self.paths = {}
        for key, task in self.tasks.items():
            path = points(dense[key]['locations'])
            if (not np.array_equal(path[0], task.start) or math.dist(path[-1], task.goal) > .5 or
                    np.any(np.all(path[1:] == path[:-1], axis=1))):
                raise ValueError(f'Dense reference does not match {task.uid}')
            self.paths[task.uid] = path
        self.meta['episodes'] = len(self.paths)

    def score(self, record):
        task = record['task']
        matched = self.tasks.get(task['key'])
        if (record['config']['manifest'] != self.meta['manifest'] or not matched
                or record['uid'] != matched.uid or canonical(task) != canonical(asdict(matched))
                or not np.allclose(record['positions'][0], matched.start, rtol=0, atol=1e-5)):
            raise ValueError('Reference path does not match recorded rollout')
        value = ndtw(record['positions'], self.paths[matched.uid], matched.radius)
        return dict(ndtw=value, sdtw=float(record['stats']['success']) * value)


def reference_arguments(parser):
    parser.add_argument('--episodes', type=Path, help='Original R2R split used in the logged run')
    parser.add_argument('--reference-dir', type=Path,
                        help='Separate VLN-CE v1-3 preprocessed directory with split and split_gt JSON.gz')


def references(args):
    if bool(args.episodes) != bool(args.reference_dir):
        raise ValueError('Supply both --episodes and --reference-dir for nDTW')
    return ReferencePaths(args.episodes, args.reference_dir) if args.reference_dir else None
