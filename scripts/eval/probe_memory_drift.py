"""Score causal keyframe retrieval with biased odometry, keeping the scorer's poses clean."""
import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from internnav.model.utils.visual_history import VisualHistory
from scripts.eval.moving_replay import _paired_comparisons
from scripts.eval.run_interactive import write_record

LABELS = ('bounded', 'exact', 'drift2', 'drift5', 'appearance')
BIASES = (0, -2, 2, -5, 5, None)


def integrate(poses, degrees_per_metre):
    """Integrate each translation using only the heading bias accumulated before that step."""
    if not len(poses) or poses.shape != (len(poses), 3) or not np.isfinite(poses).all():
        raise ValueError('Expected finite XY and yaw observations')
    if degrees_per_metre == 0:
        return poses
    if degrees_per_metre is None:
        return [None] * len(poses)
    steps = np.diff(poses[:, :2].astype(float), axis=0)
    bias = math.radians(degrees_per_metre) * np.r_[0., np.linalg.norm(steps, axis=1).cumsum()]
    c, s = np.cos(bias[:-1]), np.sin(bias[:-1])
    x, y = steps.T
    measured = poses.astype(float, copy=True)
    measured[1:, :2] = poses[0, :2] + np.column_stack([x*c - y*s, x*s + y*c]).cumsum(axis=0)
    measured[:, 2] += bias
    return measured


def distances(true_poses, images, selected):
    """For each past observation, give coverage and the closest grayscale error."""
    xy = np.linalg.norm(true_poses[:, None, :2] - true_poses[selected][None, :, :2], axis=-1)
    yaw = np.abs((true_poses[:, None, 2] - true_poses[selected][None, :, 2] + math.pi) % math.tau - math.pi)
    hit = ((xy <= 1.) & (yaw <= math.pi/4)).any(axis=1)
    diff = np.abs(images[:, None, :] - images[selected][None, :, :]).mean(axis=-1).min(axis=1)
    return np.column_stack([hit, diff])


def retrieve(pixels, poses, stride=6):
    if len(pixels) != len(poses) or stride < 1:
        raise ValueError('Expected synchronized frames and poses')
    with patch.dict(os.environ, INTERNVL_VISUAL_HISTORY_MODE='bounded'):
        histories = {'bounded': VisualHistory()}
    with patch.dict(os.environ, INTERNVL_VISUAL_HISTORY_MODE='coverage_start'):
        histories.update({k: VisualHistory() for k in BIASES})
    recorded = {k: integrate(poses, k) for k in BIASES}
    thumbs, traces = [], defaultdict(list)
    for t, rgb in enumerate(pixels):
        image = Image.fromarray(rgb).resize((384, 384))
        sampled = t >= 32 and (t == len(pixels)-1 or t % stride == 0)
        if sampled:
            previous = np.asarray(thumbs)
        scores = {}
        for key, history in histories.items():
            frame = history.capture(image, pose=poses[t] if key == 'bounded' else recorded[key][t])
            if key != 'bounded' and len(history.landmarks.views) > 24:
                raise ValueError('History overflow')
            if sampled:
                ids = [v.history_index for v in history.select(frame, 5)]
                if (len(ids) != 5 or sorted(set(ids)) != ids or ids[-1] >= t
                        or (key != 'bounded' and ids[0] != 0)):
                    raise ValueError('Expected five distinct historical frames')
                scores[key] = distances(poses[:t], previous, ids)
        if sampled:
            # Treat the two opposite drifts as repeated measures of this same route.
            stack = np.stack([scores['bounded'], scores[0], (scores[-2]+scores[2])*.5,
                              (scores[-5]+scores[5])*.5, scores[None]])
            for age in (1, 64):
                if t >= age:
                    coverage, l1 = stack[:, :t-age+1].mean(axis=1).T
                    traces[f'age{age}/nominal'].append(coverage)
                    traces[f'age{age}/l1'].append(l1)
        thumbs.append(np.asarray(image.convert('L').resize((16, 12)), dtype=np.float32).ravel()/255.)
    return {k: dict(count=len(v), means=np.mean(v, axis=0).tolist()) for k, v in traces.items()}


def aggregate(routes):
    groups = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)
    for row in routes:
        for k, record in row['metrics'].items():
            groups[k][row['scene']].append(record['means'])
            counts[k] += record['count']
    result = {}
    for key, scenes in sorted(groups.items()):
        values = np.stack([np.mean(items, axis=0) for _, items in sorted(scenes.items())])
        paired = _paired_comparisons(values, np.random.default_rng(42), 5000, LABELS)
        result[key] = dict(probes=counts[key], routes=sum(map(len, scenes.values())), scenes=len(scenes),
                           means=dict(zip(LABELS, values.mean(axis=0).tolist())), paired=paired)
    return result


def run(episodes, root):
    keys = set()
    for line in episodes.read_text(encoding='utf8').splitlines():
        item = json.loads(line)
        keys.add((item['scene_id'], str(item['route_id'])))
    if not keys:
        raise ValueError('Missing episode list')
    rows = []
    for scene, route in sorted(keys):
        if not scene.isalnum() or not route.isdecimal():
            raise ValueError('Invalid route key')
        folder = root/scene/route
        rgb = np.load(folder/'rgb.npy', mmap_mode='r', allow_pickle=False)
        with np.load(folder/'state.npz', allow_pickle=False) as state:
            metrics = retrieve(rgb, state['poses'])
        rows.append(dict(scene=scene, route=route, frames=len(rgb), metrics=metrics))
        if len(rows) % 25 == 0:
            print('PROBED', len(rows), len(keys), flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', required=True, type=Path, nargs='+')
    parser.add_argument('--routes', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    summary = []
    for i, episodes in enumerate(args.episodes):
        observations = run(episodes, args.routes)
        write_record(args.output / f'{i}.json', dict(routes=observations))
        summary.append(aggregate(observations))
    write_record(args.output / 'summary.json', dict(groups=summary, seed=42, resamples=5000))
    print('DONE', len(summary))
