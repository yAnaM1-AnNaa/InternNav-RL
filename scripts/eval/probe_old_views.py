"""Test recall of distant observations without task boundaries, model answers or future frames."""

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
from scripts.eval.run_interactive import write_record


def retrieve(pixels, poses, *, stride=6, candidate='coverage'):
    """All conditions see the same images and odometry, with either zero anchors or one at t=0."""
    if len(pixels) != len(poses) or poses.shape[1:] != (3,) or not np.isfinite(poses).all() or stride < 1:
        raise ValueError('Need matching RGB and 2D odometry')
    banks = {}
    for anchor in (False, True):
        for mode in ('bounded', candidate):
            with patch.dict(os.environ, INTERNVL_VISUAL_HISTORY_MODE=mode):
                banks[mode, anchor] = VisualHistory()
    thumbnails = []
    outputs = []
    for index, (rgb, pose) in enumerate(zip(pixels, poses)):
        image = Image.fromarray(rgb).resize((384, 384))
        sampled = index >= 32 and (index == len(pixels)-1 or index % stride == 0)
        row = {'index': index}
        for (mode, anchor), bank in banks.items():
            frame = bank.capture(image, pose=pose)
            if anchor and index == 0:
                bank.set_anchor(frame)
            if not sampled:
                continue
            ids = [v.history_index for v in bank.select(frame, 5)]
            if (len(ids) != 5 or sorted(set(ids)) != ids or ids[-1] >= index or
                    (anchor and ids[0] != 0)):
                raise ValueError('Invalid image selection')
            tag = mode + ('_anchor' if anchor else '')
            previous = poses[:index]
            dist = np.linalg.norm(previous[:, None, :2] - poses[ids][None, :, :2], axis=-1)
            yaw = np.abs((previous[:, None, 2]-poses[ids][None, :, 2]+math.pi) % math.tau - math.pi)
            thumbs = np.asarray(thumbnails)
            l1 = np.abs(thumbs[:, None] - thumbs[ids][None]).mean(axis=-1).min(axis=1)
            scores = {'l1': l1}
            for name, radius, angle in [('strict', .5, 25), ('nominal', 1., 45), ('loose', 1.5, 60)]:
                scores[name] = ((dist <= radius) & (yaw <= math.radians(angle))).any(axis=1)
            row[tag] = {f'age{age}/{name}': float(value[:index-age+1].mean())
                        for name, value in scores.items() for age in (1, 32, 64) if index >= age}
            row[tag]['oldest'] = index - ids[0]
        if sampled:
            outputs.append(row)
        thumbnails.append(np.asarray(image.convert('L').resize((16, 12)), dtype=np.float32).ravel()/255.)
    return outputs


def summarize(rows, candidate='coverage'):
    results = {}
    for suffix in ('', '_anchor'):
        baseline = 'bounded' + suffix
        mode = candidate + suffix
        keys = sorted({k for route in rows for row in route['probes'] for k in row[baseline]})
        table = {}
        for metric in keys:
            scenes = defaultdict(list)
            n = 0
            for route in rows:
                group = [(row[baseline][metric], row[mode][metric]) for row in route['probes']
                         if metric in row[baseline]]
                if group:
                    n += len(group)
                    scenes[route['scene']].append(np.mean(group, axis=0))
            means = np.stack([np.mean(scenes[scene], axis=0) for scene in sorted(scenes)])
            delta = means[:, 1] - means[:, 0]
            bootstrap = np.random.default_rng(42).choice(delta, size=(5000, len(delta))).mean(axis=1)
            table[metric] = dict(routes=sum(map(len, scenes.values())), scenes=len(scenes), probes=n,
                                 bounded=float(means[:, 0].mean()), **{candidate: float(means[:, 1].mean())},
                                 difference=float(delta.mean()),
                                 ci95=np.quantile(bootstrap, [.025, .975]).tolist() if len(scenes) >= 2 else None)
        results[mode] = table
    return results


def run(episodes, root, candidate='coverage'):
    keys = set()
    for line in episodes.read_text(encoding='utf8').splitlines():
        item = json.loads(line)
        keys.add((item['scene_id'], str(item['route_id'])))
    if not keys:
        raise ValueError('Missing routes')
    rows = []
    for scene, route in sorted(keys):
        if not scene.isalnum() or not route.isdecimal():
            raise ValueError('Invalid path identity')
        folder = root / scene / route
        rgb = np.load(folder / 'rgb.npy', mmap_mode='r', allow_pickle=False)
        with np.load(folder / 'state.npz', allow_pickle=False) as data:
            pose = data['poses']
        probes = retrieve(rgb, pose, candidate=candidate)
        rows.append(dict(scene=scene, route=route, frames=len(rgb), probes=probes))
        if len(rows) % 25 == 0:
            print('processed', len(rows), 'of', len(keys), flush=True)
    return dict(summary=summarize(rows, candidate), routes=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', required=True, type=Path, nargs='+')
    parser.add_argument('--routes', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--mode', choices=['coverage', 'coverage_start'], default='coverage')
    args = parser.parse_args()
    for i, path in enumerate(args.episodes):
        report = run(path, args.routes, args.mode)
        write_record(args.output / f'{i}.json', report)
        print(path, report['summary'][args.mode].get('age64/nominal'), flush=True)
