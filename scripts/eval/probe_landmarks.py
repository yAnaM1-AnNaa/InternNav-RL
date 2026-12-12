"""Score the spatial coverage and subtask recall of a five-image history on past RGB-D recordings."""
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


def measure(past, thumbnails, indices, boundary):
    """A pose is covered if a retained observation is within 1 m and 45 degrees."""
    history = past[indices]
    distance = np.linalg.norm(past[:, None, :2] - history[None, :, :2], axis=-1)
    angle = np.abs((past[:, None, 2] - history[None, :, 2] + math.pi) % math.tau - math.pi)
    covered = ((distance <= 1.) & (angle <= math.pi / 4)).any(axis=1)
    # Held-out resolution and luminance distance differ from the bank's color descriptor.
    l1 = np.abs(thumbnails[:, None] - thumbnails[indices][None]).mean(axis=-1).min(axis=1)
    return dict(pose_coverage=float(covered.mean()), nearest_l1=float(l1.mean()),
                last_boundary=float(boundary in indices) if boundary is not None else None)


def probe(rgb, poses, transitions, *, stride=6, mode='landmark'):
    if len(rgb) != len(poses) or stride < 1 or not np.isfinite(poses).all():
        raise ValueError('Need aligned images, finite poses and a positive stride')
    histories = {}
    for key in ('bounded', mode):
        with patch.dict(os.environ, INTERNVL_VISUAL_HISTORY_MODE=key):
            histories[key] = VisualHistory()
    frames = []
    boundary = None
    samples = []
    for i, (pixels, pose) in enumerate(zip(rgb, poses)):
        image = Image.fromarray(pixels).resize((384, 384))
        if i in transitions and i > 0:
            for h in histories.values():
                h.subtask_boundary()
            boundary = i - 1
        current = {name: h.capture(image, pose=pose) for name, h in histories.items()}
        if i >= 32 and (i % stride == 0 or i == len(rgb)-1):
            row = dict(index=i)
            for key, h in histories.items():
                indices = [f.history_index for f in h.select(current[key], 5)]
                if len(indices) != 5 or sorted(set(indices)) != indices or indices[-1] >= i:
                    raise ValueError(f'Invalid retrieval {i} {indices}')
                row[key] = measure(poses[:i], np.asarray(frames), indices, boundary)
                row[key]['ids'] = indices
            samples.append(row)
        frames.append(np.asarray(image.convert('L').resize((16, 12)), dtype=np.float32).ravel() / 255.)
    count = {mode: len(h.landmarks.views) if h.landmarks else len(h._archive)+len(h._recent)
             for mode, h in histories.items()}
    return dict(frames=len(frames), final_stored=count, probes=samples)


def summarize(routes, mode='landmark'):
    rng = np.random.default_rng(42)
    result = {}
    for metric in ('pose_coverage', 'nearest_l1', 'last_boundary'):
        scenes = defaultdict(list)
        probes = 0
        for item in routes:
            pairs = [[r[m][metric] for m in ('bounded', mode)] for r in item['probes']
                     if r['bounded'][metric] is not None and r[mode][metric] is not None]
            if pairs:
                probes += len(pairs)
                scenes[item['scene']].append(np.mean(pairs, axis=0))
        if not scenes:
            continue
        means = np.array([np.mean(v, axis=0) for v in scenes.values()])
        delta = means[:, 1]-means[:, 0]
        draws = rng.choice(delta, (2000, len(delta)), replace=True).mean(axis=1)
        result[metric] = dict(probes=probes, routes=sum(map(len, scenes.values())), scenes=len(scenes),
                              bounded=means[:, 0].mean(), **{mode: means[:, 1].mean()},
                              difference=delta.mean(), ci95=np.quantile(draws, [.025, .975]).tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--routes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['landmark', 'coverage', 'coverage_start'], default='landmark')
    args = parser.parse_args()
    selected = {}
    for line in args.episodes.read_text(encoding='utf8').splitlines():
        r = json.loads(line)
        key = (r['scene_id'], str(r['route_id']))
        if key not in selected or int(r['episode_id']) < int(selected[key]['episode_id']):
            selected[key] = r
    rows = []
    for (scene, route), r in sorted(selected.items()):
        folder = args.routes / scene / route
        rgb = np.load(folder / 'rgb.npy', mmap_mode='r', allow_pickle=False)
        with np.load(folder / 'state.npz', allow_pickle=False) as data:
            poses = data['poses']
        transitions = {int(Path(s['image']).stem) for s in r['steps'][1:-1]}
        item = probe(rgb, poses, transitions, mode=args.mode)
        rows.append(dict(scene=scene, route=route, episode=r['episode_id'], transitions=sorted(transitions), **item))
    metrics = summarize(rows, args.mode)
    print(json.dumps(metrics, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(summary=metrics, routes=rows), allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    main()
