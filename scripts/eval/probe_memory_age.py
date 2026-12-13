"""Age-matched, causal keyframe retrieval with the same pictures and odometry in all arms."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from PIL import Image

from internnav.model.utils.visual_history import VisualHistory
from scripts.eval.probe_memory_drift import integrate
from scripts.eval.run_interactive import fingerprint, write_record

NAMES = ('bounded', 'coverage_start', 'coverage_refine', 'coverage_age')
STRESS = {'clean': (0,), 'drift5': (-5, 5), 'missing': (None,)}
AGES = (1, 32, 64)
RADII = (('strict', .5, 25.), ('nominal', 1., 45.), ('loose', 1.5, 60.))
LEGACY = {'g2': (.7494, .8124, .8332, .8527), 'g3': (.7726, .8454, .8529, .8754)}


def quality(before, ids, thumbs=None):
    """The first t poses exclude the current frame. Match both sides or only the target by age."""
    t = len(before)
    indices = np.asarray(ids, dtype=int)
    if (indices.ndim != 1 or before.shape != (t, 3) or np.any(indices < 0) or np.any(indices >= t)
            or not np.isfinite(before).all() or (thumbs is not None and len(thumbs) != t)):
        raise ValueError('Selected images must belong to the finite past')
    dist = np.linalg.norm(before[:, None, :2]-before[indices][None, :, :2], axis=-1)
    yaw = np.abs((before[:, None, 2]-before[indices][None, :, 2]+math.pi) % math.tau-math.pi)
    err = None if thumbs is None else np.abs(thumbs[:, None]-thumbs[indices][None]).mean(axis=-1)
    hits = {key: (dist <= r) & (yaw <= math.radians(a)) for key, r, a in RADII}
    scores = {}
    for age in AGES:
        if t < age:
            continue
        stop = t-age+1
        prefix = f'age{age}/'
        scores[prefix+'selected'] = int((indices < stop).sum())
        for title, keep in [('any', indices < t), ('matched', indices < stop)]:
            for key, mask in hits.items():
                scores[prefix+title+'_'+key] = float(mask[:stop, keep].any(axis=1).mean())
            if err is not None:
                scores[prefix+title+'_l1'] = float(err[:stop, keep].min(axis=1).mean()) if keep.any() else 1.
    return scores


def new_bank(mode):
    with patch.dict(os.environ, INTERNVL_VISUAL_HISTORY_MODE=mode):
        return VisualHistory()


def mean_dict(items):
    if not items or any(r.keys() != items[0].keys() for r in items):
        raise ValueError('Inconsistent repeated probes')
    return {k: sum(r[k] for r in items)/len(items) for k in items[0]}


def retrieve(rgb, poses, condition, names=NAMES):
    if poses.shape != (len(rgb), 3) or not np.isfinite(poses).all():
        raise ValueError('Pose history must match the original route')
    offsets = STRESS[condition]
    runs = [(bias, integrate(poses, bias), {mode: new_bank(mode) for mode in names}) for bias in offsets]
    calls = {m: dict(capture_ms=[], query_ms=[]) for m in names}
    probes, thumbnails = [], []
    for t, pixels in enumerate(rgb):
        image = Image.fromarray(pixels).resize((384, 384))
        query = t >= 32 and (t % 6 == 0 or t == len(rgb)-1)
        if query:
            history = np.asarray(thumbnails)
            selected, series = [], defaultdict(list)
        for _, odometry, banks in runs:
            state, ids = None, {}
            for j in range(len(names)):
                mode = names[(t+j) % len(names)]
                bank = banks[mode]
                start = time.perf_counter_ns()
                current = bank.capture(image, pose=odometry[t])
                calls[mode]['capture_ms'].append((time.perf_counter_ns()-start)/1.e6)
                if bank.landmarks is not None:
                    vals = ([v.frame.history_index for v in bank.landmarks.views], list(bank.landmarks.mass))
                    if (state is not None and state != vals) or len(vals[0]) > 24 or sum(vals[1]) != t+1:
                        raise ValueError('Bank storage or representative weights changed')
                    state = vals
                if not query:
                    continue
                start = time.perf_counter_ns()
                chosen = bank.select(current, 5)
                calls[mode]['query_ms'].append((time.perf_counter_ns()-start)/1.e6)
                idx = [x.history_index for x in chosen]
                if (sorted(set(idx)) != idx or len(idx) != 5 or idx[-1] >= t or
                        (bank.landmarks is not None and (idx[0] != 0 or idx[-1] != t-1))):
                    raise ValueError('Ineligible image selection')
                ids[mode] = idx
                series[mode].append(quality(poses[:t], idx, history))
            if query:
                selected.append(ids)
        if query:
            probes.append(dict(t=t, ids=selected, scores={k: mean_dict(v) for k, v in series.items()}))
        thumbnails.append(np.asarray(image.convert('L').resize((16, 12)), dtype=np.float32).reshape(-1)/255.)
    return probes, calls


def aggregate(rows, names=NAMES):
    table = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)
    for r in rows:
        groups = defaultdict(list)
        for probe in r['probes']:
            for k in probe['scores'][names[0]]:
                groups[k].append([probe['scores'][m][k] for m in names])
        for k, values in groups.items():
            counts[k] += len(values)
            table[k][r['scene']].append(np.mean(values, axis=0))
    result = {}
    for k, scenes in sorted(table.items()):
        matrix = np.stack([np.mean(scenes[s], 0) for s in sorted(scenes)])
        indices = np.random.default_rng(42).integers(len(scenes), size=(5000, len(scenes)))
        diff = {}
        for i in range(1, len(names)):
            for j in range(i):
                delta = matrix[:, i]-matrix[:, j]
                interval = np.quantile(delta[indices].mean(1), [.025, .975]).tolist()
                diff[names[i]+'_minus_'+names[j]] = dict(delta=float(delta.mean()), ci95=interval)
        result[k] = dict(probes=counts[k], routes=sum(map(len, scenes.values())), scenes=len(scenes),
                         means=dict(zip(names, matrix.mean(0).tolist())), paired=diff,
                         by_scene={s: matrix[i].tolist() for i, s in enumerate(sorted(scenes))})
    return result


def describe(values):
    return dict(n=len(values), mean=float(np.mean(values)), p50=float(np.median(values)),
                p95=float(np.quantile(values, .95)))


def evaluate(root, data, group, condition, *, guarded=False):
    names = (*NAMES, 'coverage_guard') if guarded else NAMES
    section, split = ('g2', group) if group in ('train', 'dev') else (group, 'test')
    episodes = data/section/(split+'.full.jsonl')
    keys = set()
    for line in episodes.read_text().splitlines():
        task = json.loads(line)
        keys.add((task['scene_id'], str(task['route_id'])))
    if len(keys) != {'g2': 125, 'g3': 175, 'train': 246, 'dev': 22}[group]:
        raise ValueError('Unexpected route set')
    dest = root/('memory_guard' if guarded else 'memory_age')/group/condition
    records, times = [], {name: defaultdict(list) for name in names}
    for scene, route in sorted(keys):
        if not scene.isalnum() or not route.isdecimal():
            raise ValueError('Unknown route key')
        folder = data/{'g2': 'r2', 'g3': 'r3'}[section]/scene/route
        images = np.load(folder/'rgb.npy', mmap_mode='r', allow_pickle=False)
        with np.load(folder/'state.npz', allow_pickle=False) as f:
            poses = f['poses']
        samples, running = retrieve(images, poses, condition, names)
        for mode, stats in running.items():
            for k, vals in stats.items():
                times[mode][k].extend(vals)
        records.append(dict(scene=scene, route=route, frames=len(images), probes=samples))
        if len(records) % 50 == 0:
            print('PROBED', group, condition, len(records), flush=True)
    result = aggregate(records, names)
    if guarded and group in LEGACY:
        prior = root/'memory_age'/group/condition
        baseline = json.loads((prior/'values.json').read_bytes())
        for old, new in zip(baseline, records, strict=True):
            if (old['scene'], old['route']) != (new['scene'], new['route']):
                raise ValueError('Mismatched held recording')
            for x, y in zip(old['probes'], new['probes'], strict=True):
                if x['t'] != y['t'] or any(x['scores'][m] != y['scores'][m] for m in NAMES):
                    raise ValueError('Mismatched controls on a shared recording')
                for a, b in zip(x['ids'], y['ids'], strict=True):
                    if any(a[m] != b[m] for m in NAMES):
                        raise ValueError('Baseline frame selection changed')
    if condition == 'clean' and group in LEGACY:
        check = [result[f'age{n}/any_nominal']['means'][m] for n in (64, 1) for m in NAMES[:2]]
        if not np.allclose(check, LEGACY[group], atol=.000051, rtol=0.):
            raise ValueError(f'Did not reproduce previous rounded results {check}')
    write_record(dest/'values.json', records)
    summary = dict(group=group, mode=condition, methods=list(names), biases=list(STRESS[condition]),
                   inputs=fingerprint(episodes), values=fingerprint(dest/'values.json'),
                   bootstrap=dict(unit='scene', seed=42, n=5000), metrics=result,
                   runtime={m: {k: describe(v) for k, v in t.items()} for m, t in times.items()})
    write_record(dest/'summary.json', summary)
    print('MEASURED', group, condition, result['age64/matched_nominal']['means'], flush=True)


def verify_groups(data):
    taken = set()
    for section, split, n in [('g2', 'train', 14), ('g2', 'dev', 4), ('g2', 'test', 7), ('g3', 'test', 5)]:
        lines = (data/section/(split+'.full.jsonl')).read_text().splitlines()
        scenes = {json.loads(line)['scene_id'] for line in lines}
        if taken.intersection(scenes) or len(scenes) != n:
            raise ValueError('Expected the original disjoint recording scenes')
        taken.update(scenes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--groups', choices=(*LEGACY, 'train', 'dev'), nargs='+', default=list(LEGACY))
    parser.add_argument('--guarded', action='store_true')
    parser.add_argument('--conditions', choices=tuple(STRESS), nargs='+', default=list(STRESS))
    args = parser.parse_args()
    if args.guarded:
        verify_groups(args.data)
    for regime in args.conditions:
        for name in args.groups:
            evaluate(args.root, args.data, name, regime, guarded=args.guarded)
