"""Audit actual retrieval and point of policy divergence before routes cease to share actions."""

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path

import numpy as np

from scripts.eval.history_audit import inspect_history
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_route_panel import MODES, load_run, panel_file


def coverage(poses, chosen):
    """XY and yaw only. A tilted query can share the same planar pose as a normal one."""
    if not chosen:
        return np.zeros(len(poses), dtype=bool)
    offset = poses[:, None, :] - poses[None, chosen, :]
    d2 = (offset[..., :2]**2).sum(axis=-1)
    yaw = np.abs((offset[..., 2]+np.pi) % (2*np.pi)-np.pi)
    return ((d2 <= 1.+1e-10) & (yaw <= np.pi/4+1e-10)).any(axis=1)


def age_recall(poses, past, upright, age):
    """Require an eligible origin AND an eligible retrieved frame for each old pose."""
    t = len(poses)
    if not 1 <= age <= t:
        raise ValueError('Expected an eligible age')
    end = t-age+1
    old = [i for i in past if 0 <= i < end]
    normal = [i for i in upright if 0 <= i < end]
    quantities = dict(selected=len(old), available=float(bool(old)),
                      any=float(coverage(poses, past)[:end].mean()),
                      matched=float(coverage(poses, old)[:end].mean()),
                      upright=float(coverage(poses, normal)[:end].mean()))
    if quantities['any'] < quantities['matched'] or quantities['matched'] < quantities['upright']:
        raise ValueError('Impossible age-coverage ordering')
    return {f'age{age}_{k}': v for k, v in quantities.items()}


def inspect(record):
    mode = record['arm']
    rows = inspect_history(record, 5, bounded=mode == 'bounded')
    poses = np.array([e['pose'] for e in record['events']], dtype=float)
    if poses.shape != (len(poses), 3) or not np.isfinite(poses).all():
        raise ValueError('Missing poses')
    normal = {}
    down = 0
    for i, event in enumerate(record['events']):
        normal[i] = i+down
        for q in event['info'].get('queries', []):
            if q['instruction'] != record['task']['instruction']:
                raise ValueError('Not a direct instruction')
            down += len(q.get('down_replies', []))
    result = {}
    for row in rows:
        index, past, history = row['index'], row['past'], row['frames']
        keys = [(j, k-normal[j]) for j, k in zip(past, history, strict=True)]
        upright = [j for j, level in keys if level == 0]
        q = record['events'][index]['info']['queries'][0]
        metrics = dict(images=len(history), full=float(len(history) == 5))
        if index:
            all_poses = coverage(poses[:index], past)
            metrics.update(start=float(0 in history), latest=float(index-1 in upright),
                           tilted=float(len(history) != len(upright)), coverage=float(all_poses.mean()),
                           upright=float(coverage(poses[:index], upright).mean()),
                           oldest=index-min(past))
            if index >= 32:
                metrics.update(old_hit=float(min(past) <= index-32),
                               old_coverage=float(all_poses[:index-31].mean()))
                metrics.update(age_recall(poses[:index], past, upright, 32))
            if index >= 64:
                metrics.update(age_recall(poses[:index], past, upright, 64))
        result[index] = dict(keys=keys, text=[q['reply'], *q.get('down_replies', [])], metrics=metrics)
    return result


def query_means(rows):
    groups = defaultdict(list)
    for q in rows:
        for name, value in q['metrics'].items():
            groups[name].append(value)
    return dict(means={k: float(np.mean(v)) for k, v in groups.items()},
                support={k: len(v) for k, v in groups.items()})


def compare(arms, directory=None, stride=0, *, modes=MODES):
    """Include the observation on which actions first differ. Do not compare later images."""
    a, b = (arms[mode] for mode in modes)
    if (a['task'] != b['task'] or a['seed'] != b['seed'] or a['uid'] != b['uid']
            or len(a['events']) == 0 or len(b['events']) == 0):
        raise ValueError('Incompatible task logs')
    queries = [inspect(a), inspect(b)]
    first = dict(frames=None, text=None, action=None)
    shared = [[], []]
    counts = Counter()
    for i, (left, right) in enumerate(zip(a['events'], b['events'])):
        if not np.allclose(left['pose'], right['pose'], atol=1e-5, rtol=0):
            raise ValueError('Recorded poses differ before any difference in executed actions')
        if stride and i % stride == 0:
            files = []
            for mode, event in zip(modes, [left, right], strict=True):
                if event.get('rgb') != f'{i:04d}.jpg':
                    raise ValueError('Missing scheduled camera capture')
                base = directory[mode] if isinstance(directory, dict) else directory
                files.append(base/mode/a['uid']/event['rgb'])
            counts['jpg'] += 1
            counts['jpg_mismatch'] += int(fingerprint(files[0]) != fingerprint(files[1]))
        q1, q2 = (arm.get(i) for arm in queries)
        if q1 is not None and q2 is not None:
            shared[0].append(q1)
            shared[1].append(q2)
            counts['joint_queries'] += 1
            counts['different_frames'] += int(q1['keys'] != q2['keys'])
        if q1 is not None or q2 is not None:
            for col, field in [('frames', 'keys'), ('text', 'text')]:
                if first[col] is None and (q1 is None or q2 is None or q1[field] != q2[field]):
                    first[col] = i
        if left['action'] != right['action']:
            first['action'] = i
            break
    if first['action'] is None and len(a['events']) != len(b['events']):
        raise ValueError('Identical prefix with incompatible termination')
    trajectory = dict(a=a['stats']['success'], b=b['stats']['success'])
    if first['action'] is None and trajectory['a'] != trajectory['b']:
        raise ValueError('Same commands but different success')
    first_response = min((v for v in [first['text'], first['action']] if v is not None), default=None)
    counts['unexplained'] = int(first_response is not None and (
        first['frames'] is None or first_response < first['frames']))
    result = {}
    for kind, groups in [('all', [x.values() for x in queries]), ('aligned', shared)]:
        result[kind] = {mode: query_means(group) for mode, group in zip(modes, groups, strict=True)}
    return dict(uid=a['uid'], scene=a['task']['scene'], route=a['task']['route'], part=a['part'],
                first=first, counts=dict(counts), success=trajectory, retrieval=result)


def paired_metric(rows, kind, name, *, draws=10000, modes=MODES):
    """Only paired requests/episodes enter each comparison. Keep counts of missing support."""
    totals, routes = Counter(), defaultdict(list)
    for row in rows:
        values = row['retrieval'][kind]
        if all(name in values[m]['means'] for m in modes):
            routes[row['scene'], row['route']].append([values[m]['means'][name] for m in modes])
            for mode in modes:
                totals[mode] += values[mode]['support'][name]
    if not routes:
        return None
    scenes = defaultdict(list)
    for (scene, route), scores in routes.items():
        scenes[scene].append(np.mean(scores, 0))
    matrix = np.array([np.mean(scenes[s], 0) for s in sorted(scenes)])
    delta = matrix[:, 1]-matrix[:, 0]
    idx = np.random.default_rng(42).integers(0, len(delta), (draws, len(delta)))
    interval = np.quantile(delta[idx].mean(axis=1), [.025, .975]).tolist() if len(delta) > 1 else None
    return dict(requests=dict(totals), episodes=sum(map(len, routes.values())), routes=len(routes),
                scenes=len(scenes), macro=dict(zip(modes, matrix.mean(0).tolist(), strict=True)),
                difference=float(delta.mean()), ci95=interval)


def summarize(rows, *, modes=MODES):
    if not rows or len({r['uid'] for r in rows}) != len(rows):
        raise ValueError('Need unique nonempty episodes')
    counts = Counter()
    for r in rows:
        counts.update(r['counts'])
    shifts = {}
    for key in ('frames', 'text', 'action'):
        indices = [r['first'][key] for r in rows if r['first'][key] is not None]
        shifts[key] = dict(different=len(indices), equal=len(rows)-len(indices),
                           quartiles=np.quantile(indices, [.25, .5, .75]).tolist() if indices else None)
    report = {}
    for group in ('all', 'aligned'):
        names = sorted({key for r in rows for mode in modes for key in r['retrieval'][group][mode]['means']})
        report[group] = {k: paired_metric(rows, group, k, modes=modes) for k in names}
    return dict(episodes=len(rows), counts=dict(counts), divergence=shifts, stats=report,
                anomalies=[r['uid'] for r in rows if r['counts'].get('unexplained') or
                           r['counts'].get('jpg_mismatch')])


def evaluate(root, archive, panel, through):
    folder = root/'nav'/panel
    arms, _, hashes = load_run(folder, panel_file(root/'protocol/panels', panel),
                               archive/'raw/val_unseen.json.gz', through=through)
    rows = [compare({mode: arms[mode][uid] for mode in MODES}, directory=folder, stride=12)
            for uid in sorted(arms[MODES[0]])]
    summary = summarize(rows)
    output = root/'scores'/f'history_{panel}_{through}'
    write_record(output/'values.json', rows)
    summary.update(panel=panel, through=through, sha256=hashes, values_sha256=fingerprint(output/'values.json'))
    write_record(output/'summary.json', summary)
    print(panel, through, len(rows), summary['counts'], summary['divergence']['action'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--panel', choices=['pilot', 'held', 'extension'], required=True)
    parser.add_argument('--through', choices=(1, 2, 3), type=int, default=3)
    args = parser.parse_args()
    evaluate(args.root, args.archive, args.panel, args.through)
