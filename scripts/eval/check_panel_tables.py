"""Rebuild navigation benchmarks from raw trajectories, or just reproduce the portable CSV tables.

Run with Python and NumPy only. No simulator, model, PyTorch or project imports are used.
An independent exact-DTW recurrence and per-trajectory scoring check the original summaries.
The portable mode uses the exported per-episode values, never instructional text or RGB.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ARMS = ('bounded', 'coverage_start')
MOVES = ('turn_left', 'turn_right', 'move_forward')
MEASURES = ('success', 'spl', 'ndtw', 'sdtw', 'ne_m', 'oracle_success', 'strict_1m', 'missed_stop',
            'false_stop', 'blocked', 'timeout', 'path_m', 'moves', 's2', 'elapsed_s')
LOCK = 'docs/dualvln/round4_panels.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def agreement(a, b, key):
    if not np.allclose(a, b, rtol=1e-11, atol=1e-11):
        raise ValueError(f'Score mismatch at {key}: {a} vs {b}')


def dtw_score(path, reference):
    """Prefix minima unroll the horizontal steps of the exact DTW recurrence."""
    path, ref = np.asarray(path, dtype=float), np.asarray(reference, dtype=float)
    for points in (path, ref):
        if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                or not np.isfinite(points).all()):
            raise ValueError('Invalid coordinates')
    steps = path[np.r_[True, np.any(np.diff(path, axis=0) != 0, axis=1)]]
    gaps = np.sqrt(np.sum((steps[:, None]-ref[None, :])**2, axis=-1))
    previous = np.cumsum(gaps[0])
    for costs in gaps[1:]:
        left = np.r_[np.inf, previous[:-1]]
        partial = np.cumsum(costs)
        entries = np.minimum(left, previous)-np.r_[0., partial[:-1]]
        previous = partial+np.minimum.accumulate(entries)
    return math.exp(-float(previous[-1])/(3*len(ref)))


def reconstruct(log, reference):
    events, track, distance = log['events'], log['positions'], log['distances']
    if not 0 < len(events) <= 120 or [e['index'] for e in events] != list(range(len(events))):
        raise ValueError('Bad time series')
    actions = [e['action'] for e in events]
    end = 'timeout' if actions[-1] in MOVES else actions[-1]
    steps = len(events)-int(end != 'timeout')
    if (any(a not in MOVES for a in actions[:steps]) or (end == 'timeout' and steps != 120)
            or end not in ('timeout', 'blocked', 'done', 'invalid_plan', 'repeated_plan', 'step_limit')
            or not len(track) == len(distance) == steps+1 or log['stats']['status'] != end
            or not all(0 <= x < math.inf for x in distance)):
        raise ValueError('Invalid termination or incomplete path')
    lengths = [math.dist(a, b) for a, b in zip(track, track[1:])]
    agreement(lengths, [e['moved_m'] for e in events[:steps]], 'movement')
    path_m = math.fsum(lengths)
    start, final = distance[0], distance[-1]
    success = float(end == 'done' and final < 3.)
    visited = float(min(distance) < 3.)
    efficiency = start/max(start, path_m) if start or path_m else 1.
    ndtw = dtw_score(track, reference)
    calls = sum(1+len(q.get('down_replies', ())) for e in events for q in e['info'].get('queries', ()))
    return dict(success=success, spl=success*efficiency, ndtw=ndtw, sdtw=ndtw*success,
                ne_m=final, oracle_success=visited, missed_stop=visited-success,
                strict_1m=float(end == 'done' and final < 1.), false_stop=float(end == 'done')-success,
                blocked=int(end == 'blocked'), timeout=int(end == 'timeout'),
                path_m=path_m, moves=steps, s2=calls, elapsed_s=log['elapsed_s'], status=end)


def extract(root, archive, panel, through):
    folder = root/'scores'/f'{panel}_{through}'
    meta = load(folder/'summary.json')
    if (digest(folder/'values.json') != meta['values_sha256'] or meta['sample'] != panel
            or meta['through'] != through):
        raise ValueError('Wrong summary or modified values')
    base, refs = archive/'raw/val_unseen.json.gz', archive/'reference/val_unseen/val_unseen_gt.json.gz'
    if digest(refs) != meta['reports']['main']['reference_paths']['ground_truth']:
        raise ValueError('Reference paths changed')
    with gzip.open(base, 'rt') as stream:
        truth = json.load(stream)['episodes']
    with gzip.open(refs, 'rt') as stream:
        paths = json.load(stream)
    uids, groups = {}, defaultdict(list)
    for e in truth:
        scene = Path(e['scene_id']).parent.name
        uid = scene+'/'+str(e['episode_id'])
        uids[uid] = e
        groups[scene, e['trajectory_id']].append(uid)
    if len(uids) != 1839 or len(groups) != 613 or any(len(g) != 3 for g in groups.values()):
        raise ValueError('Expected complete R2R triplets')
    part = {u: n for g in groups.values() for n, u in enumerate(
        sorted(g, key=lambda x: int(x.split('/')[1])), start=1)}
    panels = {}
    for name, cert in load(Path(__file__).resolve().parents[2]/LOCK).items():
        file = root/'protocol/panels'/(name+'.json')
        if digest(file) != cert['file_sha256'] or digest(base) != cert['raw']:
            raise ValueError('Panel changed')
        panels[name] = set(load(file)['uids'])
    if (panels['held'] & panels['extension'] or panels['held'] | panels['extension'] != set(uids)
            or not panels['exclusive'] <= panels['held']):
        raise ValueError('Panel overlap or omission')
    reported = load(folder/'values.json')
    expected = {u for u in panels[panel] if part[u] <= through}
    if len(reported) != len(expected) or {v['uid'] for v in reported} != expected:
        raise ValueError('Incomplete paired session')
    rows = []
    for item in reported:
        uid = item['uid']
        origin = ('held' if uid in panels['held'] else 'extension') if panel == 'all' else panel
        scene, episode = uid.split('/')
        e = uids[uid]
        row = dict(uid=uid, scene=scene, route=str(e['trajectory_id']), part=part[uid],
                   source=origin, exclusive=int(uid in panels['exclusive']), start_m=item['start_m'])
        if any(item[k] != row[k] for k in ('scene', 'route', 'part')):
            raise ValueError('Changed episode, route or phrasing')
        for arm in ARMS:
            log = load(root/'nav'/origin/arm/(uid+'.json'))
            target = log['task']
            if (log['uid'] != uid or log['arm'] != arm or log['part'] != part[uid]
                    or target['instruction'] != e['instruction']['instruction_text'].strip()
                    or target['start'] != e['start_position'] or target['goal'] != e['goals'][0]['position']
                    or target['radius'] != 3.):
                raise ValueError('Changed task')
            agreement(log['distances'][0], row['start_m'], 'start')
            scores = reconstruct(log, paths[episode]['locations'])
            for key in MEASURES:
                agreement(scores[key], item['scores'][arm][key], uid+'/'+arm+'/'+key)
            if scores['status'] != item['scores'][arm]['status']:
                raise ValueError('Changed outcome')
            row.update({arm+'_'+k: v for k, v in scores.items()})
        rows.append(row)
    return rows, meta['reports']


def aggregate(rows, through, benchmark=None):
    if (not rows or len({r['uid'] for r in rows}) != len(rows)
            or {int(r['part']) for r in rows} != set(range(1, through+1))):
        raise ValueError('Missing or repeated episodes')
    matrix = np.array([[[float(r[a+'_'+k]) for k in MEASURES] for a in ARMS] for r in rows])
    if not np.isfinite(matrix).all() or not np.isin(matrix[:, :, 0], [0., 1.]).all():
        raise ValueError('Bad metrics')
    groups = defaultdict(dict)
    for i, r in enumerate(rows):
        g = groups[r['scene'], r['route']]
        if int(r['part']) in g or r['uid'].split('/')[0] != r['scene']:
            raise ValueError('Invalid scene or duplicate route phrasing')
        g[int(r['part'])] = i
    if any(len(g) != through for g in groups.values()):
        raise ValueError('Unbalanced triplets')
    selections = {'main': list(range(len(rows)))}
    selections['long'] = [i for i, r in enumerate(rows) if float(r['start_m']) >= 10.]
    if all(r['source'] == 'held' for r in rows):
        selections['exclusive'] = [i for i, r in enumerate(rows) if int(r['exclusive'])]
    for i in range(1, through+1):
        selections['part'+str(i)] = [j for j, r in enumerate(rows) if int(r['part']) == i]
    if benchmark is not None and set(benchmark) != {s for s, ids in selections.items() if ids}:
        raise ValueError('Unexpected subset')
    output, scene_table = [], []
    for sample, indices in selections.items():
        if not indices:
            continue
        by_route = defaultdict(list)
        for i in indices:
            by_route[rows[i]['scene'], rows[i]['route']].append(i)
        by_scene = defaultdict(list)
        for (scene, _), group in by_route.items():
            if len(group) != (1 if sample.startswith('part') else through):
                raise ValueError('A route crossed a stratum')
            by_scene[scene].append(matrix[group].mean(0))
        cells = np.array([np.mean(by_scene[s], 0) for s in sorted(by_scene)])
        overall, mean = matrix[indices].mean(0), cells.mean(0)
        diff = cells[:, 1]-cells[:, 0]
        wins = matrix[indices, 1, 0]-matrix[indices, 0, 0]
        gained, lost = int(np.sum(wins == 1)), int(np.sum(wins == -1))
        rng = np.random.default_rng(42)
        picks = rng.choice(len(cells), size=(10000, len(cells)))
        limits = np.percentile(diff[picks].mean(1), [2.5, 97.5], axis=0)
        if benchmark is not None:
            b = benchmark[sample]
            p = b['paired'][ARMS[1]]
            if ((b['episodes'], b['routes'], b['scenes'], p['gained'], p['lost']) !=
                    (len(indices), len(by_route), len(cells), gained, lost)):
                raise ValueError('Denominator or transitions changed')
            for arm_id, arm in enumerate(ARMS):
                block = b['arms'][arm]
                for name, raw in [('micro', overall), ('macro', mean)]:
                    agreement(raw[arm_id], [block[name][k] for k in MEASURES], name+'/'+sample)
                for i, s in enumerate(sorted(by_scene)):
                    agreement(cells[i, arm_id], [block['by_scene'][s][k] for k in MEASURES], s)
            agreement(diff.mean(0), [p['difference'][k] for k in MEASURES], 'delta')
            agreement(limits.T, [p['ci95'][k] for k in MEASURES], 'interval')
        for j, name in enumerate(MEASURES):
            line = dict(sample=sample, metric=name, episodes=len(indices), routes=len(by_route),
                        scenes=len(cells), gained=gained if j == 0 else '', lost=lost if j == 0 else '')
            output.append(dict(line, bounded_micro=overall[0, j], coverage_start_micro=overall[1, j],
                               bounded_macro=mean[0, j], coverage_start_macro=mean[1, j],
                               difference=diff[:, j].mean(), lower=limits[0, j], upper=limits[1, j]))
            for i, s in enumerate(sorted(by_scene)):
                scene_table.append(dict(sample=sample, metric=name, scene=s, routes=len(by_scene[s]),
                                       bounded=cells[i, 0, j], coverage_start=cells[i, 1, j],
                                       difference=diff[i, j]))
    return output, scene_table


def write(path, records):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def verify(folder):
    manifest = load(folder/'audit.json')
    for name in ('episodes', 'metrics', 'scenes'):
        if digest(folder/(name+'.csv')) != manifest['csv'][name]:
            raise ValueError('File changed: '+name)
    def read(name):
        with (folder/(name+'.csv')).open(encoding='utf8', newline='') as f:
            return list(csv.DictReader(f))
    rows = read('episodes')
    for name, results in zip(('metrics', 'scenes'), aggregate(rows, manifest['through']), strict=True):
        original = read(name)
        for a, b in zip(original, results, strict=True):
            for k, v in b.items():
                if isinstance(v, str):
                    if a[k] != v:
                        raise ValueError('Changed label')
                else:
                    agreement(float(a[k]), v, name+'/'+k)
    print('CHECKED', folder.name, len(rows), 'pairs', len(MEASURES), 'metrics')


def export(root, archive, panel, through):
    rows, reports = extract(root, archive, panel, through)
    metrics, scenes = aggregate(rows, through, reports)
    folder = root/'tables'/f'{panel}_{through}'
    result = dict(panel=panel, through=through, measures=MEASURES, csv={}, script=digest(Path(__file__)))
    for name, values in [('episodes', rows), ('metrics', metrics), ('scenes', scenes)]:
        path = folder/(name+'.csv')
        write(path, values)
        result['csv'][name] = digest(path)
    (folder/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
    verify(folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv-only', type=Path, help='Check a directory with audit.json and its three CSV files')
    parser.add_argument('--root', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--panel', choices=['held', 'extension', 'all'])
    parser.add_argument('--through', choices=(1, 2, 3), type=int, default=3)
    args = parser.parse_args()
    if args.csv_only:
        verify(args.csv_only)
    elif args.root and args.archive and args.panel:
        export(args.root, args.archive, args.panel, args.through)
    else:
        parser.error('Supply --csv-only or all of --root, --archive and --panel')
