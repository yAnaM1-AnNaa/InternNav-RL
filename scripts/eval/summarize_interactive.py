"""Audit interactive logs and score paired policies with scene-level uncertainty."""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.eval.interactive_vln import MOVES, Episode, score

TERMINAL = {'done', 'blocked', 'invalid_plan', 'repeated_plan', 'step_limit', 'timeout'}


def check(record):
    """Reject incomplete reports, inconsistent trajectories and silently changed denominators."""
    task = Episode(**record['task'])
    stats, events = record['stats'], record['events']
    config = record['config']
    positions = record['positions']
    distances = record['distances']
    status = stats['status']
    if task.uid != record['uid'] or record['seed'] != task.seed(config['seed']):
        raise ValueError('Inconsistent task or seed')
    if status not in TERMINAL or not events or not 1 <= len(events) <= config['budget']:
        raise ValueError(f'Invalid status or action count at {task.uid}')
    if status == 'timeout':
        native = record.get('native', {})
        # Native camera tilts consume Habitat-Lab steps separately from navigation decisions.
        exhausted = (config.get('protocol') == 2 and native.get('over') is True and
                     native.get('stopped') is False and native['steps']+native['camera'] == 5000)
        if len(events) != config['budget'] and not exhausted:
            raise ValueError('Premature timeout')
        steps = events
    else:
        if status != events[-1]['action']:
            raise ValueError('Final command mismatch')
        steps = events[:-1]
    if ([e['index'] for e in events] != list(range(len(events))) or
            any(e['action'] not in MOVES for e in steps) or
            len(positions) != len(steps)+1 or len(positions) != len(distances)):
        raise ValueError('Missing action or observation')
    points = np.asarray(positions, dtype=float)
    if points.shape != (len(positions), 3) or not np.isfinite(points).all():
        raise ValueError('Invalid recorded position')
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if not np.allclose(lengths, [e['moved_m'] for e in steps], atol=1e-6, rtol=1e-6):
        raise ValueError('Travel does not match movement log')
    expected = score(distances, sum(e['moved_m'] for e in steps), status, task.radius)
    expected.update(moves=len(steps), forward_moves=sum(e['action'] == MOVES[0] for e in steps),
                    blocked_moves=sum(e['collided'] for e in steps))
    if any(not math.isclose(stats[k], v, abs_tol=1e-8) for k, v in expected.items()):
        raise ValueError(f'Inconsistent score at {task.uid}')
    if task.pair and ('swapped_success' not in stats or
                      (stats['swapped_success'] and (stats['success'] or status != 'done'))):
        raise ValueError(f'Invalid swapped success at {task.uid}')
    if not math.isfinite(record['elapsed_s']) or record['elapsed_s'] < 0:
        raise ValueError('Invalid elapsed time')
    return task


def read_arm(folder, *, skip=0, limit=None):
    records = {}
    parameters = None
    ranks = defaultdict(set)
    for path in sorted(folder.glob('*/*.json')):
        r = json.loads(path.read_bytes())
        rank = r['rank']
        if rank <= skip or (limit is not None and rank > limit):
            continue
        task = check(r)
        if path.stem != task.key or path.parent.name != task.scene or folder.name != r['arm']:
            raise ValueError(f'Unexpected path for {task.uid}')
        if parameters is None:
            parameters = r['config']
        if parameters != r['config'] or task.uid in records or rank in ranks[task.scene]:
            raise ValueError(f'Mixed configurations or duplicate result in {folder}')
        records[task.uid] = r
        ranks[task.scene].add(rank)
    if not records:
        raise ValueError(f'No results in {folder}')
    for scene, items in ranks.items():
        if items != set(range(skip+1, (limit or max(items))+1)):
            raise ValueError(f'Missing ranks for {scene} in {folder}')
    return records


def metrics(r):
    info = [e['info'] for e in r['events']]
    queries = [q for event in info for q in event.get('queries', ())]
    blocks = queries + [q for event in info for q in event.get('continuations', ())]
    plans = [p for event in info for p in event.get('plans', ())]
    outlines = sum('outline' in event or 'outline_error' in event for event in info)
    stats = r['stats']
    values = {k: float(v) for k, v in stats.items() if k != 'status'}
    values.update({name: float(stats['status'] == name) for name in sorted(TERMINAL)})
    look_down = sum(len(q['down_replies']) if 'down_replies' in q else 'down_reply' in q for q in queries)
    values.update(s2=len(queries)+look_down, look_down=look_down,
                  off_mesh=sum(e.get('off_mesh', False) for e in r['events']),
                  look_limit=sum(q.get('look_limit', False) for q in queries),
                  dit=sum('dit_ms' in q or q.get('dit_rejection', False) for q in blocks),
                  empty_path=sum(q.get('empty_path', False) for q in blocks),
                  plans=len(plans), replans=max(0, len(plans)-1),
                  outline_calls=outlines,
                  model_plans=len(plans) if r.get('arm') in ('lora', 'context', 'history_free') else outlines,
                  subtask_timeout=sum(e.get('feedback') == 'step_timeout' for e in info),
                  elapsed_s=r['elapsed_s'])
    if 'swapped_success' in stats:
        values['swap_gap'] = values['success'] - values['swapped_success']
    return values


def pair_counts(records):
    grouped = defaultdict(list)
    for r in records:
        if r['task']['pair']:
            grouped[r['task']['pair']].append(r)
    counts = Counter()
    for rs in grouped.values():
        if len(rs) != 2:
            raise ValueError('Incomplete instruction pair')
        a, b = rs
        ta, tb = a['task'], b['task']
        if (any(ta[k] != tb[k] for k in ('start', 'yaw', 'scene', 'radius')) or
                ta['goal'] != tb['other_goal'] or tb['goal'] != ta['other_goal'] or
                ta['instruction'] == tb['instruction'] or a['seed'] != b['seed']):
            raise ValueError('Mismatched paired starts or targets')
        counts['pairs'] += 1
        counts['both_success'] += int(all(r['stats']['success'] for r in rs))
        counts['both_swapped'] += int(all(r['stats']['swapped_success'] for r in rs))
        counts['different_commands'] += int(
            [e['action'] for e in a['events']] != [e['action'] for e in b['events']])
    return dict(counts)


def summarize(arms, *, expected_scenes=None, seed=42, draws=10000, min_start_m=0., references=None):
    if not arms or not min(map(len, arms.values())) or draws < 1:
        raise ValueError('Need nonempty data and positive resampling count')
    reference = next(iter(arms))
    baseline = arms[reference]
    scenes = sorted({r['task']['scene'] for r in baseline.values()})
    if expected_scenes is not None and len(scenes) != expected_scenes:
        raise ValueError(f'Expected {expected_scenes} scenes, got {len(scenes)}')
    for name, records in arms.items():
        if records.keys() != baseline.keys():
            raise ValueError(f'Unpaired tasks for {name}')
        for uid, r in records.items():
            ref = baseline[uid]
            if r['config'].get('model') and ref['config'].get('model'):
                if ref['config'].get('down_limit', 1) != r['config'].get('down_limit', 1):
                    raise ValueError('Mismatched camera look-down limits')
            if (any(r[k] != ref[k] for k in ('task', 'seed', 'rank')) or
                    any(r['config'][k] != ref['config'][k]
                        for k in ('budget', 'manifest', 'dataset', 'protocol', 'keep_near')) or
                    not math.isclose(r['distances'][0], ref['distances'][0], abs_tol=1e-4)):
                raise ValueError(f'Different episode at {name}/{uid}')
    if not 0 <= min_start_m < math.inf:
        raise ValueError('Distance threshold must be finite and nonnegative')
    # Select using a common initial condition, only after validating every paired record.
    ids = sorted(k for k, v in baseline.items() if v['distances'][0] >= min_start_m)
    if not ids:
        raise ValueError('No task at the requested initial distance')
    scenes = sorted({baseline[k]['task']['scene'] for k in ids})
    columns = list(metrics(baseline[ids[0]]))
    if any(r.get('timing_available') is False for arm in arms.values() for r in arm.values()):
        # Reused action prefixes did not consume the recorded wall time a second time.
        columns.remove('elapsed_s')
    if references is not None:
        columns.extend(('ndtw', 'sdtw'))
    scene_ids = np.array([baseline[k]['task']['scene'] for k in ids])
    indices = np.random.default_rng(seed).integers(0, len(scenes), (draws, len(scenes)))

    def named(items):
        return dict(zip(columns, items.tolist()))

    uid_sha256 = hashlib.sha256(''.join(uid + '\n' for uid in ids).encode()).hexdigest()
    output = dict(reference=reference, min_start_m=min_start_m, total_episodes=len(baseline), uid_sha256=uid_sha256,
                  episodes=len(ids), scenes=len(scenes), scene_sizes=dict(Counter(scene_ids)),
                  bootstrap=dict(seed=seed, draws=draws, unit='scene'), arms={}, paired={})
    if references is not None:
        output['reference_paths'] = references.meta
    for name, records in arms.items():
        rows = [records[k] for k in ids]
        values = [metrics(r) for r in rows]
        if references is not None:
            for row, value in zip(rows, values):
                value.update(references.score(row))
        table = np.array([[item[k] for k in columns] for item in values], dtype=float)
        if not np.isfinite(table).all():
            raise ValueError('Non-finite metric')
        grouped = np.array([table[scene_ids == sc].mean(axis=0) for sc in scenes])
        success = table[:, columns.index('success')].astype(bool)
        counts = dict(Counter(r['stats']['status'] for r in rows))
        output['arms'][name] = dict(config=rows[0]['config'], policy=rows[0]['arm'], successes=int(success.sum()),
                                    statuses=counts, pairs=pair_counts(rows),
                                    micro=named(table.mean(axis=0)), macro=named(grouped.mean(axis=0)),
                                    by_scene={sc: named(row) for sc, row in zip(scenes, grouped)})
        if 'recovery' in rows[0]['config']:
            triggered = [r for r in rows if r['intervened']]
            events = [e['info'] for r in triggered for e in r['events']]
            details = [item['recovery'] for item in events if 'recovery' in item]
            if len(details) != len(triggered):
                raise ValueError('Expected one recovery per triggered episode')
            output['arms'][name]['recovery'] = dict(
                triggered=len(triggered), successes=sum(int(r['stats']['success']) for r in triggered),
                turns=sum(bool(item.get('recovery_turn')) for item in events),
                skipped=sum(item['skipped'] for item in details),
                shortened=sum(item['skipped'] > 0 for item in details),
                invalid_outlines=sum('outline_error' in item for item in events))
        if name == reference:
            ref_grouped, ref_success = grouped, success
            continue
        delta = grouped - ref_grouped
        boot = delta[indices].mean(axis=1)
        limits = np.quantile(boot, [0.025, 0.975], axis=0).T.tolist()
        output['paired'][name] = dict(
            gained=int(np.sum(success & ~ref_success)), lost=int(np.sum(~success & ref_success)),
            difference=named(delta.mean(axis=0)), ci95=dict(zip(columns, limits)))
    return output


def main():
    from scripts.eval.reference_paths import reference_arguments, references
    parser = argparse.ArgumentParser(description=__doc__)
    reference_arguments(parser)
    parser.add_argument('arms', nargs='+', help='Unique alias=directory, reference first')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scenes', type=int, help='Expected number of complete scenes')
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--draws', type=int, default=10000)
    parser.add_argument('--min-start-m', type=float, default=0.)
    args = parser.parse_args()
    if args.skip < 0 or (args.limit is not None and args.limit <= args.skip):
        parser.error('Invalid rank range')
    arms = {}
    for entry in args.arms:
        name, _, folder = entry.partition('=')
        if not name or not folder or name in arms:
            parser.error('Specify distinct names and folders as name=folder')
        arms[name] = read_arm(Path(folder), skip=args.skip, limit=args.limit)
    result = summarize(arms, expected_scenes=args.scenes, seed=args.seed, draws=args.draws,
                       min_start_m=args.min_start_m, references=references(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
    print('episodes', result['episodes'], 'scenes', result['scenes'])
    for arm, item in result['arms'].items():
        scores = item['macro']
        keys = ('success', 'spl', 'ndtw', 'sdtw', 'ne_m', 'oracle_success', 'moves', 's2', 'dit', 'plans')
        print(arm, item['successes'], *(f'{k}={scores[k]:.4f}' for k in keys if k in scores), item['statuses'])


if __name__ == '__main__':
    main()
