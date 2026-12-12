"""Diagnose a closed-loop comparison without aligning frames from diverged policies."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.eval.moving_replay import _prefix_error, _world_path
from scripts.eval.record_irostraj import reply_kind
from scripts.eval.run_interactive import write_record
from scripts.eval.summarize_interactive import read_arm, summarize


def command_change(reference, other):
    a, b = ([e['action'] for e in row['events']] for row in (reference, other))
    for i, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def failures(row):
    """Count terminal outcomes. A declaration may follow an expired local command budget."""
    end = row['events'][-1]['info']
    label = row['stats']['status']
    if label == 'done':
        if not end.get('plans'):
            return 'navigation_stop' if not end.get('stop_rule') else 'extra_stop'
        if end.get('ends') and end['ends'][-1]['outcome'] == 'stop':
            return 'done_after_local_stop'
        if end.get('feedback') == 'step_timeout':
            return 'done_after_timeout'
        return 'done_without_local_stop'
    if label == 'invalid_plan':
        if not end.get('queries'):
            return 'planner_format'
        query = end['queries'][-1]
        if query.get('look_limit'):
            return 'camera_limit'
        answer = query.get('down_reply', query['reply'])
        return 'navigation_format' if reply_kind(answer) == 'other' else 'navigation_unsupported'
    if label == 'blocked':
        if end.get('feedback') == 'blocked':
            return 'repeated_collision'
        if end.get('feedback') == 'step_timeout':
            return 'refused_after_timeout'
        if any(q.get('dit_rejection') for q in end.get('queries', [])):
            return 'dit_rejected'
    return label


def counts(rows):
    groups, successes, first, final = (Counter() for _ in range(4))
    rotations = recoveries = 0
    for row in rows:
        reason = failures(row)
        groups[reason] += 1
        if row['stats']['success']:
            successes[reason] += 1
        run = longest = 0
        for e in row['events']:
            run = run+1 if e['action'] in ('turn_left', 'turn_right') else 0
            longest = max(longest, run)
            info = e['info']
            recoveries += len(info.get('continuations', []))
            for q in info.get('queries', []):
                first['down' if q['reply'].strip() == '↓' else reply_kind(q['reply'])] += 1
                answer = q.get('down_reply', q['reply'])
                final['down' if answer.strip() == '↓' else reply_kind(answer)] += 1
        rotations += longest >= 24
    return dict(terminal=dict(groups), successful_terminal=dict(successes), starts=dict(first), answers=dict(final),
                episodes_with_24_turn_run=rotations, second_blocks=recoveries)


def handoffs(rows, *, points=9):
    """Only compare consecutive accepted plans in one episode and one subtask, in its initial frame."""
    spans = {'25cm': np.arange(1, 6)*.05, '50cm': np.arange(1, 11)*.05}
    counts = Counter()
    metrics = defaultdict(list)
    for row in rows:
        previous = None
        episode = defaultdict(list)
        for event in row['events']:
            info = event['info']
            if info.get('plans') or info.get('feedback') or info.get('ends'):
                previous = None
            for q in [*info.get('continuations', []), *info.get('queries', [])]:
                if 'prefix' not in q:
                    # A non-trajectory decision breaks the chain, even if it issued a valid turn.
                    previous = None
                    continue
                path = np.asarray(q.get('trajectory', q['prefix'])[:points], dtype=np.float64)
                pose = np.asarray(event['pose'], dtype=np.float64)
                if (path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or pose.shape != (3,) or
                        not np.isfinite(pose).all() or not np.isfinite(path).all() or np.any(path[0] != 0)):
                    raise ValueError('Expected finite ego-frame trajectories and relative odometry')
                counts['plans'] += 1
                if previous is not None:
                    counts['adjacent'] += 1
                    for label, stations in spans.items():
                        distance = _prefix_error(previous, path, pose, stations)
                        if distance is not None:
                            episode[label].append(distance)
                            counts[label] += 1
                previous = _world_path(path, pose)
        for label, values in episode.items():
            metrics[label].append(float(np.mean(values)))
    return dict(points=points, plans=counts['plans'], adjacent=counts['adjacent'],
                prefixes={label: dict(n=counts[label], routes=len(metrics[label]),
                                      mean_m=float(np.mean(metrics[label])) if metrics[label] else None)
                          for label in spans})


def diagnose(arms, scenes=None):
    # Reuse the same seed, task and protocol validation as the SR/SPL report.
    main = summarize(arms, expected_scenes=scenes, draws=1)
    ref = arms[main['reference']]
    report = dict(reference=main['reference'], episodes=main['episodes'], scenes=main['scenes'], arms={})
    for name, records in arms.items():
        diffs = [command_change(ref[k], records[k]) for k in ref]
        found = [i for i in diffs if i is not None]
        detail = dict(**counts(records.values()), differing_sequences=len(found),
                      different_first=sum(i == 0 for i in found),
                      median_first_difference=float(np.median(found)) if found else None,
                      handoffs=handoffs(records.values()))
        queries = [q for r in records.values() for e in r['events']
                   for k in ('queries', 'continuations') for q in e['info'].get(k, []) if 'prefix' in q]
        if queries and all('trajectory' in q for q in queries):
            detail['full_handoffs'] = handoffs(records.values(), points=33)
        report['arms'][name] = detail
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arms', nargs='+', help='alias=path, reference first')
    parser.add_argument('--scenes', type=int)
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.skip < 0 or (args.limit is not None and args.limit <= args.skip):
        parser.error('Invalid rank range')
    arms = {}
    for entry in args.arms:
        name, _, folder = entry.partition('=')
        if not name or not folder or name in arms:
            parser.error('Specify distinct names as name=folder')
        arms[name] = read_arm(Path(folder), skip=args.skip, limit=args.limit)
    report = diagnose(arms, args.scenes)
    write_record(args.output, report)
    for name, arm in report['arms'].items():
        print(name, arm['differing_sequences'], arm['terminal'], arm['answers'])
