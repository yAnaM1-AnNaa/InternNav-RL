"""Audit when the direct policy actually had an opportunity to stop near a goal."""

import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path

from scripts.eval.paired_conditions import matched_estimates
from scripts.eval.record_irostraj import reply_kind
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_route_panel import MODES, load_run, panel_file

OUTCOMES = ('success', 'queried_miss', 'visit_only', 'never')
FIELDS = (*OUTCOMES, 'visited', 'queried', 'first_queried', 'terminal_only', 'false_stop',
          'never_done', 'never_blocked', 'never_timeout', 'never_other')


def proposal(event):
    queries = event['info'].get('queries', ())
    if not queries:
        return None
    if len(queries) != 1:
        raise ValueError('Expect at most one direct S2 request per position')
    q = queries[0]
    replies = q.get('down_replies') or [q.get('down_reply', q['reply'])]
    return reply_kind(replies[-1])


def audit(record):
    events, distances = record['events'], record['distances']
    status, radius = record['stats']['status'], record['task']['radius']
    if (not events or len(distances) != len(events) + int(status == 'timeout') or
            not 0 < radius < math.inf or not all(0 <= d < math.inf for d in distances) or
            any(i != e['index'] for i, e in enumerate(events))):
        raise ValueError('Invalid pre-action distance trace')
    proposals = [proposal(e) for e in events]
    decisions = [index for index, e in enumerate(events) if e['action'] == 'done']
    if decisions != ([len(events)-1] if status == 'done' else []) or (decisions and not proposals[-1]):
        raise ValueError('Expected a terminal S2 decision for each STOP')
    inside = [i for i, d in enumerate(distances) if d < radius]
    requests = [i for i in inside if i < len(events) and proposals[i]]
    success = status == 'done' and distances[-1] < radius
    visited, queried = bool(inside), bool(requests)
    if success != record['stats']['success'] or visited != record['stats']['oracle_success']:
        raise ValueError('Distance trace inconsistent with navigation statistics')
    first = inside[0] if visited else None
    request = requests[0] if queried else None
    terminal = first == len(events)
    if not visited:
        where = 'outside'
    elif terminal:
        where = 'after_budget'
    elif first == request:
        where = 'request'
    elif events[first]['action'] == 'blocked':
        where = 'blocked'
    elif events[first]['info'].get('continuations'):
        where = 'tracking'
    elif events[first]['action'] in ('turn_left', 'turn_right', 'move_forward'):
        where = 'queued'
    else:
        where = 'other'
    values = dict(success=success, queried_miss=queried and not success,
                  visit_only=visited and not queried, never=not visited, visited=visited, queried=queried,
                  first_queried=where == 'request', terminal_only=terminal,
                  false_stop=bool(decisions) and not success)
    for state in ('done', 'blocked', 'timeout'):
        values['never_'+state] = not visited and status == state
    values['never_other'] = not visited and status not in ('done', 'blocked', 'timeout')
    outcome, = [name for name in OUTCOMES if values[name]]
    detail = dict(status=status, outcome=outcome, positions_inside=len(inside), requests_inside=len(requests),
                  first_entry=first, entry_type=where, first_request=request,
                  first_proposal=proposals[request] if queried else None,
                  stop_proposal=proposals[-1] if decisions else None)
    return values, detail


def paired_row(arms, uid):
    reference = arms[MODES[0]][uid]
    task = reference['task']
    row = dict(uid=uid, scene=task['scene'], route=task['route'], part=reference['part'], scores={}, details={})
    for mode in MODES:
        log = arms[mode][uid]
        if log['task'] != task or log['part'] != row['part']:
            raise ValueError('Mismatched tasks')
        row['scores'][mode], row['details'][mode] = audit(log)
    return row


def examples(rows):
    groups = {x: [] for x in ('00', '01', '10', '11')}
    for r in rows:
        key = ''.join(str(int(r['scores'][m]['success'])) for m in MODES)
        groups[key].append(r['uid'])

    def ordering(uid):
        return hashlib.sha256(('round4-review/'+uid).encode()).hexdigest()

    return {k: dict(count=len(uids), examples=sorted(uids, key=ordering)[:2])
            for k, uids in groups.items()}


def summarize(rows, through):
    result = matched_estimates(rows, *MODES, FIELDS, multiplicity=through)
    for mode in MODES:
        details = [r['details'][mode] for r in rows]
        table = {}
        for outcome in OUTCOMES:
            group = [d for d in details if d['outcome'] == outcome]
            table[outcome] = dict(count=len(group), **{
                key: dict(Counter(d[key] for d in group if d[key] is not None))
                for key in ('status', 'entry_type', 'first_proposal', 'stop_proposal')})
        result['arms'][mode]['breakdown'] = table
        result['arms'][mode]['counts'] = {k: sum(int(r['scores'][mode][k]) for r in rows) for k in FIELDS}
    result['review'] = examples(rows)
    return result


def evaluate(root, archive, panel, through):
    names = ('held', 'extension') if panel == 'all' else (panel,)
    hashes, rows, runtime = {}, [], None
    for name in names:
        arms, version, hashes[name] = load_run(root/'nav'/name, panel_file(root/'protocol/panels', name),
                                               archive/'raw/val_unseen.json.gz', through=through)
        if runtime is not None and version != runtime:
            raise ValueError('Runtime changed across panels')
        runtime = version
        rows.extend(paired_row(arms, uid) for uid in sorted(arms[MODES[0]]))
        del arms
    summary = summarize(rows, through)
    output = root/'scores'/f'stopping_{panel}_{through}'
    write_record(output/'values.json', rows)
    summary.update(panel=panel, through=through, sha256=hashes, values_sha256=fingerprint(output/'values.json'))
    write_record(output/'summary.json', summary)
    print(panel, through, len(rows), {k: v['counts'] for k, v in summary['arms'].items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--panel', choices=['pilot', 'held', 'extension', 'all'], required=True)
    parser.add_argument('--through', choices=(1, 2, 3), type=int, default=3)
    args = parser.parse_args()
    evaluate(args.root, args.archive, args.panel, args.through)
