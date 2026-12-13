"""Evaluate a frozen pair of pre-action STOP triggers without consulting third-phrasing labels at selection."""
import argparse
from collections import Counter
from pathlib import Path

from internnav.model.utils.early_stop import EarlyStop
from internnav.model.utils.joint_stop import JointGate
from scripts.eval.calibrate_stops import impacts
from scripts.eval.paired_conditions import matched_estimates
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_early_stop import POLICY, metrics
from scripts.eval.score_route_panel import load, load_run, panel_file
from scripts.train.fit_early_stop import sequence

BASES = ('original', 'spin', 'history_gain')
FIELDS = ('success', 'spl', 'strict_1m', 'ne_m', 'false_stop', 'path_m', 'oracle_success', 'calls', 'earlier',
          'decisions', 'cost_0', 'cost_0.25', 'cost_0.5', 'cost_1')


def first_event(text, events, card):
    gate = JointGate(EarlyStop(text, card))
    for i, e in enumerate(events):
        action = gate.decide()
        if action['stop']:
            if action['history_stop'] and action['spin_stop']:
                return i, 'both'
            return (i, 'spin') if action['spin_stop'] else (i, 'history_gain')
        if i+1 < len(events):
            gate.after(e['action'], e['moved_m'], e['collided'])
    return None, 'neither'


def compare_row(record, earlier, card):
    events = record['events']
    if len(events) != earlier['n'] or record['uid'] != earlier['uid'] or record['part'] != earlier['part']:
        raise ValueError('Wrong original episode')
    index, reason = first_event(record['task']['instruction'], events, card)
    cuts = {k: earlier['cuts'][k] for k in BASES}
    times = [v for v in cuts.values() if v is not None]
    if index != min(times, default=None):
        raise ValueError('Not the first matching rule')
    if index is not None:
        expected = [k for k in ('spin', 'history_gain') if cuts[k] == index]
        if reason != ('both' if len(expected) == 2 else expected[0]):
            raise ValueError('Unexpected stop reason')
    cuts['joint'] = index
    meters, _ = sequence(record)
    scores = {}
    for name, t in cuts.items():
        result = metrics(record, t, meters)
        if name != 'joint' and result != earlier['scores'][name]:
            raise ValueError('Unchanged policy no longer matches original scores')
        result.update(decisions=t+1 if t is not None else len(events), **impacts(result))
        scores[name] = result
    identity = {k: earlier[k] for k in ('uid', 'scene', 'route', 'part', 'n')}
    return dict(identity, cuts=cuts, scores=scores, first=reason)


def summarize(rows, parts):
    # Preserve true part labels in the raw records. The common pairing routine needs dense 1-based indices.
    dense = {part: n+1 for n, part in enumerate(parts)}
    cohort = [dict(r, part=dense[r['part']]) for r in rows if r['part'] in dense]
    comparisons = {}
    for name in BASES:
        pair = matched_estimates(cohort, name, 'joint', FIELDS, multiplicity=len(parts))
        if pair['paired']['difference']['success'] != pair['paired']['difference']['cost_0']:
            raise ValueError('Incorrect utility at zero penalty')
        comparisons[name] = pair
    totals = {m: {k: int(sum(r['scores'][m][k] for r in cohort))
                  for k in ('success', 'false_stop', 'strict_1m', 'calls', 'earlier', 'decisions')}
              for m in (*BASES, 'joint')}
    calls = Counter(r['first'] for r in cohort)
    if len(cohort)-calls['neither'] != totals['joint']['calls']:
        raise ValueError('Missing trigger labels')
    return dict(parts=list(parts), n=len(cohort), triggers=dict(calls), totals=totals, comparisons=comparisons)


def evaluate(root, archive, through):
    policy = root/'early_stop/policy.json'
    source = root/'scores'/f'early_stop_held_{through}'
    previous = load(source/'summary.json')
    folder = root/'protocol/panels'
    records, _, hashes = load_run(root/'nav/held', panel_file(folder, 'held'),
                                  archive/'raw/val_unseen.json.gz', through=through)
    if fingerprint(policy) != POLICY or previous['policy'] != POLICY or previous['sha256'] != hashes:
        raise ValueError('Wrong inputs or stop policy')
    exclusive = set(load(panel_file(folder, 'exclusive'))['uids'])
    card = load(policy)
    output = root/'scores'/f'joint_held_{through}'
    summary = dict(policy=POLICY, sha256=hashes, through=through, reports={})
    for mode, arm in records.items():
        path = source/(mode+'.json')
        if fingerprint(path) != previous['reports'][mode]['values']:
            raise ValueError('Changed prefix record')
        rows = [compare_row(arm[r['uid']], r, card) for r in load(path)]
        if len(rows) != len(arm) or {r['uid'] for r in rows} != set(arm):
            raise ValueError('Incomplete joint comparison')
        target = output/(mode+'.json')
        write_record(target, rows)
        res = dict(values=fingerprint(target), first_two=summarize(rows, (1, 2)))
        if through == 3:
            disjoint = [r for r in rows if r['uid'] in exclusive]
            res.update(third=summarize(rows, (3,)), all=summarize(rows, (1, 2, 3)),
                       exclusive=summarize(disjoint, (1, 2, 3)), third_exclusive=summarize(disjoint, (3,)))
        summary['reports'][mode] = res
        for name in ('first_two', 'third', 'all'):
            if name in res:
                print('JOINT', mode, name, res[name]['n'], res[name]['triggers'],
                      {k: v['success'] for k, v in res[name]['totals'].items()})
    write_record(output/'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--through', required=True, choices=(2, 3), type=int)
    evaluate(**vars(parser.parse_args()))
