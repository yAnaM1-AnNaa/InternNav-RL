"""Measure newly inferred trajectories and compare them with the frozen STOP-only estimand."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from internnav.model.utils.early_stop import EarlyStop
from scripts.eval.paired_conditions import matched_estimates
from scripts.eval.route_panel import check_row, read_panel
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.run_live_stop import GATE, JOINT, selected, subfolder
from scripts.eval.score_joint_stop import JointGate, first_event
from scripts.eval.score_early_stop import POLICY, metrics, online_cut
from scripts.eval.score_route_panel import load, load_run, panel_file
from scripts.eval.summarize_interactive import metrics as nav_metrics
from scripts.train.fit_early_stop import sequence

MEASURES = ('success', 'spl', 'strict_1m', 'ne_m', 'false_stop', 'path_m', 'oracle_success', 's2', 'elapsed_s')


def queries(event):
    return [(q['reply'], q.get('down_replies', []), q['frames']) for q in event['info'].get('queries', [])]


def verify_gate(row, card, *, joint=False):
    decision = EarlyStop(row['task']['instruction'], card)
    if joint:
        decision = JointGate(decision)
    cut = None
    for i, event in enumerate(row['events']):
        expected = decision.decide()
        logged = event['info']['early_stop']
        if (expected['stop'] != logged['stop'] or not np.allclose(
                [expected[k] for k in ('score', 'near', 'finish')],
                [logged[k] for k in ('score', 'near', 'finish')], rtol=1.e-10, atol=1.e-10)):
            raise ValueError('Decision probability differs from online policy')
        if joint and any(expected[k] != logged[k] for k in ('spin_stop', 'history_stop')):
            raise ValueError('Trigger attribution mismatch')
        if logged['stop']:
            if i != len(row['events'])-1 or event['action'] != 'done' or queries(event):
                raise ValueError('New STOP should precede base policy request')
            cut = i
        if i+1 < len(row['events']):
            decision.after(event['action'], event['moved_m'], event['collided'])
    return cut


def compare(a, b, card, directories=None, *, joint=False):
    if a['task'] != b['task'] or a['seed'] != b['seed']:
        raise ValueError('Unpaired case')
    events = a['events']
    text = a['task']['instruction']
    prefix = first_event(text, events, card)[0] if joint else online_cut(text, events, card)
    inferred = verify_gate(b, card, joint=joint)
    m = metrics(a, prefix, sequence(a)[0])
    planned = list(events) if prefix is None else events[:prefix]+[dict(action='done', info={})]
    first, query, photos, unequal = None, None, 0, 0
    for i, (left, right) in enumerate(zip(planned, b['events'])):
        if directories and not i % 12:
            frames = [d/a['uid']/e['rgb'] for e, d in zip((events[i], right), directories)]
            photos += 1
            unequal += int(fingerprint(frames[0]) != fingerprint(frames[1]))
        if query is None and queries(left) != queries(right):
            query = i
        if left['action'] != right['action']:
            first = i
            break
    if first is None and len(planned) != len(b['events']):
        first = min(len(planned), len(b['events']))
    keys = MEASURES[:-2]
    error = max(abs(float(m[k])-float(b['stats'][k])) for k in keys)
    return dict(prefix=prefix, inferred=inferred, first_action_difference=first, first_query_difference=query,
                jpg=photos, jpg_mismatch=unequal, maximum_error=error, expected=m,
                match=first is None and inferred == prefix and error <= 1.e-6)


def conditions(src, reference, settings, policy, sample, joint=False):
    spec = load(src/'manifest.json')
    expected = dict(reference, policies=['bounded'], selection=fingerprint(src/'manifest.json'))
    if (settings != expected or spec['gate_source'] != fingerprint(GATE)
            or spec['additional'] != (fingerprint(JOINT) if joint else None) or spec['part'] != (3 if joint else 1)
            or spec['script'] != fingerprint(Path(__file__).with_name('run_live_stop.py'))
            or spec['controller'] != POLICY or spec['panel'] != settings['panel']):
        raise ValueError('Mismatch in control or inference settings')
    cfg = load(sample/'policies.json')['bounded']
    if policy != dict(cfg, run=fingerprint(src/'identity.json'), early_stop=POLICY):
        raise ValueError('Common policy settings have drifted')
    return spec


def evaluate(root, archive, sample, full, joint=False):
    source, ref = subfolder(root, sample, joint), root/'nav'/sample
    part_number = 3 if joint else 1
    manifest = panel_file(root/'protocol/panels', sample)
    episodes = archive/'raw/val_unseen.json.gz'
    card_path = root/'early_stop/policy.json'
    if fingerprint(card_path) != POLICY:
        raise ValueError('Controller changed')
    card = load(card_path)
    arms, _, source_hashes = load_run(ref, manifest, episodes, through=part_number)
    _, tasks = read_panel(manifest, episodes)
    selected_rows, others = selected(tasks, part_number)
    params = load(source/'policies.json')['bounded']
    meta = conditions(source, load(ref/'identity.json'), load(source/'identity.json'), params, ref, joint)
    if (meta['strata'] != [r.uid for _, _, r in selected_rows]
            or meta['remaining'] != [r.uid for _, _, r in others]):
        raise ValueError('Changed subset')
    rows = []
    for part, rank, task in selected_rows+(others if full else []):
        path = source/'bounded'/(task.uid+'.json')
        a, b = arms['bounded'][task.uid], load(path)
        check_row(b, task, part, rank, 'bounded', params)
        comparison = compare(a, b, card, [d/'bounded' for d in (ref, source)], joint=joint)
        pair = {}
        for name, row in [('original', a), ('live', b)]:
            values = nav_metrics(row)
            pair[name] = {k: values[k] for k in MEASURES}
        rows.append(dict(uid=task.uid, scene=task.scene, route=task.route, part=part, sha256=fingerprint(path),
                         scores=pair, comparison=comparison))
    report = matched_estimates([dict(r, part=1) for r in rows], 'original', 'live', MEASURES, multiplicity=1)
    report.update(phrasing=part_number, joint=joint)
    differences = Counter()
    for row in rows:
        c = row['comparison']
        differences.update(action=int(c['first_action_difference'] is not None),
                           query=int(c['first_query_difference'] is not None), jpg_mismatch=c['jpg_mismatch'],
                           jpg=c['jpg'], gated=int(c['inferred'] is not None), matches=int(c['match']),
                           cut=int(c['inferred'] != c['prefix']),
                           outcomes=int(row['scores']['live']['success'] != c['expected']['success']))
    folder = root/'scores'/(('live_joint_' if joint else 'live_')+sample+('_full' if full else '_strata'))
    write_record(folder/'values.json', rows)
    report.update(differences=dict(differences), inputs=source_hashes, controller=POLICY,
                  selection=fingerprint(source/'manifest.json'), values=fingerprint(folder/'values.json'))
    write_record(folder/'summary.json', report)
    print(sample, len(rows), differences, {k: v['successes'] for k, v in report['arms'].items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--sample', choices=['held', 'pilot'], required=True)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--joint', action='store_true')
    evaluate(**vars(parser.parse_args()))
