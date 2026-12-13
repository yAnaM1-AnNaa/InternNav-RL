"""Re-evaluate the first explicit early STOP on real action prefixes, including harmful stops."""
import argparse
from pathlib import Path

import numpy as np

from internnav.model.utils.early_stop import EarlyStop, SPECS, TARGETS, predict, signals
from scripts.eval.interactive_vln import score
from scripts.eval.paired_conditions import matched_estimates
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_route_panel import load, load_run, panel_file
from scripts.eval.stop_prefix import trigger
from scripts.train.fit_early_stop import controls, first, sequence, supervision

POLICY = 'ce1b13a8bd745be60136f315792c30f9d3e9464faa3e8f17958fba23445a8f38'
BASE = 'original'
FIELDS = ('success', 'spl', 'ne_m', 'false_stop', 'strict_1m', 'oracle_success', 'path_m', 'calls',
          'earlier', 'saves', 'harm')


def metrics(record, index, meters):
    source = record['stats']
    if index is None:
        values = source
    else:
        if index < 0 or index >= len(record['events']):
            raise ValueError('Stopping outside the observation budget')
        values = score(record['distances'][:index+1], meters[index], 'done', record['task']['radius'])
    row = {k: float(values[k]) for k in FIELDS[:7]}
    return dict(row, calls=int(index is not None), earlier=int(
        index is not None and record['events'][index]['action'] != 'done'),
        saves=int(row['success'] and not source['success']), harm=int(source['success'] and not row['success']))


def losses(targets, probs):
    if targets.shape != probs.shape or not ((probs >= 0) & (probs <= 1)).all():
        raise ValueError('Bad probability matrix')
    bce = -np.log(np.maximum(1.e-15, np.where(targets > 0., probs, 1-probs))).mean(0)
    brier = ((targets-probs)**2).mean(0)
    return {name: dict(bce=float(bce[i]), brier=float(brier[i])) for i, name in enumerate(TARGETS)}


def online_cut(text, events, card):
    controller = EarlyStop(text, card)
    for i, e in enumerate(events):
        if controller.decide()['stop']:
            return i
        if i+1 < len(events):
            controller.after(e['action'], e['moved_m'], e['collided'])
    return None


def score_row(row, card):
    meters, x = sequence(row)
    results, cuts = {}, {BASE: None, 'spin': trigger(row['events'], 'spin')}
    for spec in SPECS:
        model = card['models'][spec]
        probs = predict(model, x[spec])
        for name, s in signals(probs).items():
            key = spec+'_'+name
            cuts[key] = first(meters, s, card['choices'][key]['threshold'])
        if spec == 'history':
            cuts['history_fixed'] = first(meters, signals(probs)['gain'], .20)
        results[spec] = probs
    task = row['task']
    if cuts['history_gain'] != online_cut(task['instruction'], row['events'], card):
        raise ValueError('Online and batched stop decisions differ')
    targets = supervision(row)
    results['constant'] = np.broadcast_to(card['models']['distance']['base'], targets.shape)
    return dict(uid=row['uid'], scene=task['scene'], route=task['route'], part=row['part'],
                n=len(meters), cuts=cuts,
                scores={k: metrics(row, i, meters) for k, i in cuts.items()},
                losses={k: losses(targets, p) for k, p in results.items()})


def aggregate(rows, through):
    arms = {}
    for method in rows[0]['scores']:
        if method == BASE:
            continue
        estimate = matched_estimates(rows, BASE, method, FIELDS, multiplicity=through)
        trial = estimate['arms'][method]
        calls = sum(r['scores'][method]['calls'] for r in rows)
        earlier = sum(r['scores'][method]['earlier'] for r in rows)
        arms[method] = dict(calls=calls, changed=earlier, wins=estimate['paired']['gained'],
                            losses=estimate['paired']['lost'], **trial, paired=estimate['paired'])
    means = {m: {k: {f: float(np.mean([v['losses'][m][k][f] for v in rows])) for f in ('bce', 'brier')}
                 for k in TARGETS} for m in rows[0]['losses']}
    return dict(episodes=len(rows), observations=sum(r['n'] for r in rows), losses=means, methods=arms,
                original=estimate['arms'][BASE], routes=estimate['routes'], scenes=estimate['scenes'])


def evaluate(root, archive, through):
    policy = root/'early_stop/policy.json'
    selection = root/'early_stop/selection.json'
    card = load(policy)
    if fingerprint(policy) != POLICY or fingerprint(selection) != card['selection']:
        raise ValueError('Unregistered model')
    train, digests = controls(root, archive)
    if digests != load(selection)['digests']:
        raise ValueError('Training records changed')
    old = {(r['scene'], r['route']) for r in train}
    directory = root/'protocol/panels'
    records, _, hashes = load_run(root/'nav/held', panel_file(directory, 'held'),
                                  archive/'raw/val_unseen.json.gz', through=through)
    exclusive = set(load(panel_file(directory, 'exclusive'))['uids'])
    dest = root/'scores'/f'early_stop_held_{through}'
    summary = dict(policy=POLICY, sha256=hashes, through=through, reports={})
    for name, arm in records.items():
        rows = [score_row(arm[uid], card) for uid in sorted(arm)]
        if {(r['scene'], r['route']) for r in rows} & old:
            raise ValueError('Training route contamination')
        subset = [r for r in rows if r['uid'] in exclusive]
        write_record(dest/(name+'.json'), rows)
        result = summary['reports'][name] = dict(main=aggregate(rows, through), exclusive=aggregate(subset, through),
                                                  values=fingerprint(dest/(name+'.json')))
        report = result['main']
        print(name, report['episodes'], report['observations'], report['original']['successes'],
              {k: (v['calls'], v['wins'], v['losses']) for k, v in report['methods'].items()}, flush=True)
    write_record(dest/'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--through', type=int, choices=(1, 2, 3), required=True)
    args = parser.parse_args()
    evaluate(args.root, args.archive, args.through)
