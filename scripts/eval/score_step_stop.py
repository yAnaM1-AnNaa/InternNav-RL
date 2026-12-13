"""Evaluate step-conditioned terminal decisions with prefix and online consistency checks."""
import argparse
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.early_stop import predict, signals
from internnav.model.utils.step_stop import FIXED, MODES, StepFeatures, StepStop
from scripts.eval.paired_conditions import matched_estimates
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_early_stop import FIELDS, losses, metrics
from scripts.eval.score_route_panel import load, load_run, panel_file
from scripts.train.fit_early_stop import controls, first, sequence, supervision
from scripts.train.fit_step_stop import inputs_from_record, pins, verify_inputs

POLICY = '3e053a03348178c077ef14062a08e5f5e81aef226f9b59d1bf87f752929b01fe'
ACTION_POLICY = '92d6180fe2b563d82e02b9aacd994e279a4c80dc25d6e103a26be77e00e0334a'
LOSS = ('near_bce', 'finish_bce', 'near_brier', 'finish_brier')
ALL_FIELDS = (*FIELDS, *LOSS)
PAIRS = (('history', 'context'), ('history', 'adapt'), ('context', 'adapt'),
         ('history', 'context_tuned'), ('history', 'adapt_tuned'))


def check_stream(row, features, mode, card, probs, cuts):
    gate = StepStop(row['task']['instruction'], features, mode, card)
    sequential, decisions = [], []
    for i, ev in enumerate(row['events']):
        p = gate.decide()
        sequential.append([p['near'], p['finish']])
        if p['stop']:
            decisions.append(i)
        if i+1 < len(row['events']):
            gate.after(ev['action'], ev['moved_m'], ev['collided'])
    error = float(np.max(np.abs(np.array(sequential)-probs)))
    tuned = first(np.asarray(gate.meters), signals(np.array(sequential))['gain'],
                  card['choices'][mode]['threshold'])
    if (error > 1.e-5 or (decisions[0] if decisions else None) != cuts[mode] or
            tuned != cuts[mode+'_tuned']):
        raise ValueError(f"Online decision mismatch for {row['uid']}, {mode}, {error}")
    return error


def measure(row, features, card, stream=True):
    meters, x = inputs_from_record(row, features)
    old, baseline = sequence(row)
    if not np.array_equal(old, meters) or not np.array_equal(x['history'], baseline['history']):
        raise ValueError('Changed baseline features')
    targets = supervision(row)
    task = row['task']
    scores = {'original': metrics(row, None, meters)}
    cuts, plans, errors = {}, {}, {}
    for mode in ('history', *features.planners):
        p = predict(card['models'][mode], x[mode])
        gain = signals(p)['gain']
        overall = losses(targets, p)
        stats = {k+'_'+criterion: value for k, values in overall.items() for criterion, value in values.items()}
        levels = {mode: FIXED}
        if mode in features.planners:
            levels[mode+'_tuned'] = card['choices'][mode]['threshold']
            steps, fallback = features.split(task['instruction'], mode)
            plans[mode] = dict(steps=len(steps), fallback=fallback)
        for key, threshold in levels.items():
            cut = cuts[key] = first(meters, gain, threshold)
            scores[key] = dict(**metrics(row, cut, meters), **stats)
        if stream and mode in features.planners:
            errors[mode] = check_stream(row, features, mode, card, p, cuts)
    return dict(scene=task['scene'], route=task['route'], uid=row['uid'], part=row['part'],
                calls=len(meters), cuts=cuts, scores=scores, plans=plans, max_error=errors)


def summarize(rows, through):
    arms, pairs = {}, {}
    modes = tuple(rows[0]['plans'])
    pairs_to_test = PAIRS
    if modes == (*MODES, 'action'):
        pairs_to_test += (('adapt', 'action'), ('history', 'action'), ('history', 'action_tuned'))
    elif modes != MODES:
        raise ValueError('Missing stop controls')
    for a, b in pairs_to_test:
        result = matched_estimates(rows, a, b, ALL_FIELDS, multiplicity=through)
        arms.update(result['arms'])
        pairs[b+'_minus_'+a] = result['paired']
    for name in arms.copy():
        result = matched_estimates(rows, 'original', name, FIELDS, multiplicity=through)
        arms['original'] = result['arms']['original']
        pairs[name+'_minus_original'] = result['paired']
    return dict(episodes=len(rows), routes=result['routes'], scenes=result['scenes'], arms=arms, paired=pairs,
                observations=sum(r['calls'] for r in rows), decisions=sum(
                    r['calls']*len(r['max_error']) for r in rows), bootstrap=result['bootstrap'],
                fallback={m: sum(r['plans'][m]['fallback'] for r in rows) for m in modes},
                max_error={m: max((r['max_error'][m] for r in rows if m in r['max_error']), default=None)
                           for m in modes})


def verify_old(rows, path):
    old = load(path.parent/'summary.json')
    control = old['reports'][path.stem]
    if old['policy'] != POLICY or fingerprint(path) != control['values']:
        raise ValueError('Changed earlier control outputs')
    for previous, current in zip(load(path), rows, strict=True):
        stripped = {k: ({s: t for s, t in v.items() if s not in ('action', 'action_tuned')}
                        if isinstance(v, dict) else v) for k, v in current.items()}
        if stripped != previous:
            raise ValueError('Earlier results changed under action comparison')


def evaluate(root, archive, through, stream, action=False):
    verify_inputs(root, action)
    folder = root/('step_stop_action' if action else 'step_stop')
    policy = folder/'policy.json'
    selection = folder/'selection.json'
    expected = ACTION_POLICY if action else POLICY
    card = load(policy)
    if (fingerprint(policy) != expected or fingerprint(selection) != card['selection']
            or card['inputs'] != pins(action)):
        raise ValueError('Unregistered stop policy')
    train, hashes = controls(root, archive)
    if hashes != load(selection)['digests']:
        raise ValueError('Changed training records')
    old = {(r['scene'], r['route']) for r in train}
    directory = root/'protocol/panels'
    records, _, source = load_run(root/'nav/held', panel_file(directory, 'held'),
                                  archive/'raw/val_unseen.json.gz', through=through)
    exclusive = set(load(panel_file(directory, 'exclusive'))['uids'])
    label = f"steps_{'online' if stream else 'batch'}_{through}"
    dest = root/'scores'/('action_'+label if action else label)
    summary = dict(policy=expected, sha256=source, through=through, reports={})
    features = StepFeatures.load(root, action=action)
    for name, arm in records.items():
        rows = []
        for i, uid in enumerate(sorted(arm), 1):
            rows.append(measure(arm[uid], features, card, stream))
            if i % 100 == 0:
                print(name, i, len(arm), flush=True)
        if {(r['scene'], r['route']) for r in rows} & old:
            raise ValueError('Shared development route')
        if action:
            verify_old(rows, root/'scores'/label/(name+'.json'))
        write_record(dest/(name+'.json'), rows)
        subset = [r for r in rows if r['uid'] in exclusive]
        report = summary['reports'][name] = dict(main=summarize(rows, through), exclusive=summarize(subset, through),
                                                 values=fingerprint(dest/(name+'.json')))
        if through > 1:
            later = [dict(row, part=row['part']-1) for row in rows if row['part'] > 1]
            report['later'] = summarize(later, through-1)
        print('SCORED', name, {k: v['successes'] for k, v in report['main']['arms'].items()}, flush=True)
    write_record(dest/'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--through', type=int, choices=(1, 2, 3), required=True)
    parser.add_argument('--stream', action='store_true')
    parser.add_argument('--action', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.root, args.archive, args.through, args.stream, args.action)
