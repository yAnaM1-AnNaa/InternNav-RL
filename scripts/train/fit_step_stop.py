"""Do predicted instruction steps improve the decision to stop on a logged route?"""
import argparse
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.early_stop import predict
from internnav.model.utils.step_stop import FIXED, VERSION, StepFeatures, observations
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import fingerprint
from scripts.eval.score_early_stop import POLICY
from scripts.eval.score_route_panel import load
from scripts.eval.summarize_interactive import read_arm
from scripts.train.fit_early_stop import GROUPS, controls, fit, tune

PINS = {
    'early_stop/policy.json': POLICY,
    'progress/history.pt': '8040e699f8af04855feb89f9fc90d1263725c42a1a892e9dba32a3782fd6ed25',
    'context/context.pt': 'a4ea4202082c805954018e53284436567cd5ecf1c8a16a36a21ad16cf3a89530',
    'alignment/adapt.pt': 'a90d6294aac9907abd0622c268a7394156cdc6857a6b36899b34fc69b3a864c3',
}


def pins(action=False):
    if not action:
        return PINS
    return {**PINS, 'action_lora/action.pt': '617b90cfb76d632fef441a5591ea123705c69cebf737498701a91cb713b6de3d'}


def verify_inputs(root, action=False):
    if any(fingerprint(root/f) != h for f, h in pins(action).items()):
        raise ValueError('Frozen input changed')
    old = load(root/'early_stop/policy.json')
    if (old['choices']['history_gain']['threshold'] != FIXED or
            fingerprint(root/'early_stop/selection.json') != old['selection']):
        raise ValueError('Incorrect control')
    training = load(root/'progress/training.json')
    scenes = set(load(root/'protocol/panels/held.json')['scene_routes'])
    if any(scenes.intersection(training[k]['scenes']) for k in ('train', 'dev')):
        raise ValueError('Overlapping progress scenes')
    return old


def inputs_from_record(record, features):
    commands = [(e['action'], e['moved_m'], e['collided']) for e in record['events'][:-1]]
    return observations(record['task']['instruction'], commands, features)


def train(root, archive, action=False):
    old = verify_inputs(root, action)
    rows, stamps = controls(root, archive)
    if load(root/'early_stop/selection.json')['digests'] != stamps:
        raise ValueError('Training logs changed')
    sources = {}
    for name, skip, _ in GROUPS:
        sources.update(read_arm(archive/name/'direct', skip=skip))
    scenes = sorted({r['scene'] for r in rows})
    features = StepFeatures.load(root, action=action)
    for r in rows:
        meters, x = inputs_from_record(sources[r['uid']], features)
        if not (np.array_equal(meters, r['meters']) and np.array_equal(x['history'], r['x']['history'])):
            raise ValueError('Odometry mismatch')
        r['x'] = x
    models, choices, grid = {'history': old['models']['history']}, {}, {}
    for mode in features.planners:
        for omit in scenes+[None]:
            use = [r for r in rows if r['scene'] != omit]
            model = fit([r['x'][mode] for r in use], [r['y'] for r in use])
            if omit is None:
                models[mode] = model
            else:
                for r in rows:
                    if r['scene'] == omit:
                        r['cv'][mode] = predict(model, r['x'][mode])
        grid[mode], choices[mode] = tune(rows, mode, 'gain')
        print(mode, choices[mode], flush=True)
    if action:
        control = load(root/'step_stop/policy.json')
        for k, values in [('models', models), ('choices', choices)]:
            if any(values[name] != value for name, value in control[k].items()):
                raise ValueError('Old stop policy changed')
    dest = root/('step_stop_action' if action else 'step_stop')
    cv = [dict(uid=r['uid'], predictions={k: v.tolist() for k, v in r['cv'].items()}) for r in rows]
    write_once(dest/'cv.json', cv)
    write_once(dest/'selection.json', dict(grid=grid, digests=stamps, cv=fingerprint(dest/'cv.json')))
    write_once(dest/'policy.json', dict(version=VERSION, inputs=pins(action), models=models, choices=choices,
                                        selection=fingerprint(dest/'selection.json')))
    print('FROZEN', fingerprint(dest/'policy.json'), len(rows), sum(len(r['meters']) for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--action', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.root, args.archive, args.action)
