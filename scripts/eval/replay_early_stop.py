"""Check the online STOP wrapper using fresh Habitat movement feedback on recorded commands."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from internnav.model.utils.early_stop import StopBeforeQuery
from internnav.model.utils.joint_stop import JointStop
from scripts.eval.interactive_vln import Episode, World, run_episode
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_early_stop import POLICY
from scripts.eval.score_route_panel import load_run, panel_file
from scripts.eval.route_panel import write_once

STATE_FIELDS = ('success', 'false_stop', 'spl', 'ne_m', 'path_m', 'strict_1m', 'oracle_success')


class Tape:
    needs_rgb = False

    def __init__(self, actions):
        self.actions = iter(actions)
        self.read = 0

    def reset(self, text, seed, *, guide=''):
        if self.read:
            raise ValueError('Expected a new tape')

    def act(self, obs, down_view):
        if self.read != obs.index:
            raise ValueError('Unexpected request')
        self.read += 1
        return next(self.actions), {}


def movement_difference(left, right):
    if len(left) != len(right):
        raise ValueError('Different action counts')
    return float(np.max(np.abs(np.array(left)-np.array(right))))


def compare(source, expected, actual, cut, reads, method='history_gain'):
    length = len(source['events']) if cut is None else cut
    if (source['uid'] != expected['uid'] or source['uid'] != actual['uid']
            or cut != expected['cuts'][method] or reads != length):
        raise ValueError('Decision differs from prefix estimate')
    actions = [e['action'] for e in source['events'][:length]]
    if cut is not None:
        actions.append('done')
    if actions != [e['action'] for e in actual['events']]:
        raise ValueError('Action prefix changed')
    n = len(source['positions']) if cut is None else cut+1
    a = movement_difference(source['positions'][:n], actual['positions'])
    b = movement_difference(source['distances'][:n], actual['distances'])
    delta = max(abs(actual['stats'][k]-expected['scores'][method][k]) for k in STATE_FIELDS)
    if max(a, b, delta) > 1.e-5:
        raise ValueError(f'Simulator replay changed by {a}, {b}, {delta} at {actual["uid"]}')
    return dict(uid=actual['uid'], cut=cut, reads=reads, decisions=len(actions), position_error=a,
                geodesic_error=b, metric_error=delta, success=actual['stats']['success'],
                status=actual['stats']['status'])


def replay(world, command_list, task, seed, card, *, joint=False):
    agent = StopBeforeQuery(Tape(command_list), card)
    if joint:
        agent = JointStop(agent)
    actual = run_episode(world, task, agent, seed=seed, budget=120)
    return actual, agent.cut, agent.base.read


def verify(args):
    root = args.root
    model = root/'early_stop/policy.json'
    if fingerprint(model) != POLICY:
        raise ValueError('Wrong STOP controller')
    card = json.loads(model.read_bytes())
    label = 'joint' if args.joint else 'early_stop'
    method = 'joint' if args.joint else 'history_gain'
    source = root/'scores'/f'{label}_held_{args.through}'
    summary = json.loads((source/'summary.json').read_bytes())
    arms, _, hashes = load_run(root/'nav/held', panel_file(root/'protocol/panels', 'held'),
                               args.archive/'raw/val_unseen.json.gz', through=args.through)
    if hashes != summary['sha256'] or POLICY != summary['policy']:
        raise ValueError('Prefix identities differ')
    folder = 'joint_replay' if args.joint else 'replay'
    output = root/'scores'/f'{folder}_held_{args.through}'
    cache = root/'early_stop'/folder
    queues = defaultdict(list)
    for mode, records in arms.items():
        items = source/(mode+'.json')
        if fingerprint(items) != summary['reports'][mode]['values']:
            raise ValueError('Prefix estimate changed')
        for r in json.loads(items.read_bytes()):
            queues[r['scene']].append((mode, records[r['uid']], r))
    rows = {mode: [] for mode in arms}
    for scene, group in sorted(queues.items()):
        navmesh = fingerprint(args.maps/(scene+'.navmesh'))
        with World(args.sim_python, args.maps, scene, graphics=False) as world:
            for mode, original, estimate in group:
                storage = cache/mode/(original['uid']+'.json')
                meta = dict(navmesh=navmesh, policy=POLICY,
                            original=fingerprint(root/'nav/held'/mode/(original['uid']+'.json')))
                if storage.is_file():
                    saved = json.loads(storage.read_bytes())
                    if saved['identity'] != meta:
                        raise ValueError('Cached record changed')
                    actual, i, n = saved['actual'], saved['index'], saved['requests']
                else:
                    task = Episode(**original['task'])
                    commands = [e['action'] for e in original['events']]
                    actual, i, n = replay(world, commands, task, original['config']['seed'], card,
                                          joint=args.joint)
                row = compare(original, estimate, actual, i, n, method)
                if args.joint and i is not None:
                    info = actual['events'][i]['info']['early_stop']
                    fired = 'both' if info['history_stop'] and info['spin_stop'] else (
                        'history_gain' if info['history_stop'] else 'spin')
                    if fired != estimate['first']:
                        raise ValueError('Different gate triggered first')
                if not storage.exists():
                    write_once(storage, dict(identity=meta, actual=actual, index=i, requests=n))
                rows[mode].append(dict(row, digest=fingerprint(storage)))
        print('SCENE', scene, len(group), flush=True)
    report = dict(policy=POLICY, sha256=hashes, through=args.through, arms={})
    for mode, results in rows.items():
        if set(r['uid'] for r in results) != set(arms[mode]) or len(results) != len(arms[mode]):
            raise ValueError('Missing or duplicate replays')
        dest = output/(mode+'.json')
        write_record(dest, results)
        info = dict(n=len(results), triggers=sum(r['cut'] is not None for r in results),
                    successes=sum(r['success'] for r in results), decisions=sum(r['decisions'] for r in results),
                    requests=sum(r['reads'] for r in results), values=fingerprint(dest),
                    **{k: max(r[k] for r in results) for k in ('position_error', 'geodesic_error', 'metric_error')})
        report['arms'][mode] = info
        print('REPLAY', mode, info, flush=True)
    write_record(output/'summary.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'archive', 'maps', 'sim-python'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--through', type=int, choices=(1, 2, 3), required=True)
    parser.add_argument('--joint', action='store_true')
    verify(parser.parse_args())
