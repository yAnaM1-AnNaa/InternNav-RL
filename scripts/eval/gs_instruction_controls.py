"""Exhaustive within-scene wrong-text, mirrored-turn and heading controls on Habitat-GS."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts.eval.interactive_vln import World, route_episodes, run_episode, select_tasks
from scripts.eval.metric_language import MetricLanguage, read_commands
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.summarize_interactive import read_arm

METRICS = ('success', 'strict_1m', 'spl', 'ne_m', 'oracle_success')
ARMS = ('correct', 'other', 'mirror', 'side')
SWAP = {'turn_left': 'turn_right', 'turn_right': 'turn_left', 'move_forward': 'move_forward'}


class Mirrored(MetricLanguage):
    def reset(self, instruction, seed, *, guide=''):
        super().reset(instruction, seed, guide=guide)
        self.commands = [SWAP[c] for c in self.commands]


def trial(world, task, mirror=False):
    policy = (Mirrored if mirror else MetricLanguage)(True)
    result = run_episode(world, task, policy, seed=42, budget=120)
    values = [float(result['stats'][k]) for k in METRICS]
    return result, values


def audit_start(world, task, donors, reference):
    """Leave the evaluation target with the simulator. A donor supplies text only."""
    if not donors or any(d.uid == task.uid or d.scene != task.scene for d in donors):
        raise ValueError('Need distinct same-scene donors excluding the diagonal')
    result, correct = trial(world, task)
    if (reference['uid'] != task.uid or reference['task']['instruction'] != task.instruction
            or [e['action'] for e in result['events']] != [e['action'] for e in reference['events']]
            or not np.allclose(result['positions'], reference['positions'], atol=1e-6, rtol=0.)
            or any(not math.isclose(float(reference['stats'][k]), v, abs_tol=1e-6, rel_tol=0.)
                   for k, v in zip(METRICS, correct))):
        raise ValueError('Direct text replay disagrees with the saved result')
    other = {d.uid: trial(world, replace(task, instruction=d.instruction))[1] for d in donors}
    if len(other) != len(donors):
        raise ValueError('Duplicate donor')
    mirror = trial(world, task, mirror=True)[1]
    side = [trial(world, replace(task, yaw=math.remainder(task.yaw+a, math.tau)))[1]
            for a in (-math.pi/2, math.pi/2)]
    turns = sum(c != 'move_forward' for c in read_commands(task.instruction))
    if not turns and mirror != correct:
        raise ValueError('Mirroring changed a straight command sequence')
    return dict(uid=task.uid, turn_ticks=turns, correct=correct, other=other, mirror=mirror, side=side)


def paired_report(rows):
    """Average alternate instructions within starts before resampling matched scenes."""
    scenes = defaultdict(list)
    for row in rows:
        matrix = np.array([row['correct'], np.mean(list(row['other'].values()), axis=0),
                           row['mirror'], np.mean(row['side'], axis=0)])
        if matrix.shape != (len(ARMS), len(METRICS)) or not np.isfinite(matrix).all():
            raise ValueError('Invalid control metrics')
        scenes[row['uid'].split('/')[0]].append(matrix)
    if not scenes:
        return None
    values = np.stack([np.mean(group, axis=0) for _, group in sorted(scenes.items())])
    macro = {arm: dict(zip(METRICS, means.tolist())) for arm, means in zip(ARMS, values.mean(axis=0))}
    rng = np.random.default_rng(42)
    boot = rng.integers(len(scenes), size=(10000, len(scenes)))
    paired = {}
    for j, label in enumerate(ARMS[1:], 1):
        diff = values[:, 0] - values[:, j]
        interval = np.percentile(diff[boot].mean(axis=1), [2.5, 97.5], axis=0).T
        paired['correct_minus_' + label] = {
            k: dict(delta=float(mean), ci95=ci.tolist() if len(scenes) > 1 else None)
            for k, mean, ci in zip(METRICS, diff.mean(axis=0), interval)}
    return dict(starts=len(rows), scenes=len(scenes), pairs=sum(len(r['other']) for r in rows),
                macro=macro, paired=paired, correct_successes=int(sum(r['correct'][0] for r in rows)))


def summarize(folder):
    rows, config = [], None
    for file in sorted((folder/'scenes').glob('*.json')):
        scene = json.loads(file.read_bytes())
        if config is None:
            config = scene['config']
        group = scene['rows']
        ids = {r['uid'] for r in group}
        if (not group or len(group) != len(ids) or scene['config'] != config or
                any(k.split('/')[0] != file.stem for k in ids) or config['metrics'] != list(METRICS)):
            raise ValueError('Invalid or inconsistent scene payload')
        for row in group:
            if (set(row['other']) != ids - {row['uid']} or not row['other'] or
                    len(row['side']) != 2 or not isinstance(row['turn_ticks'], int) or row['turn_ticks'] < 0):
                raise ValueError('Missing or repeated comparison')
        rows.extend(group)
    ordered = ''.join(uid+'\n' for uid in sorted(r['uid'] for r in rows))
    if not rows or hashlib.sha256(ordered.encode()).hexdigest() != config['sample']:
        raise ValueError('Incomplete control cohort')
    return dict(config=config, all=paired_report(rows),
                turning=paired_report([r for r in rows if r['turn_ticks']]),
                straight=paired_report([r for r in rows if not r['turn_ticks']]))


def generate(args):
    previous = read_arm(args.reference)
    digest = fingerprint(args.episodes)
    sample = hashlib.sha256(''.join(uid+'\n' for uid in sorted(previous)).encode()).hexdigest()
    config = dict(seed=42, budget=120, sample=sample, manifest=digest, metrics=list(METRICS),
                  resamples=10000, bootstrap_seed=42, protocol=1)
    if (args.reference.name != 'metric_text' or any(
            r['config'][k] != v for k, v in dict(seed=42, budget=120, manifest=digest, dataset='gs').items()
            for r in previous.values())):
        raise ValueError('Expected the original GS text-only control')
    grouped = defaultdict(list)
    for task in route_episodes(args.episodes):
        grouped[task.scene].append(task)
    for scene, tasks in sorted(grouped.items()):
        dest = args.output/'scenes'/(scene+'.json')
        if args.resume and dest.exists() and json.loads(dest.read_bytes())['config'] == config:
            continue
        if dest.exists():
            raise ValueError('Control output exists')
        with World(args.sim_python, args.root, scene, gaussian=True, graphics=False) as world:
            cohort = select_tasks(world.sim, tasks)
            if {t.uid for t in cohort} != {u for u in previous if u.startswith(scene+'/')}:
                raise ValueError('Unexpected scene membership')
            rows = [audit_start(world, t, [d for d in cohort if d.uid != t.uid], previous[t.uid]) for t in cohort]
            write_record(dest, dict(config=config, rows=rows))
            print('CHECKED', scene, len(rows), len(rows)**2, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path('data/gs'))
    parser.add_argument('--episodes', type=Path, default=Path('data/gs/val.json.gz'))
    parser.add_argument('--sim-python', type=Path, default=Path('cache/sim/env/bin/python'))
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.reference:
        generate(args)
    report = summarize(args.output)
    write_record(args.output/'summary.json', report)
    print('DONE', report['all']['starts'], report['all']['pairs'], report['all']['correct_successes'])
