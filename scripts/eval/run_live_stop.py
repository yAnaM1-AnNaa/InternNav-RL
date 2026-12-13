"""Re-run a predeclared set with real image inference, calling the STOP model first.

Launch this file as a script with the frozen navigation checkout on PYTHONPATH.
The files unique to each intervention are identified separately. No trajectory
or selected stop index from a reference run enters the inference loop.
"""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

from scripts.eval.route_panel import read_panel, write_once
from scripts.eval.run_interactive import bind_policies, config, fingerprint
from scripts.eval.run_route_panel import FEATURES, LIMIT, collect, history, run_identity

GATE = Path(__file__).resolve().parents[2]/'internnav/model/utils/early_stop.py'
JOINT = GATE.with_name('joint_stop.py')
POLICY = 'ce1b13a8bd745be60136f315792c30f9d3e9464faa3e8f17958fba23445a8f38'


def wrapper(joint=False):
    path = JOINT if joint else GATE
    spec = importlib.util.spec_from_file_location('frozen_stop_policy', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.JointStop if joint else module.StopBeforeQuery


def subfolder(root, sample, joint):
    return root/'live_stop'/(sample+('_joint' if joint else '_history'))


def selected(tasks, part_number=1):
    groups = defaultdict(list)
    for part, rank, task in tasks:
        if part == part_number:
            groups[task.scene].append((part, rank, task))

    def order(item):
        return hashlib.sha256(('round4-live/'+item[2].uid).encode()).hexdigest()

    strata = [sorted(groups[k], key=order) for k in sorted(groups)]
    subset = [x for group in strata for x in group[:6]]
    rest = [x for group in strata for x in group[6:]]
    if not subset or len({t.uid for p, r, t in subset+rest}) != len(subset+rest):
        raise ValueError('Empty or duplicate route')
    return subset, rest


def read(path):
    return json.loads(path.read_bytes())


def manifest(args):
    parent = args.results/'nav'/args.sample
    path = args.results/'protocol/panels'/(args.sample+'.json')
    prior = read(parent/'identity.json')
    if prior['panel'] != fingerprint(path) or prior['seed'] != 42 or prior['capture'] != 12:
        raise ValueError('Source conditions changed')
    spec, tasks = read_panel(path, args.episodes)
    if spec['name'] != args.sample:
        raise ValueError('Invalid cohort')
    part = 3 if args.joint else 1
    subset, rest = selected(tasks, part)
    source = dict(panel=prior['panel'], strata=[t.uid for _, _, t in subset],
                  remaining=[t.uid for _, _, t in rest], gate_source=fingerprint(GATE),
                  script=fingerprint(Path(__file__)), controller=POLICY, part=part,
                  additional=fingerprint(JOINT) if args.joint else None)
    original = args.results/'live_stop'/args.sample/'manifest.json'
    if not args.joint and original.exists():
        frozen = read(original)
        if any(source[k] != frozen[k] for k in ('panel', 'strata', 'remaining', 'gate_source', 'controller')):
            raise ValueError('Prespecified sample or original gate changed')
    write_once(args.output/'manifest.json', source)
    print('SAMPLE', args.sample, len(subset), len(rest), fingerprint(args.output/'manifest.json'), flush=True)
    return spec, (subset+rest if args.full else subset), prior


def execute(args):
    spec, todo, previous = manifest(args)
    policy_file = args.results/'early_stop/policy.json'
    if fingerprint(policy_file) != POLICY:
        raise ValueError('Changed gate')
    cls = wrapper()
    variant = wrapper(True) if args.joint else None
    if args.dry_run:
        return
    import torch
    import transformers

    for key in list(os.environ):
        if key.startswith('INTERNVL_'):
            del os.environ[key]
    os.environ.update({'INTERNVL_'+k: v for k, v in FEATURES.items()})
    platform = dict(torch=str(torch.__version__), transformers=transformers.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(args.device))
    runtime = run_identity(args.root, Path(args.model), platform)
    if runtime != previous['runtime']:
        raise ValueError('GPU, environment, navigation code, weights or maps differ')
    settings = dict(previous, policies=['bounded'], selection=fingerprint(args.output/'manifest.json'))
    write_once(args.output/'identity.json', settings)
    nav = SimpleNamespace(dataset='r2r', arms=['direct'], episodes=args.episodes, seed=42, keep_near=False,
                          adapter=None, outline_adapter=None, boundary_model=None, after_rank=0, min_start_m=0.,
                          model=args.model, device=args.device, down_limit=3, waypoint_blocks=1)
    with history('bounded'):
        reference = read(args.results/'nav'/args.sample/'policies.json')['bounded']
        base = dict(config(nav, LIMIT), panel=previous['panel'])
        if base != {k: v for k, v in reference.items() if k != 'run'}:
            raise ValueError('Direct policy drift')
        parameters = dict(bounded=dict(base, run=fingerprint(args.output/'identity.json'), early_stop=POLICY))
        write_once(args.output/'policies.json', parameters)
        policy = cls(bind_policies(nav)['direct'], read(policy_file))
        if args.joint:
            policy = variant(policy)
    print('READY', spec['name'], len(todo), parameters['bounded']['run'], flush=True)
    collect(args, spec, todo, parameters, policy)


if __name__ == '__main__':
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ('results', 'episodes', 'root', 'sim-python'):
        parser.add_argument('--'+opt, type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--sample', choices=('pilot', 'held'), required=True)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--joint', action='store_true', help='Apply both gates to the third phrasing')
    parser.set_defaults(seed=42, capture_stride=12, device='cuda:0', modes=['bounded'], max_new=None, resume=True)
    args = parser.parse_args()
    args.output = subfolder(args.results, args.sample, args.joint)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args)
