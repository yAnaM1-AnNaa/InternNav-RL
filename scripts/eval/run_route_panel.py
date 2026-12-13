"""Run a frozen R2R panel under paired history policies on a single N1 model."""
import argparse
from contextlib import contextmanager
import hashlib
from itertools import groupby
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

from scripts.eval.interactive_vln import World, run_episode
from scripts.eval.route_panel import check_row, read_panel, write_once
from scripts.eval.run_interactive import bind_policies, config, fingerprint, save_frame, write_record

MODES = ('bounded', 'coverage_start', 'coverage', 'coverage_refine', 'coverage_age', 'coverage_guard')
SWITCH = 'INTERNVL_VISUAL_HISTORY_MODE'
FEATURES = dict(ATTN_IMPLEMENTATION='sdpa', VECTORIZED_VISION='1', S1_FAST_PATH='1', S1_RGB_GRAPH='1',
                S1_CUDA_GRAPH='1', S1_EULER_STEPS='4', S1_NOISE='shared', PREPROCESS_CACHE='1',
                QUERY_ORDER='answer_first')
LIMIT = 120


@contextmanager
def history(mode):
    """One synchronous driver. The agent rebuilds its frame bank on each reset."""
    if mode not in MODES:
        raise ValueError(mode)
    old = os.environ.get(SWITCH)
    os.environ[SWITCH] = mode
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(SWITCH, None)
        else:
            os.environ[SWITCH] = old


def verify_bank(bank, mode):
    landmarks = bank.landmarks
    if not bank._bounded:
        raise RuntimeError('Unbounded history')
    if mode == 'bounded' and landmarks is None:
        return
    if (mode in MODES[1:] and landmarks is not None and landmarks.coverage
            and landmarks.keep_start == (mode != 'coverage')
            and landmarks.refine == (mode in ('coverage_refine', 'coverage_age', 'coverage_guard'))
            and landmarks.match_age == (mode in ('coverage_age', 'coverage_guard'))
            and landmarks.guard == (mode == 'coverage_guard')):
        return
    raise RuntimeError('Requested visual history was not active')


def arm_order(modes, task):
    # Counterbalance the first policy in a pair, without using the route length or any outcome.
    return list(reversed(modes)) if int(task.rank[:8], 16) % 2 else list(modes)


def run_identity(root, path, platform):
    """Cache digests of immutable runtime files once per invocation."""
    source = Path(__file__).resolve().parents[2]
    modules = [source/'scripts/eval'/name for name in (
        'run_route_panel.py', 'route_panel.py', 'interactive_vln.py', 'interactive_policy.py',
        'run_interactive.py', 'hab_bridge.py', 'record_irostraj.py')]
    modules.extend(sorted((source/'internnav').rglob('*.py')))
    modules = [p for p in modules if p.is_file()]
    code = hashlib.sha256()
    for p in modules:
        code.update((str(p.relative_to(source)) + ':' + fingerprint(p) + '\n').encode())
    model_files = [p for p in path.iterdir() if p.is_file() and p.suffix in
                   ('.safetensors', '.json', '.txt', '.model', '.jinja')]
    if not any(p.suffix == '.safetensors' for p in model_files):
        raise ValueError('Missing local model weights')
    weights = {p.name: fingerprint(p) for p in sorted(model_files)}
    maps = {p.name: fingerprint(p) for p in sorted(root.glob('*.navmesh'))}
    stages = {p.name: fingerprint(p) for p in sorted(root.glob('*.glb'))}
    return dict(source=code.hexdigest(), weights=weights, navmeshes=maps, scenes=stages, versions=platform)


def collect(args, spec, todo, parameters, policy, factory=World):
    started = time.monotonic()
    reused = completed = 0
    total = len(todo) * len(args.modes)
    for (part, scene), group in groupby(todo, key=lambda x: (x[0], x[2].scene)):
        missing = []
        for stripe, rank, task in group:
            for mode in arm_order(args.modes, task):
                path = args.output / mode / scene / f'{task.key}.json'
                if path.exists():
                    if not args.resume:
                        raise FileExistsError(path)
                    check_row(json.loads(path.read_bytes()), task, part, rank, mode, parameters[mode])
                    reused += 1
                else:
                    missing.append((task, rank, mode, path))
        if not missing:
            continue
        print('PART', part, scene, 'remaining', len(missing), 'reused', reused, flush=True)
        with factory(args.sim_python, args.root, scene, graphics=True, device=args.device) as world:
            for task, rank, mode, path in missing:
                distance = world.sim.geodesic(task.start, task.goal)
                if not math.isfinite(distance) or distance < task.radius:
                    raise ValueError(f'Unexpected start at {task.uid}')
                capture = save_frame(path.with_suffix(''), args.capture_stride) if args.capture_stride else None
                begin = time.monotonic()
                with history(mode):
                    record = run_episode(world, task, policy, seed=args.seed, budget=LIMIT, capture=capture)
                    verify_bank(policy.nav.agent._visual_history, mode)
                elapsed = time.monotonic() - begin
                record.update(arm=mode, part=part, config=parameters[mode], rank=rank, elapsed_s=elapsed)
                check_row(json.loads(json.dumps(record, allow_nan=False)), task, part, rank, mode, parameters[mode])
                if path.exists():
                    raise FileExistsError(path)
                write_record(path, record)
                completed += 1
                progress = dict(panel=spec['name'], total=total, saved=completed, reused=reused, part=part,
                                uid=task.uid, mode=mode, elapsed_s=time.monotonic()-started, utc=time.time())
                write_record(args.output/'progress.json', progress)
                print('SAVED', completed+reused, total, part, task.uid, mode, round(elapsed, 3), flush=True)
                if args.max_new and completed >= args.max_new:
                    print('CHECKPOINT', completed, reused, flush=True)
                    return False
    if completed + reused != total:
        raise RuntimeError('Incomplete panel')
    print('DONE', spec['name'], total, 'reused', reused, flush=True)
    return True


def execute(args):
    import torch
    import transformers

    if (args.max_new is not None and args.max_new < 1 or args.capture_stride < 0
            or len(set(args.modes)) != len(args.modes)):
        raise ValueError('Expected distinct policies and valid capture limits')
    spec, todo = read_panel(args.panel, args.episodes)
    todo = [item for item in todo if item[0] <= args.through]
    expected = {task.uid for _, _, task in todo}
    for mode in args.modes:
        files = {f'{p.parent.name}/{p.stem}' for p in (args.output/mode).glob('*/*.json')}
        if files - expected:
            raise ValueError('Found logs outside this panel')
    for key in list(os.environ):
        if key.startswith('INTERNVL_'):
            del os.environ[key]
    os.environ.update({'INTERNVL_'+name: value for name, value in FEATURES.items()})
    platform = dict(torch=str(torch.__version__), transformers=transformers.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(args.device))
    runtime = run_identity(args.root, Path(args.model), platform)
    settings = dict(runtime=runtime, panel=fingerprint(args.panel), capture=args.capture_stride,
                    policies=args.modes, seed=args.seed)
    write_once(args.output/'identity.json', settings)
    run_id = fingerprint(args.output/'identity.json')
    nav = SimpleNamespace(dataset='r2r', arms=['direct'], episodes=args.episodes, seed=args.seed,
                          keep_near=False, adapter=None, outline_adapter=None, boundary_model=None,
                          after_rank=0, min_start_m=0., model=args.model, device=args.device,
                          down_limit=3, waypoint_blocks=1)
    parameters = {}
    for mode in args.modes:
        with history(mode):
            parameters[mode] = dict(config(nav, LIMIT), panel=settings['panel'], run=run_id)
    write_once(args.output/'policies.json', parameters)
    with history('bounded'):
        policy = bind_policies(nav)['direct']
    print('READY', spec['name'], len(todo), args.modes, run_id, flush=True)
    collect(args, spec, todo, parameters, policy)


if __name__ == '__main__':
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ('panel', 'episodes', 'root', 'sim-python', 'output'):
        parser.add_argument('--'+opt, type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=['bounded', 'coverage_start'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--capture-stride', type=int, default=12)
    parser.add_argument('--max-new', type=int, help='Pause after a fixed number of newly written episodes')
    parser.add_argument('--through', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args)
