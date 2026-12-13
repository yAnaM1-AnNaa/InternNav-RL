"""Evaluate a frozen instruction panel with native Habitat-Lab sensing, actions and measures."""

import argparse
import json
import math
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from internnav.model.utils.visual_history import VisualHistory
from scripts.eval.habitat_lab_bridge import LabBridge, LabLimit
from scripts.eval.history_audit import inspect_history
from scripts.eval.interactive_vln import MOVES, Observation, route_episodes, score
from scripts.eval.route_panel import check_row, read_panel, write_once
from scripts.eval.run_interactive import fingerprint, flags, save_frame, write_record
from scripts.eval.run_route_panel import FEATURES, run_identity, verify_bank

PIN = '094d6be2f9d057e4781a68ae792132895fd4d3d0'
MODES = {
    'matched': dict(history=5, blocks=1, budget=120, blocked_limit=3),
    'extended': dict(history=8, blocks=2, budget=500, blocked_limit=None),
}
NATIVE = dict(lab='0.3.3', simulator='0.3.3', sliding=True, shape=[480, 640], hfov=79, height=1.25,
              forward=.25, turn=15, tilt=15, env_steps=5000, success_m=3.,
              sensors=['instruction_sensor', 'gps_sensor', 'compass_sensor'],
              measures=['distance_to_goal', 'success', 'spl'],
              actions=['stop', 'move_forward', 'turn_left', 'turn_right', 'look_down', 'look_up'])


def verify_catalog(catalog, tasks, scenes, maps):
    """Validate the full public episode set, independent of a particular policy's subcohort."""
    if catalog['configuration'] != NATIVE:
        raise ValueError('Native task configuration changed')
    lookup = {t.uid: t for t in tasks}
    if not lookup:
        raise ValueError('Empty task list')
    checked = set()
    for row in catalog['episodes']:
        t = lookup.pop(row['uid'], None)
        x, y, z, w = row['rotation']
        if (t is None or row['instruction'] != t.instruction or row['route'] != t.route or
                row['start'] != list(t.start) or row['goal'] != list(t.goal) or abs(x)+abs(z) > 1e-5 or
                not math.isclose(2*math.atan2(y, w), t.yaw, abs_tol=1e-7) or t.radius != NATIVE['success_m']):
            raise ValueError('Habitat-Lab loaded a different task')
        if t.scene not in checked:
            for suffix in ('.glb', '.navmesh'):
                path = scenes/'mp3d'/t.scene/(t.scene+suffix)
                if not path.samefile(maps/(t.scene+suffix)):
                    raise ValueError('Different map or navmesh')
            checked.add(t.scene)
    if lookup:
        raise ValueError('Missing Habitat-Lab episodes')


class TrackingPolicy:
    """Follow one direct instruction. Collisions invalidate plans but do not force an early stop."""

    def __init__(self, nav):
        self.nav = nav

    def reset(self, instruction, seed):
        self.instruction = instruction
        self.nav.reset(seed)
        # The default bank caps S2 at five images even when an agent requests eight.
        self.nav.agent._visual_history = VisualHistory(bounded_limit=self.nav.agent.num_history)

    def act(self, obs, down_view):
        info = {}
        action = self.nav.move(obs, self.instruction, down_view, info)
        return ('done' if action == 'stop' else action), info


def verify_measures(row):
    """Habitat supplies the measured values. Check them from the native trace independently."""
    x, y = row['native'], row['stats']
    if (x['stopped'] != (y['status'] == 'done') or x['steps'] != y['moves']+int(x['stopped'])
            or x['camera'] < 0 or x['steps']+x['camera'] > NATIVE['env_steps']):
        raise ValueError('Native step counts do not match the decision log')
    if x['over'] != x['stopped'] and not (x['over'] and y['status'] == 'timeout'
                                          and x['steps']+x['camera'] == NATIVE['env_steps']):
        raise ValueError('Unexpected native termination')
    if not (math.isclose(x['distance_to_goal'], y['ne_m'], abs_tol=1e-5) and
            x['success'] == float(y['success']) and math.isclose(x['spl'], y['spl'], abs_tol=2e-5)):
        raise ValueError('Native DistanceToGoal, Success or SPL disagrees with action trace')


def rollout(lab, task, policy, *, budget, seed=42, capture=None):
    state = lab.reset(task.uid)
    policy.reset(task.instruction, task.seed(seed))
    status = 'timeout'
    events = []
    for index in range(budget):
        if state['over']:
            break
        obs = Observation(state['rgb'], state['pose'], index, state['collided'], state['distance'])
        try:
            action, info = policy.act(obs, lab.down_view)
        except LabLimit:
            break
        event = dict(index=index, pose=obs.pose, action=action, info=info)
        events.append(event)
        if capture is not None:
            capture(obs, event)
        if action in MOVES:
            state = lab.step(action)
            event.update(collided=state['collided'], moved_m=state['distance'])
        else:
            if action == 'done':
                lab.step('stop')
            elif action not in ('blocked', 'invalid_plan'):
                raise ValueError('Unrecognized controller action')
            status = action
            break
    # Absolute coordinates and native measurements are requested only here, after all decisions.
    trace = lab.trace()
    if trace['uid'] != task.uid or (len(events) < budget and status == 'timeout' and not trace['native']['over']):
        raise ValueError('Unexpected rollout identity or incomplete native task')
    path = math.fsum(e.get('moved_m', 0.) for e in events)
    stats = score(trace['distances'], path, status, task.radius)
    stats.update(status=status, moves=len(trace['positions'])-1,
                 forward_moves=sum(e['action'] == 'move_forward' for e in events),
                 blocked_moves=sum(bool(e.get('collided')) for e in events))
    row = dict(task=asdict(task), seed=task.seed(seed), stats=stats, events=events, **trace)
    verify_measures(row)
    return row


def load_policy(args):
    import torch
    from scripts.eval.interactive_policy import Hierarchy, Navigation, load_agent

    torch.manual_seed(42)
    spec = MODES[args.mode]
    agent = load_agent(str(args.model), 'cuda:0')
    agent.num_history = spec['history']
    nav = Navigation(agent, down_limit=3, waypoint_blocks=spec['blocks'])
    return Hierarchy(nav, 'direct') if args.mode == 'matched' else TrackingPolicy(nav)


def check_source(library):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(library), *args], text=True).strip()

    if git('rev-parse', 'HEAD') != PIN or git('status', '--porcelain', '--', '.'):
        raise ValueError('Expected the clean registered Habitat-Lab source checkout')


def settings(args, raw):
    import torch
    import transformers

    runtime = run_identity(args.maps, args.model, dict(torch=str(torch.__version__),
                                                      transformers=transformers.__version__))
    runtime['native_code'] = {s: fingerprint(Path(__file__).with_name(s))
                              for s in ('run_lab_panel.py', 'habitat_lab_bridge.py', 'history_audit.py')}
    return dict(runtime=runtime, native=NATIVE, pin=PIN, mode=args.mode, settings=MODES[args.mode],
                manifest=raw, panel=fingerprint(args.panel), seed=42)


def collect(args, lab, spec, ordered, params, policy):
    saved = reused = 0
    total = len(ordered)
    started = time.monotonic()
    for part, rank, task in ordered:
        dest = args.output/args.mode/task.scene/(task.key+'.json')
        if dest.exists():
            if not args.resume:
                raise FileExistsError(dest)
            r = json.loads(dest.read_bytes())
            check_row(r, task, part, rank, args.mode, params)
            verify_measures(r)
            inspect_history(r, params['history'])
            reused += 1
            continue
        capture = save_frame(dest.with_suffix(''), args.capture_stride) if args.capture_stride else None
        begin = time.monotonic()
        r = rollout(lab, task, policy, budget=params['budget'], capture=capture)
        inspect_history(r, params['history'])
        verify_bank(policy.nav.agent._visual_history, 'bounded')
        if policy.nav.agent.num_history != params['history']:
            raise RuntimeError('History budget changed')
        elapsed = time.monotonic()-begin
        r.update(config=params, arm=args.mode, part=part, rank=rank, elapsed_s=elapsed)
        check_row(json.loads(json.dumps(r, allow_nan=False)), task, part, rank, args.mode, params)
        write_record(dest, r)
        saved += 1
        progress = dict(panel=spec['name'], saved=saved, reused=reused, total=total, part=part,
                        mode=args.mode, uid=task.uid, elapsed_s=time.monotonic()-started, utc=time.time())
        write_record(args.output/'progress.json', progress)
        print('SAVED', saved+reused, total, part, task.uid, args.mode, round(elapsed, 3), flush=True)
        if args.max_new and saved >= args.max_new:
            print('CHECKPOINT', saved, reused, flush=True)
            return
    print('DONE', spec['name'], args.mode, total, 'reused', reused, flush=True)


def execute(args):
    if args.capture_stride < 0 or (args.max_new is not None and args.max_new < 1):
        raise ValueError('Invalid capture stride or subset limit')
    check_source(args.library)
    spec, tasks = read_panel(args.panel, args.episodes)
    ordered = [item for item in tasks if item[0] <= args.through]
    found = {p.parent.name+'/'+p.stem for p in (args.output/args.mode).glob('*/*.json')}
    if found - {task.uid for _, _, task in ordered}:
        raise ValueError('Unexpected native rollout files')
    for k in list(os.environ):
        if k.startswith('INTERNVL_'):
            del os.environ[k]
    os.environ.update({'INTERNVL_'+k: v for k, v in dict(FEATURES, VISUAL_HISTORY_MODE='bounded').items()})
    with LabBridge(args.python, args.library, args.episodes, args.scenes) as lab:
        catalog = lab.catalog()
        verify_catalog(catalog, route_episodes(args.episodes), args.scenes, args.maps)
        print('VERIFIED', len(catalog['episodes']), spec['name'], len(ordered), flush=True)
        if args.audit_only:
            return
        identity = args.output/'identity.json'
        write_once(identity, settings(args, spec['raw']))
        params = dict(protocol=2, dataset='r2r', model=str(args.model), seed=42, manifest=spec['raw'],
                      keep_near=False, down_limit=3, switches=flags(), run=fingerprint(identity),
                      panel=fingerprint(args.panel), **MODES[args.mode])
        write_once(args.output/'policy.json', params)
        policy = load_policy(args)
        print('READY', spec['name'], args.mode, params['run'], flush=True)
        collect(args, lab, spec, ordered, params, policy)


if __name__ == '__main__':
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'episodes', 'panel', 'maps', 'python', 'library', 'scenes', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--mode', required=True, choices=MODES)
    parser.add_argument('--through', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--capture-stride', type=int, default=12)
    parser.add_argument('--max-new', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--audit-only', action='store_true')
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    with (options.output/'.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(options)
