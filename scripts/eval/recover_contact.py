"""Test a single post-contact turn, with and without a learned route suffix.

Only the pre-trigger actions can be reused. After two failed translations the
simulator produces all further observations. Never compare elapsed times here.
"""
import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from scripts.eval.interactive_policy import Hierarchy, Navigation, load_agent
from scripts.eval.interactive_vln import MOVES, World, route_episodes, run_episode
from scripts.eval.route_progress import progress
from scripts.eval.run_interactive import fingerprint, flags, save_frame, write_record
from scripts.eval.summarize_interactive import check, read_arm


def triggered_prefix(events):
    """Return only commands preceding a new observation after two blocked translations."""
    moves = []
    stalls = 0
    for event in events:
        if stalls == 2:
            return tuple(moves)
        action = event['action']
        if action not in MOVES:
            break
        moves.append(action)
        if action == 'move_forward':
            stalls = stalls + 1 if event['collided'] else 0
    return None


class ContactRecovery:
    """Also usable from the start without any action replay by leaving prefix unset."""
    needs_rgb = True

    def __init__(self, navigation, *, outline=None, lengths=None, prefix=None, tracker=None):
        if (outline is None) != (lengths is None):
            raise ValueError('Specify both the outline planner and the length model')
        if tracker is not None and (outline is None or tracker.lengths != lengths or tracker.mode != 'history'):
            raise ValueError('Use a history tracker trained with the same distance priors')
        self.tracker = tracker
        self.policy = Hierarchy(navigation, 'direct')
        self.outline = outline
        self.lengths = lengths
        self.prefix = prefix

    def reset(self, instruction, seed, *, guide=''):
        self.goal = instruction
        self.seed = seed
        self.policy.reset(instruction, seed)
        if self.tracker is not None:
            self.tracker.reset()
        self.start_image = None
        self.last_action = None
        self.rotation = 'turn_left'
        self.traveled = 0.
        self.stalls = self.turns = 0
        self.trigger = None

    def restart(self, obs, info):
        from internnav.model.utils.route_outline import InvalidOutline

        if self.prefix is not None and obs.index != len(self.prefix):
            raise ValueError('Replayed contact occurred at a different observation')
        self.trigger = obs.index
        text = self.goal
        detail = dict(moved_m=self.traveled, direction=self.rotation, skipped=0)
        if self.outline is not None:
            try:
                steps = self.outline(self.goal, self.start_image)
                info['outline'] = steps
                if self.tracker is None:
                    detail['skipped'] = progress(steps, self.lengths, self.traveled)
                else:
                    prediction = self.tracker.predict(steps)
                    detail['skipped'] = prediction['index']
                    detail['step_probabilities'] = prediction['probabilities']
                text = ' '.join(steps[detail['skipped']:])
            except InvalidOutline:
                info['outline_error'] = True
        detail['instruction'] = text
        info['recovery'] = detail
        self.start_image = None
        self.turns = 3
        self.policy.reset(text, self.seed)
        # Discard old plans and keep both failed translations against the three-strike limit.
        self.policy.stalls = 2

    def act(self, obs, down_view):
        if obs.index == 0 and self.outline is not None:
            self.start_image = obs.rgb.copy()
        info = {}
        if self.trigger is None:
            if self.tracker is not None:
                self.tracker.observe(obs.pose)
            if self.last_action == 'move_forward':
                self.traveled += obs.distance
                self.stalls = self.stalls + 1 if obs.collided else 0
            if self.stalls == 2:
                self.restart(obs, info)
            elif self.prefix is not None:
                if obs.index >= len(self.prefix):
                    raise ValueError('Replayed commands did not produce the expected contact')
                action = self.prefix[obs.index]
                if action not in MOVES:
                    raise ValueError('Expected a motion prefix')
                self.last_action = action
                if action in MOVES[1:]:
                    self.rotation = action
                return action, info
        if self.turns:
            self.policy.nav.observe(obs)
            self.turns -= 1
            info['recovery_turn'] = True
            self.policy.previous = self.rotation
            return self.rotation, info
        action, info = self.policy.act(obs, down_view)
        self.last_action = action
        if action in MOVES[1:]:
            self.rotation = action
        return action, info


def check_prefix(source, branch, cut):
    if (cut >= len(branch['events']) or cut >= len(source['events']) or
            not np.allclose(branch['positions'][:cut+1], source['positions'][:cut+1], atol=1e-5, rtol=0)):
        raise ValueError('Replayed position mismatch')
    for i in range(cut+1):
        old, new = source['events'][i], branch['events'][i]
        if not np.allclose(old['pose'], new['pose'], atol=1e-5, rtol=0):
            raise ValueError('Replayed odometry mismatch')
        if i < cut and (old['action'] != new['action'] or old['collided'] != new['collided']
                        or not math.isclose(old['moved_m'], new['moved_m'], abs_tol=1e-5)):
            raise ValueError('Replayed action or movement mismatch')


def fork(world, source, task, nav, parameters, name, *, planner=None, lengths=None, capture=None, tracker=None):
    prefix = triggered_prefix(source['events'])
    if prefix is None:
        result = deepcopy(source)
        for event in result['events']:
            event.pop('rgb', None)
    else:
        policy = ContactRecovery(nav, prefix=prefix, outline=planner, lengths=lengths, tracker=tracker)
        result = run_episode(world, task, policy, seed=parameters['seed'], budget=parameters['budget'],
                             capture=capture)
        if policy.trigger != len(prefix):
            raise ValueError('Missing recovery attempt')
        check_prefix(source, result, policy.trigger)
        # Keep pre-intervention S2/DiT counts from the original policy. Nothing from its future.
        for i in range(policy.trigger):
            result['events'][i]['info'] = deepcopy(source['events'][i]['info'])
    result.update(arm=name, config=parameters, elapsed_s=0., timing_available=False,
                  rank=source['rank'], intervened=prefix is not None)
    check(result)
    return result


def main():
    import torch
    from internnav.model.utils.route_outline import OutlinePlanner

    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('direct', 'episodes', 'root', 'outline-adapter', 'progress', 'output'):
        parser.add_argument('--' + option, type=Path, required=True)
    parser.add_argument('--sim-python', type=Path, default=Path('cache/sim/env/bin/python'))
    parser.add_argument('--model', required=True)
    parser.add_argument('--matched-outline', type=Path, help='Additional source-preserving LoRA control')
    parser.add_argument('--context-tagger', type=Path, help='Additional CPU word-boundary control')
    parser.add_argument('--step-tracker', type=Path, help='Pair the tagger with a learned progress estimator')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--capture-stride', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.step_tracker and not args.context_tagger:
        parser.error('A tracker requires --context-tagger')
    if args.capture_stride < 0 or args.skip < 0 or (args.limit is not None and args.skip >= args.limit):
        parser.error('Invalid range or image interval')
    reference = read_arm(args.direct, skip=args.skip, limit=args.limit)
    config = next(iter(reference.values()))['config']
    if (args.direct.name != 'direct' or config['manifest'] != fingerprint(args.episodes)
            or config['dataset'] != 'r2r' or config['switches'] != flags()
            or config['model'] != args.model or config.get('waypoint_blocks', 1) != 1):
        raise ValueError('A matching unmodified R2R direct-policy arm is required')
    if ('TRAJECTORY_CONFIG' in config or 'PLANNING_MEMORY_ADAPTER' in config or
            os.getenv('INTERNVL_TRAJECTORY_CONFIG') or os.getenv('INTERNVL_PLANNING_MEMORY_ADAPTER')):
        raise ValueError('Use the original direct trajectory control')
    tasks = {task.uid: task for task in route_episodes(args.episodes)}
    lengths = json.loads(args.progress.read_bytes())['training']
    source_hash = hashlib.sha256()
    grouped = defaultdict(list)
    for uid in sorted(reference):
        row = reference[uid]
        task = tasks[uid]
        if (row['task'] != json.loads(json.dumps(asdict(task))) or task.scene in lengths['scenes']):
            raise ValueError('Unexpected task or training overlap')
        grouped[task.scene].append((task, row))
        source_hash.update(fingerprint(args.direct / task.scene / (task.key + '.json')).encode())
    progress_hash = fingerprint(args.progress)
    torch.manual_seed(config['seed'])
    agent = load_agent(args.model, args.device)
    nav = Navigation(agent, down_limit=config['down_limit'])
    planners = {
        'restart': (None, {}),
        'resume': (OutlinePlanner(agent, args.outline_adapter),
                   dict(outline_adapter=fingerprint(args.outline_adapter), progress=progress_hash)),
    }
    if args.matched_outline:
        planners['matched'] = (OutlinePlanner(agent, args.matched_outline),
                               dict(outline_adapter=fingerprint(args.matched_outline), progress=progress_hash))
    if args.context_tagger:
        from internnav.model.utils.tagged_outline import ContextOutline
        planners['tagger'] = (ContextOutline(args.context_tagger),
                              dict(context_tagger=fingerprint(args.context_tagger), progress=progress_hash))
    if args.step_tracker:
        from internnav.model.utils.step_progress import StepTracker
        tracker = StepTracker.load(args.step_tracker)
        segmenter, params = planners['tagger']
        planners['tracker'] = (segmenter, dict(params, step_tracker=fingerprint(args.step_tracker)))
    for scene in sorted(grouped):
        with World(args.sim_python, args.root, scene, device=args.device) as world:
            for task, source in grouped[scene]:
                for arm, (planner, provenance) in planners.items():
                    params = dict(config, recovery=arm, derived_from='direct',
                                  direct_sha256=source_hash.hexdigest(), **provenance)
                    dest = args.output / arm / scene / (task.key + '.json')
                    if dest.exists():
                        previous = json.loads(dest.read_bytes())
                        check(previous)
                        if (args.resume and previous['config'] == params and previous['rank'] == source['rank']
                                and previous['arm'] == arm and previous['task'] == source['task']):
                            continue
                        raise ValueError(f'Result already exists or configuration mismatch at {dest}')
                    capture = save_frame(dest.with_suffix(''), args.capture_stride) if args.capture_stride else None
                    opts = dict(planner=planner, lengths=lengths['distances']) if planner is not None else {}
                    if arm == 'tracker':
                        opts['tracker'] = tracker
                    row = fork(world, source, task, nav, params, arm, capture=capture, **opts)
                    write_record(dest, row)
                    print('EPISODE', task.uid, arm, row['stats']['status'], row['stats']['success'],
                          row['stats']['moves'], row['intervened'], flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
