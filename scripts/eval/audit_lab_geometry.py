"""Use the isolated Habitat-Lab interpreter to check geometry without a renderer or model.

Reapplying a past action sequence tests the motion and measurement implementation.
It does not simulate the policy reacting to new observations.
"""

import argparse
import gzip
import hashlib
import json
import math
from itertools import groupby
from pathlib import Path

import numpy as np

from scripts.eval.habitat_lab_bridge import build_dataset, key, proprioception


def commands(records, scenarios):
    result = {}
    for name, n in scenarios:
        paths = sorted((records/name/'direct').glob('*/*.json'))
        if len(paths) != n:
            raise ValueError('Use complete development cohorts')
        for p in paths:
            x = json.loads(p.read_bytes())
            if (x['uid'] in result or x['uid'] != p.parent.name+'/'+p.stem or x['arm'] != 'direct' or
                    x['config']['switches']['QUERY_ORDER'] != 'answer_first'):
                raise ValueError('Wrong control or duplicate task')
            result[x['uid']] = x
    return result


def replay(env, old):
    positions = [env.sim.get_agent_state().position.astype(float)]
    blocked = 0
    for event in old['events']:
        action = event['action']
        if action in ('turn_left', 'turn_right', 'move_forward'):
            env.step(action)
            positions.append(env.sim.get_agent_state().position.astype(float))
            if action == 'move_forward':
                blocked += int(env.sim.previous_step_collided)
        elif action == 'done':
            env.step('stop')
        elif action not in ('invalid_plan', 'blocked', 'timeout'):
            raise ValueError('Unexpected action')
    if len(positions) != len(old['positions']) or env.episode_over != (old['stats']['status'] == 'done'):
        raise ValueError('Wrong movement count or STOP')
    metric = env.get_metrics()
    d = np.linalg.norm(np.asarray(positions)-np.asarray(old['positions']), axis=1)
    different = np.flatnonzero(d > .01)
    return dict(moves=len(d)-1, max_drift=float(d.max()), final_drift=float(d[-1]),
                first_cm=int(different[0]) if len(different) else None, contacts=blocked,
                old_contacts=old['stats']['blocked_moves'], old_success=bool(old['stats']['success']),
                success=bool(metric['success']), ne_m=float(metric['distance_to_goal']),
                spl=float(metric['spl']), old_ne_m=old['stats']['ne_m'], final=positions[-1].tolist())


def first_frame(env, episode):
    env.current_episode = episode
    obs = env.reset()
    if 'rgb' in obs or 'depth' in obs or key(env.current_episode) != key(episode):
        raise ValueError('Expected a non-rendering reset of the named task')
    state = env.sim.get_agent_state()
    initial = float(env.get_metrics()['distance_to_goal'])
    target = float(episode.info['geodesic_distance'])
    if not math.isfinite(initial) or initial <= 0 or float(env.get_metrics()['success']) != 0:
        raise ValueError('Unreachable initial condition or STOP leak')
    return dict(distance=initial, raw=target, error=abs(initial-target),
                position_error=math.dist(state.position, episode.start_position),
                relative_error=max(abs(v) for v in proprioception(obs)))


def run(episodes, scenes, sources, sliding):
    import habitat
    import habitat_sim
    from habitat.config import read_write

    cfg, dataset = build_dataset(episodes, scenes, sliding=sliding)
    with read_write(cfg):
        cfg.simulator.agents.main_agent.sim_sensors = {}
    initial, areas, tapes = {}, {}, {}
    subset = [e for e in dataset.episodes if sliding or key(e) in sources]
    # Simulator.reconfigure with destroy=False crashes on a headless, no-sensor scene change.
    for path, group in groupby(sorted(subset, key=key), key=lambda e: e.scene_id):
        dataset.episodes = list(group)
        scene = Path(path).parent.name
        with habitat.Env(config=cfg, dataset=dataset) as env:
            pathfinder = habitat_sim.PathFinder()
            if not pathfinder.load_nav_mesh(str(Path(path).with_suffix('.navmesh'))):
                raise ValueError('Missing original navigation mesh')
            areas[scene] = dict(file=float(pathfinder.navigable_area),
                                loaded=float(env.sim.pathfinder.navigable_area))
            for e in dataset.episodes:
                uid = key(e)
                initial[uid] = first_frame(env, e)
                if uid in sources:
                    tapes[uid] = replay(env, sources[uid])
        print('SCENE', sliding, scene, len(initial), areas[scene], flush=True)
    if tapes.keys() != sources.keys():
        raise ValueError('Missing development commands')
    return dict(initial=initial, areas=areas, tapes=tapes)


def summarize(records):
    values = list(records['tapes'].values())
    return dict(n=len(values), over_cm=sum(v['max_drift'] > .01 for v in values),
                over_meter=sum(v['final_drift'] > 1. for v in values),
                median_final=float(np.median([v['final_drift'] for v in values])),
                max_drift=max(v['max_drift'] for v in values), contacts=sum(v['contacts'] for v in values),
                retained=sum(v['old_success'] and v['success'] for v in values),
                gained=sum(not v['old_success'] and v['success'] for v in values),
                lost=sum(v['old_success'] and not v['success'] for v in values))


def compare_prior(episodes, archive, rows):
    """Compare native distances with the earlier stationary rollout of every physical route."""
    prior = {}
    for file in sorted((archive/'ce_priors/stationary').glob('*/*.json')):
        rec = json.loads(file.read_bytes())
        task = rec['task']
        route = (task['scene'], task['route'])
        if route in prior:
            raise ValueError('Repeated stationary control')
        prior[route] = rec['distances'][0]
    if len(prior) != 613:
        raise ValueError('Missing stationary controls')
    errors = []
    flips = raw_flips = 0
    routes = set()
    for task in json.loads(gzip.decompress(episodes.read_bytes()))['episodes']:
        scene = Path(task['scene_id']).parent.name
        route = (scene, str(task['trajectory_id']))
        r = rows[scene+'/'+str(task['episode_id'])]
        d = prior[route]
        errors.append(abs(r['distance']-d))
        flips += int((d >= 10) != (r['distance'] >= 10))
        raw_flips += int((r['raw'] >= 10) != (r['distance'] >= 10))
        if r['error'] > .01:
            routes.add(route)
    return dict(routes=len(prior), max_prior_error=max(errors), prior_long_flips=flips,
                raw_long_flips=raw_flips, raw_routes_over_cm=len(routes))


def audit(args):
    if hashlib.sha256(args.episodes.read_bytes()).hexdigest() != (
            'd173d8028537f30ab652dc5d24ead737e2b6010b6a4599f974351685710d18e8'):
        raise ValueError('Unexpected raw R2R split')
    dev = commands(args.archive, [('ce_answer', 66), ('ce_extra_answer', 60)])
    out = {}
    for mode in (True, False):
        name = 'sliding' if mode else 'fixed'
        out[name] = run(args.episodes, args.scenes, dev, mode)
        print(name, summarize(out[name]), flush=True)
    rows = out['sliding']['initial']
    if len(rows) != 1839:
        raise ValueError('Missing camera start states')
    measured = list(rows.values())
    areas = out['sliding']['areas']
    summary = dict(comparison=compare_prior(args.episodes, args.archive, rows), scenes=len(areas), episodes=len(rows),
                   max_area_error=max(abs(v['file']-v['loaded']) for v in areas.values()),
                   max_position_error=max(v['position_error'] for v in measured),
                   max_relative_error=max(v['relative_error'] for v in measured),
                   max_geodesic_error=max(v['error'] for v in measured),
                   geodesic_over_cm=sum(v['error'] > .01 for v in measured),
                   comparisons={mode: summarize(result) for mode, result in out.items()})
    gaps = [math.dist(out['sliding']['tapes'][uid]['final'], out['fixed']['tapes'][uid]['final']) for uid in dev]
    summary.update(sliding_final_over_cm=sum(v > .01 for v in gaps), sliding_final_over_m=sum(v > 1. for v in gaps))
    print('GEOMETRY', summary, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(summary=summary, panels=out), allow_nan=False)+'\n', encoding='utf8')
    tmp.replace(args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('episodes', 'scenes', 'archive', 'output'):
        parser.add_argument('--'+option, type=Path, required=True)
    audit(parser.parse_args())
