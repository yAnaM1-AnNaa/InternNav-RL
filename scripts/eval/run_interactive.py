"""Evaluate deterministic policies on identical interactive starts. No teacher forcing."""
import argparse
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from scripts.eval.interactive_vln import World, landmarks, route_episodes, run_episode, select_tasks


def fingerprint(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            sha.update(chunk)
    return sha.hexdigest()


def write_record(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(record, allow_nan=False, ensure_ascii=False) + '\n', encoding='utf8')
    temp.replace(path)


def flags():
    keys = ('ATTN_IMPLEMENTATION', 'VECTORIZED_VISION', 'VISUAL_HISTORY_MODE',
            'S1_NOISE', 'S1_EULER_STEPS', 'S1_FAST_PATH', 'S1_CUDA_GRAPH', 'S1_RGB_GRAPH',
            'QUERY_ORDER', 'VERIFY_GOAL_DONE', 'MEMORY_ISOLATE', 'MEMORY_GAIN')
    values = {k: os.getenv('INTERNVL_' + k) for k in keys}
    if os.getenv('INTERNVL_PREPROCESS_CACHE'):
        values['PREPROCESS_CACHE'] = os.environ['INTERNVL_PREPROCESS_CACHE']
    return values


def config(args, budget):
    record = dict(protocol=1, dataset=args.dataset, seed=args.seed, budget=budget, model=args.model,
                  manifest=fingerprint(args.episodes), keep_near=args.keep_near, switches=flags())
    if args.adapter:
        record['adapter'] = fingerprint(args.adapter)
    if getattr(args, 'context_tagger', None):
        record['context_tagger'] = fingerprint(args.context_tagger)
    if args.outline_adapter:
        record['outline_adapter'] = fingerprint(args.outline_adapter)
    if args.boundary_model:
        record['boundary_model'] = fingerprint(args.boundary_model)
    if args.after_rank or args.min_start_m:
        record['selection'] = dict(after_rank=args.after_rank, min_start_m=args.min_start_m)
    if args.model:
        record['down_limit'] = args.down_limit
        if args.waypoint_blocks != 1:
            record['waypoint_blocks'] = args.waypoint_blocks
    for key in ('PLANNING_MEMORY_ADAPTER', 'TRAJECTORY_CONFIG'):
        path = os.getenv('INTERNVL_' + key)
        if path:
            record[key] = fingerprint(path)
    return record


def bind_policies(args):
    from scripts.eval.interactive_policy import Hierarchy, Navigation, Straight, load_agent
    from scripts.eval.metric_language import MetricLanguage

    controls = {'stationary': Straight(0), 'forward': Straight(20)}
    if args.dataset == 'gs':
        controls.update(meters=MetricLanguage(False), metric_text=MetricLanguage(True))
    if not set(args.arms) - controls.keys():
        return controls
    if not args.model:
        raise ValueError('Navigation requires --model')
    import torch
    from internnav.model.utils.goal_planner import GoalPlanner

    torch.manual_seed(args.seed)
    agent = load_agent(args.model, args.device)
    nav = Navigation(agent, down_limit=args.down_limit, waypoint_blocks=args.waypoint_blocks)
    planner = None
    outline = None
    if {'lora', 'history_free', 'context'} & set(args.arms):
        if not args.adapter or os.getenv('INTERNVL_GOAL_MODEL') or os.getenv('INTERNVL_GOAL_OUTLINE'):
            raise ValueError('Select the shared navigation model and supply --adapter')
        os.environ['INTERNVL_GOAL_LORA'] = str(args.adapter)
        planner = GoalPlanner(agent)
    if {'outline', 'rewrite'} & set(args.arms):
        from internnav.model.utils.route_outline import OutlinePlanner
        tagger = getattr(args, 'context_tagger', None)
        if bool(args.outline_adapter) == bool(tagger):
            raise ValueError('An outline or rewrite requires exactly one of --outline-adapter and --context-tagger')
        if tagger:
            from internnav.model.utils.tagged_outline import ContextOutline
            generator = ContextOutline(tagger)
        else:
            generator = OutlinePlanner(agent, args.outline_adapter, boundary_model=args.boundary_model)
        outline = SimpleNamespace(uses_outline=True, outline=generator)
    for arm in args.arms:
        if arm not in controls:
            controls[arm] = Hierarchy(nav, arm, outline if arm in ('outline', 'rewrite') else planner)
    return controls


def save_frame(folder, stride):
    def capture(obs, event):
        if obs.rgb is not None and (obs.index % stride == 0 or event['action'] in ('done', 'blocked')
                                    or 'plans' in event['info']):
            from PIL import Image
            folder.mkdir(parents=True, exist_ok=True)
            frame = folder / f'{obs.index:04d}.jpg'
            Image.fromarray(obs.rgb).resize((288, 216)).save(frame, quality=80)
            event['rgb'] = frame.name
    return capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('landmarks', 'gs', 'r2r'), required=True)
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--scenes', nargs='+')
    parser.add_argument('--root', type=Path, required=True, help='Flat directory of navmeshes and stages')
    parser.add_argument('--sim-python', type=Path, default=Path('cache/sim/env/bin/python'))
    parser.add_argument('--model')
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--outline-adapter', type=Path)
    parser.add_argument('--context-tagger', type=Path, help='Split source text without an outline VLM')
    parser.add_argument('--boundary-model', type=Path, help='Select original spans with supervised split weights')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arms', nargs='+', default=['direct'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--limit', type=int, help='Maximum rank within scene, one based inclusive')
    parser.add_argument('--skip', type=int, default=0, help='Skip the first N ranked tasks per scene')
    parser.add_argument('--after-rank', type=int, default=0,
                        help='Exclude earlier ranks in each scene before checking minimum start distance')
    parser.add_argument('--min-start-m', type=float, default=0.,
                        help='Preselect by initial geodesic distance, then apply --skip and --limit')
    parser.add_argument('--budget', type=int)
    parser.add_argument('--keep-near', action='store_true')
    parser.add_argument('--capture-stride', type=int, default=0)
    parser.add_argument('--down-limit', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--waypoint-blocks', type=int, choices=(1, 2), default=1,
                        help='Maximum four-action blocks per pixel plan, with new DiT observations per block')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.context_tagger and (args.outline_adapter or not {'outline', 'rewrite'} & set(args.arms)):
        parser.error('--context-tagger requires an outline or rewrite policy without --outline-adapter')
    if args.boundary_model and (not args.outline_adapter or not {'outline', 'rewrite'} & set(args.arms)):
        parser.error('--boundary-model requires --outline-adapter and an outline or rewrite policy')
    if args.skip < 0 or args.capture_stride < 0 or (args.limit is not None and args.limit <= args.skip):
        parser.error('Invalid range or stride')
    if args.after_rank < 0 or not 0 <= args.min_start_m < math.inf:
        parser.error('Invalid holdout boundary or distance threshold')
    if args.dataset == 'landmarks' and (args.after_rank or args.min_start_m):
        parser.error('Do not filter individual members of a paired landmark task')
    if len(set(args.arms)) != len(args.arms):
        parser.error('Specify distinct arms')
    if 'guide' in args.arms and args.dataset != 'landmarks':
        parser.error('No human guide for this dataset')
    grouped = defaultdict(list)
    paired = args.dataset == 'landmarks'
    for task in (landmarks if paired else route_episodes)(args.episodes):
        grouped[task.scene].append(task)
    if not grouped or (args.scenes and not set(args.scenes).issubset(grouped)):
        parser.error('Unknown or missing scenes')
    budget = args.budget if args.budget is not None else (80 if paired else 120)
    parameters = config(args, budget)
    policies = bind_policies(args)
    graphics = any(policies[arm].needs_rgb for arm in args.arms)
    for scene in sorted(args.scenes or grouped):
        with World(args.sim_python, args.root, scene, gaussian=args.dataset == 'gs',
                   graphics=graphics, device=args.device) as world:
            tasks = select_tasks(world.sim, grouped[scene], limit=args.limit, keep_near=args.keep_near,
                                 unique_routes=args.dataset == 'r2r', after_rank=args.after_rank,
                                 min_start_m=args.min_start_m)[args.skip:]
            print('SCENE', scene, len(tasks), flush=True)
            for rank, task in enumerate(tasks, args.skip+1):
                for arm in args.arms:
                    dest = args.output / arm / scene / f'{task.key}.json'
                    if dest.exists():
                        prev = json.loads(dest.read_bytes())
                        if (args.resume and prev['config'] == parameters and prev['arm'] == arm
                                and prev['task'] == json.loads(json.dumps(asdict(task))) and prev['rank'] == rank):
                            continue
                        raise ValueError(f'Result already exists or configuration mismatch at {dest}')
                    capture = save_frame(dest.with_suffix(''), args.capture_stride) if args.capture_stride else None
                    start = time.monotonic()
                    result = run_episode(world, task, policies[arm], seed=args.seed, budget=budget,
                                         human=arm == 'guide', capture=capture)
                    result.update(arm=arm, config=parameters, rank=rank, elapsed_s=time.monotonic()-start)
                    write_record(dest, result)
                    stats = result['stats']
                    print('EPISODE', task.uid, arm, stats['status'], stats['success'], stats['moves'],
                          round(stats['ne_m'], 2), round(result['elapsed_s'], 2), flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
