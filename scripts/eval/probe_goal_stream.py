"""Offline integration probe. Run one frozen camera view per episode, with no robot connection.

Uses the trained planner in its deployment model, then exercises the async
agent and S1/S2 handoff. This is an inference throughput probe. No distance,
navigation success, collision labels or real control rates are inferred.
"""
import argparse
import json
import os
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from internnav.agent.internvla_n1_agent_realworld import InternVLAN1AsyncAgent
from internnav.model.utils.goal_planner import GoalPlanner, GoalTask
from scripts.eval.aggregate_navigation import system_metrics


def stream(agent, planner, episode, rgb, ticks):
    agent.reset()
    task = GoalTask(episode['episode_id'], {'goal': episode['goal']})
    start = monotonic()
    task.reset(start)
    # Shape placeholders for the common agent API. The async NextDiT path does
    # not use a depth camera or camera intrinsics to generate its proposals.
    depth = np.zeros(rgb.shape[:2], dtype=np.float32)
    events = []
    decisions = []
    try:
        for _ in range(ticks):
            if task.needs_plan:
                task.plan(planner, rgb)
                if task.completed:
                    break
                decisions.append(task.instruction())
            result = agent.step(rgb, depth, np.zeros(3), task.instruction(), None)
            events.append(result.metrics)
            if result.status in ('cold_start', 'stale_plan'):
                # Count the wait in wall time without spinning on an in-flight plan.
                agent._planner.wait_idle()
            if task.update(monotonic(), stopped=result.status == 'stop', blocked=result.status == 'blocked'):
                if task.completed:
                    break
                agent.reset(preserve_memory=True)
        duration = monotonic() - start
    finally:
        agent.reset()
    row = dict(path_key=episode['episode_id'], scene_id=episode.get('scene_id'), success=None,
               duration_s=duration, system_events=events, issued=decisions, **task.report())
    row['probe_metrics'] = system_metrics(row)[0]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ticks', type=int, default=24)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.ticks < 2:
        parser.error('Need at least two ticks to exercise the handoff')
    os.environ.setdefault('INTERNVL_ATTN_IMPLEMENTATION', 'sdpa')
    torch.manual_seed(args.seed)
    agent = InternVLAN1AsyncAgent(SimpleNamespace(model_path=str(args.model), device=args.device,
                                                resize_w=384, resize_h=384, num_history=5, plan_step_gap=4))
    if agent.model.get_system1_type() != 'nextdit_async':
        raise ValueError('Expected the DualVLN nextdit_async checkpoint')
    planner = GoalPlanner(agent) if os.getenv('INTERNVL_GOAL_MODE') != 'direct' else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as out:
        for line in args.episodes.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            episode = json.loads(line)
            with Image.open(args.episodes.parent / episode['steps'][0]['image']) as image:
                rgb = np.array(image.convert('RGB'))
            row = stream(agent, planner, episode, rgb, args.ticks)
            row.update(protocol='stationary_camera_stream', seed=args.seed, tick_limit=args.ticks)
            row['runtime'] = {key: os.getenv('INTERNVL_' + key) for key in (
                'S1_CUDA_GRAPH', 'S1_RGB_GRAPH', 'S1_FAST_PATH', 'S2_MAX_AGE_MS', 'S2_MAX_AGE_TICKS',
                'TRAJECTORY_CONFIG', 'GOAL_MODE', 'VISUAL_HISTORY_MODE',
            )}
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            out.flush()
            print(row['path_key'], row['goal_status'], row['issued'], row['probe_metrics']['s1_hz'], flush=True)


if __name__ == '__main__':
    main()
