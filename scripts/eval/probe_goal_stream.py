"""Offline integration probe with frozen camera views or time-indexed RGB replay.

Uses the trained planner in its deployment model, then exercises the async
agent and S1/S2 handoff. This is an inference throughput probe. No distance,
navigation success, collision labels or real control rates are inferred.
"""
import argparse
import json
import math
import os
from bisect import bisect_right
from hashlib import blake2b
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
from PIL import Image

from internnav.model.utils.goal_planner import GoalPlanner, GoalTask
from scripts.eval.aggregate_navigation import series_metrics, system_metrics


def load_rgb_replay(episode, root, duration_s):
    """Load time_s/image steps with optional planar poses before the measurement clock."""
    timeline = []
    previous = -1
    for step in episode['steps']:
        timestamp = step.get('time_s')
        if (type(timestamp) not in (int, float) or not math.isfinite(timestamp)
                or timestamp < 0 or timestamp <= previous):
            raise ValueError('Replay steps must have finite, nonnegative, strictly increasing time_s values')
        if previous < 0 and timestamp != 0:
            raise ValueError('The first replay step must have time_s=0')
        pose = step.get('pose')
        if pose is not None and (not isinstance(pose, list) or len(pose) != 3
                                 or not all(type(value) in (int, float) and math.isfinite(value) for value in pose)):
            raise ValueError('Replay pose must be null or [x, y, yaw] with finite numbers')
        previous = timestamp
        if duration_s is None or timestamp < duration_s:
            with Image.open(root / step['image']) as image:
                timeline.append((timestamp, np.array(image.convert('RGB')), pose))
    if not timeline:
        raise ValueError('Replay requires at least one RGB step')
    return timeline


def summarize_timing(jobs, events, polls, cutoff):
    completed_reads = {}
    selected_reads = {}
    trajectory_reads = {}
    for event in events:
        generation = event['s2_generation']
        timestamp = event['event_at_s']
        for job in event['s2_completed']:
            completed_reads[generation, job['s2_plan_id']] = timestamp
        key = generation, event['s2_plan_id']
        selected_reads.setdefault(key, timestamp)
        if event['status'] == 'trajectory':
            trajectory_reads.setdefault(key, timestamp)

    measured = {}
    for job in jobs:
        if job['submitted_at_s'] >= cutoff:
            continue
        key = job['s2_generation'], job['s2_plan_id']
        observed = completed_reads.get(key)
        selected = selected_reads.get(key)
        trajectory = trajectory_reads.get(key)
        completed = job.get('completed_at_s', math.inf) < cutoff
        pending = None if observed is not None else ('completed_unread' if completed else 'in_flight')
        source = polls.get(key)
        row = {field: value for field, value in job.items()
               if not field.endswith('_at_s') or value < cutoff}
        if not completed:
            row.pop('s2_ms', None)
            row.pop('outcome', None)
        row.update(completion_read_at_s=observed, first_selected_at_s=selected, first_trajectory_at_s=trajectory,
                   pending_at_end=pending, right_censored=pending is not None,
                   censor_age_ms=None if pending is None else (cutoff - job['captured_at_s']) * 1000,
                   s2_e2e_ms=(job['completed_at_s'] - job['captured_at_s']) * 1000 if completed else None)
        if source is not None:
            row.update(rgb_frame_idx=source['rgb_frame_idx'], rgb_time_s=source['rgb_time_s'],
                       rgb_captured_at_s=source['rgb_captured_at_s'])
        measured[key] = row

    job_fields = ('captured_at_s', 'submitted_at_s', 'started_at_s', 'inference_finished_at_s',
                  'completed_at_s', 's2_e2e_ms')
    for event in events:
        generation = event['s2_generation']
        for completion in event['s2_completed']:
            job = measured.get((generation, completion['s2_plan_id']), {})
            completion.update({field: job[field] for field in job_fields if field in job})
        plan = measured.get((generation, event['s2_plan_id']))
        event['s2_e2e_ms'] = None if plan is None else plan['s2_e2e_ms']
        if plan is not None:
            event['s2_age_ms'] = (event['event_at_s'] - plan['captured_at_s']) * 1000
        rgb_at = None if plan is None else plan.get('rgb_captured_at_s')
        event['sensor_plan_age_ms'] = None if rgb_at is None else (event['event_at_s'] - rgb_at) * 1000
    return list(measured.values())


def interval_metrics(metrics, events, cutoff, duration):
    returns = [event['event_at_s'] for event in events]
    poll_starts = [event['poll_started_at_s'] for event in events]
    replacement_intervals = []
    last_new_plan = {}
    used = set()
    trajectory_times = []
    sensor_ages = []
    coverage_fields = {'trajectory_coverage': 's2_age_ms', 'sensor_coverage': 'sensor_plan_age_ms'}
    coverage_s = {name: {750: 0.0, 1500: 0.0} for name in coverage_fields}
    for event, interval_end in zip(events, returns[1:] + [cutoff]):
        if event['status'] != 'trajectory' or event['s2_plan_id'] is None:
            continue
        now = event['event_at_s']
        trajectory_times.append(now)
        generation = event['s2_generation']
        key = generation, event['s2_plan_id']
        if key not in used:
            if generation in last_new_plan:
                replacement_intervals.append((now - last_new_plan[generation]) * 1000)
            last_new_plan[generation] = now
            used.add(key)
        sensor_ages.append(event.get('sensor_plan_age_ms'))
        for name, field in coverage_fields.items():
            age_ms = event.get(field)
            if age_ms is None:
                continue
            coverage = coverage_s[name]
            for limit_ms in coverage:
                coverage[limit_ms] += max(0, min(interval_end - now, 0.050, (limit_ms - age_ms) / 1000))

    count = len(replacement_intervals)
    metrics.update(s2_replacement_count=count, s2_replacement_hz=count / duration if duration else None)
    series_metrics(metrics, 's2_replacement_interval_ms', replacement_intervals)
    series_metrics(metrics, 'poll_interval_ms', [(b - a) * 1000 for a, b in zip(poll_starts, poll_starts[1:])])
    series_metrics(metrics, 'trajectory_interval_ms',
                   [(b - a) * 1000 for a, b in zip(trajectory_times, trajectory_times[1:])])
    series_metrics(metrics, 'sensor_plan_age_ms', sensor_ages)
    for name, coverage in coverage_s.items():
        for limit_ms, covered in coverage.items():
            metrics[f'{name}_{limit_ms}ms'] = covered / duration if duration else None


def stream(agent, planner, episode, rgb, ticks, *, duration_s=None, max_poll_hz=None, replay=None, seed=42):
    agent.reset()
    task = GoalTask(episode['episode_id'], {'goal': episode['goal']})
    measured = duration_s is not None or max_poll_hz is not None or replay is not None
    replay_times = [] if replay is None else [frame[0] for frame in replay]
    interval = 0 if max_poll_hz is None else 1 / max_poll_hz
    generator = getattr(agent, '_s1_generator', None)
    # Shape placeholders for the common agent API. The async NextDiT path does
    # not use a depth camera or camera intrinsics to generate its proposals.
    depth = np.zeros((rgb if replay is None else replay[0][1]).shape[:2], dtype=np.float32)
    stationary_pose = np.zeros(3)
    events = []
    decisions = []
    goals = []
    polls = {}
    overrun = None
    task_report = None

    def observation(at):
        if replay is None:
            return 0, 0, rgb, stationary_pose
        index = bisect_right(replay_times, at - start) - 1
        return index, *replay[index]

    if measured:
        agent._planner.start_timing_trace()
    start = monotonic()
    task.reset(start)
    deadline = None if duration_s is None else start + duration_s
    next_poll = start
    try:
        while ticks is None or len(events) < ticks:
            now = monotonic()
            wake_at = next_poll if deadline is None else min(next_poll, deadline)
            if now < wake_at:
                sleep(wake_at - now)
                now = monotonic()
            if deadline is not None and now >= deadline:
                break
            if task.needs_plan:
                prior_report = task.report() if deadline is not None else None
                frame_idx, frame_time, view, _ = observation(now)
                task.plan(planner, view)
                ended = monotonic()
                if deadline is not None and ended >= deadline:
                    task_report = prior_report
                    overrun = dict(kind='goal_plan', started_at_s=now, returned_at_s=ended)
                    break
                if measured:
                    goals.append(dict(started_at_s=now, event_at_s=ended, rgb_frame_idx=frame_idx,
                                      rgb_time_s=frame_time, goal_status=task.status, instruction=task.active))
                if task.completed:
                    break
                decisions.append(task.instruction())
            now = monotonic()
            if deadline is not None and now >= deadline:
                break
            frame_idx, frame_time, view, pose = observation(now)
            if depth.shape != view.shape[:2]:
                depth = np.zeros(view.shape[:2], dtype=np.float32)
            noise_seed = None
            if generator is not None:
                payload = json.dumps((seed, episode['episode_id'], len(events))).encode('utf-8')
                noise_seed = int.from_bytes(blake2b(payload, digest_size=8).digest(), 'little')
                generator.manual_seed(noise_seed)
            poll_started = monotonic()
            if deadline is not None and poll_started >= deadline:
                break
            next_poll = poll_started + interval
            result = agent.step(view, depth, pose, task.instruction(), None)
            returned = monotonic()
            event = result.metrics
            if measured:
                event = dict(event, poll_started_at_s=poll_started, event_at_s=returned, elapsed_s=returned - start,
                             rgb_frame_idx=frame_idx, rgb_time_s=frame_time, rgb_captured_at_s=start + frame_time,
                             rgb_pose=None if pose is None else list(pose), noise_seed=noise_seed)
                if event['s2_submitted']:
                    polls[event['s2_generation'], event['observation_idx']] = event
            if deadline is not None and returned >= deadline:
                overrun = dict(kind='agent_poll', started_at_s=poll_started, returned_at_s=returned)
                break
            events.append(event)
            if max_poll_hz is None and result.status in ('cold_start', 'stale_plan'):
                # Preserve blocking polls, with a bounded wait inside a fixed window.
                if deadline is None:
                    agent._planner.wait_idle()
                else:
                    agent._planner.wait_idle(timeout=max(0, deadline - monotonic()))
            now = monotonic()
            if deadline is not None and now >= deadline:
                break
            if task.update(now, stopped=result.status == 'stop', blocked=result.status == 'blocked'):
                if task.completed:
                    break
                reset_started = monotonic()
                agent.reset(preserve_memory=True)
                reset_finished = monotonic()
                if deadline is not None and reset_finished >= deadline:
                    overrun = dict(kind='subtask_reset', started_at_s=reset_started, returned_at_s=reset_finished)
                    break
        active_ended = monotonic()
        if deadline is not None:
            remaining = deadline - monotonic()
            if remaining > 0:
                sleep(remaining)
        cutoff = monotonic() if deadline is None else deadline
        duration = cutoff - start if duration_s is None else duration_s
    finally:
        try:
            if measured:
                jobs = agent._planner.end_timing_trace()
                drain_started = monotonic()
                agent._planner.wait_idle()
                drain_finished = monotonic()
        finally:
            agent.reset()
    row = dict(path_key=episode['episode_id'], scene_id=episode.get('scene_id'), success=None,
               duration_s=duration, system_events=events, issued=decisions, **(task_report or task.report()))
    if measured:
        jobs = summarize_timing(jobs, events, polls, cutoff)
        reference_duration = episode.get('reference_duration_s')
        if reference_duration is None and episode.get('steps'):
            reference_duration = episode['steps'][-1].get('time_s')
        row.update(window_started_at_s=start, window_ended_at_s=cutoff,
                   window_active_ended_at_s=active_ended, reference_duration_s=reference_duration,
                   drain_started_at_s=drain_started, drain_finished_at_s=drain_finished,
                   drain_wait_s=drain_finished - drain_started,
                   window_overrun=overrun, goal_events=goals, s2_jobs=jobs, max_poll_hz=max_poll_hz,
                   s2_pending_at_end={state: sum(job['pending_at_end'] == state for job in jobs)
                                      for state in ('in_flight', 'completed_unread')})
    row['probe_metrics'] = system_metrics(row)[0]
    if measured:
        row['probe_metrics'].update(s2_window_submission_count=len(jobs),
                                    s2_window_completion_count=sum('completed_at_s' in job for job in jobs))
        series_metrics(row['probe_metrics'], 's2_e2e_ms',
                       [job['s2_e2e_ms'] for job in jobs if not job['right_censored']])
        interval_metrics(row['probe_metrics'], events, cutoff, duration)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument('--ticks', type=int, help='Maximum number of polls (default: 24)')
    budget.add_argument('--duration-s', type=float, help='Fixed wall-clock observation window per episode')
    parser.add_argument('--max-poll-hz', type=float, help='Maximum frequency of S1/agent polls')
    parser.add_argument('--replay-rgb', action='store_true', help='Replay time_s/image steps with optional [x, y, yaw] poses')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    ticks = 24 if args.ticks is None and args.duration_s is None else args.ticks
    if ticks is not None and ticks < 2:
        parser.error('Need at least two ticks to exercise the handoff')
    for flag, value in (('--duration-s', args.duration_s), ('--max-poll-hz', args.max_poll_hz)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f'{flag} must be finite and positive')

    import torch

    from internnav.agent.internvla_n1_agent_realworld import InternVLAN1AsyncAgent

    os.environ.setdefault('INTERNVL_ATTN_IMPLEMENTATION', 'sdpa')
    torch.manual_seed(args.seed)
    agent = InternVLAN1AsyncAgent(SimpleNamespace(model_path=str(args.model), device=args.device,
                                                resize_w=384, resize_h=384, num_history=5, plan_step_gap=4))
    agent._s1_generator = torch.Generator(device=agent.device)
    if agent.model.get_system1_type() != 'nextdit_async':
        raise ValueError('Expected the DualVLN nextdit_async checkpoint')
    planner = GoalPlanner(agent) if os.getenv('INTERNVL_GOAL_MODE') != 'direct' else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as out:
        for line in args.episodes.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            episode = json.loads(line)
            replay = None
            rgb = None
            if args.replay_rgb:
                replay = load_rgb_replay(episode, args.episodes.parent, args.duration_s)
            else:
                with Image.open(args.episodes.parent / episode['steps'][0]['image']) as image:
                    rgb = np.array(image.convert('RGB'))
            row = stream(agent, planner, episode, rgb, ticks, duration_s=args.duration_s,
                         max_poll_hz=args.max_poll_hz, replay=replay, seed=args.seed)
            row.update(protocol='timestamped_rgb_stream' if args.replay_rgb else 'stationary_camera_stream',
                       seed=args.seed, tick_limit=ticks)
            row['runtime'] = {key: os.getenv('INTERNVL_' + key) for key in (
                'PREPROCESS_CACHE', 'STREAM_CORRECTION',
                'S1_CUDA_GRAPH', 'S1_RGB_GRAPH', 'S1_FAST_PATH', 'S2_MAX_AGE_MS', 'S2_MAX_AGE_TICKS',
                'TRAJECTORY_CONFIG', 'GOAL_MODE', 'VISUAL_HISTORY_MODE', 'VECTORIZED_VISION',
                'S1_EULER_STEPS', 'S1_NOISE', 'QUERY_ORDER', 'ANSWER_CACHE', 'ENABLE_ANCHOR_PREFIX_CACHE',
                'MEMORY_ISOLATE', 'MEMORY_GAIN', 'PLANNING_MEMORY_ADAPTER', 'SNAPSHOT_HISTORY',
            )}
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            out.flush()
            print(row['path_key'], row['goal_status'], row['issued'], row['probe_metrics']['s1_hz'], flush=True)


if __name__ == '__main__':
    main()
