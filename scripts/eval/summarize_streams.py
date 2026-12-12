"""Summarize fixed-duration probe_goal_stream JSONL runs on matched episodes."""

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

if __package__:
    from .aggregate_navigation import bootstrap, mean, number, series_metrics
else:
    from aggregate_navigation import bootstrap, mean, number, series_metrics


WINDOW_TOLERANCE_S = 1e-6
TRAJECTORY_HOLD_S = 0.05
COVERAGE_LIMITS_MS = (750, 1500)


def _json_rows(path):
    with path.open(encoding='utf-8-sig') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('expected a JSON object')
            except ValueError as error:
                raise ValueError(f'{path}:{line_number}: {error}') from error
            yield line_number, row


def _identifier(value, field):
    if type(value) not in (int, str) or not str(value).strip():
        raise ValueError(f'{field} must identify an episode or scene')
    return str(value)


def _episode_id(row):
    return _identifier(row.get('path_key', row.get('episode_id')), 'path_key or episode_id')


def _reference_durations(path):
    durations = {}
    for line_number, row in _json_rows(path):
        try:
            key = _episode_id(row)
            if key in durations:
                raise ValueError(f'duplicate episode {key!r}')
            duration = row.get('reference_duration_s')
            if duration is None and row.get('steps'):
                duration = row['steps'][-1].get('time_s')
            durations[key] = number(duration, 'reference_duration_s')
        except (ValueError, TypeError, AttributeError, KeyError) as error:
            raise ValueError(f'{path}:{line_number}: {error}') from error
    return durations


def _timestamp(row, field):
    return number(row[field], field, minimum=-math.inf)


def _source_frame(row):
    index = row.get('rgb_frame_idx')
    if index is not None:
        return ('index', index)
    time = row.get('rgb_time_s')
    return ('time', time) if time is not None else None


def _plan_key(row):
    plan_id = row.get('s2_plan_id')
    return None if plan_id is None else (row['s2_generation'], plan_id)


def _window_events(events, start, end):
    previous = start
    for event in events:
        timestamp = _timestamp(event, 'event_at_s')
        if timestamp is None or timestamp < previous:
            raise ValueError('events must be in chronological order within the window')
        previous = timestamp
        if timestamp < end:
            yield timestamp, event


def _recorded_age(event, field, job, time, start):
    age = number(event.get(field), field)
    if age is not None:
        return age
    if field == 's2_age_ms':
        captured = job.get('captured_at_s')
    else:
        captured = job.get('rgb_captured_at_s')
        if captured is None and job.get('rgb_time_s') is not None:
            captured = start + job['rgb_time_s']
    return None if captured is None else number((time - captured) * 1000, field)


def _output_metrics(events, jobs, start, cutoff, active_end, duration):
    sources = {'trajectory_rgb': set(), 's2_source_rgb': set()}
    ages = {'trajectory_coverage': [], 'sensor_coverage': []}
    covered = {name: dict.fromkeys(COVERAGE_LIMITS_MS, 0.0) for name in ages}
    last_new_plan, used_plans = {}, set()
    trajectory_times, replacement_intervals = [], []
    for (time, event), (next_time, _) in zip(events, events[1:] + [(cutoff, None)]):
        if event['status'] != 'trajectory':
            continue
        trajectory_times.append(time)
        key = _plan_key(event)
        job = jobs.get(key, {})
        sources['trajectory_rgb'].add(_source_frame(event))
        sources['s2_source_rgb'].add(_source_frame(job))
        if key is not None and key not in used_plans:
            generation = key[0]
            if generation in last_new_plan:
                replacement_intervals.append((time - last_new_plan[generation]) * 1000)
            last_new_plan[generation] = time
            used_plans.add(key)

        for name, field in (('trajectory_coverage', 's2_age_ms'), ('sensor_coverage', 'sensor_plan_age_ms')):
            age = _recorded_age(event, field, job, time, start)
            ages[name].append(age)
            if age is not None:
                held_for = min(next_time - time, active_end - time, TRAJECTORY_HOLD_S)
                for limit in COVERAGE_LIMITS_MS:
                    covered[name][limit] += max(0.0, min(held_for, (limit - age) / 1000))

    replacement_count = len(replacement_intervals)
    metrics = {
        'trajectory_output_hz': len(trajectory_times) / duration,
        's2_replacement_hz': replacement_count / duration,
        's2_replacement_hz_after_first': (
            replacement_count / (cutoff - trajectory_times[0]) if trajectory_times else None
        ),
    }
    counts = {'trajectory_outputs': len(trajectory_times), 's2_replacements': replacement_count}
    for name, frames in sources.items():
        counts[f'distinct_{name}_frames'] = None if None in frames else len(frames)
        metrics[f'distinct_{name}_output_hz'] = None if None in frames else len(frames) / duration
    for name, durations in covered.items():
        for limit, seconds in durations.items():
            metrics[f'{name}_{limit}ms'] = None if None in ages[name] else seconds / duration
    counts['sensor_age_samples'] = sum(age is not None for age in ages['sensor_coverage'])
    series_metrics(metrics, 'sensor_plan_age_ms', ages['sensor_coverage'])
    series_metrics(metrics, 's2_replacement_interval_ms', replacement_intervals)
    intervals = [(after - before) * 1000 for before, after in zip(trajectory_times, trajectory_times[1:])]
    series_metrics(metrics, 'trajectory_interval_ms', intervals)
    return metrics, counts


def _analyze(row, reference):
    duration = number(row['duration_s'], 'duration_s')
    start, cutoff = (_timestamp(row, field) for field in ('window_started_at_s', 'window_ended_at_s'))
    if (row.get('tick_limit') is not None or not duration or start is None or cutoff is None or
            not math.isclose(cutoff - start, duration, rel_tol=0, abs_tol=WINDOW_TOLERANCE_S)):
        raise ValueError('expected a fixed-duration probe window (--duration-s)')
    logged_reference = number(row.get('reference_duration_s'), 'reference_duration_s')
    if reference is not None and logged_reference is not None:
        if not math.isclose(reference, logged_reference, rel_tol=0, abs_tol=WINDOW_TOLERANCE_S):
            raise ValueError('reference_duration_s differs from the episodes manifest')
    if reference is None:
        reference = logged_reference

    events = list(_window_events(row['system_events'], start, cutoff))
    jobs = {}
    for job in row['s2_jobs']:
        if start <= _timestamp(job, 'submitted_at_s') < cutoff:
            key = _plan_key(job)
            if key is None or key in jobs:
                raise ValueError('expected unique submitted S2 job identifiers')
            jobs[key] = job
    completed = sum('completed_at_s' in job and start <= _timestamp(job, 'completed_at_s') < cutoff
                    for job in jobs.values())

    goal_status = row['goal_status']
    stop_outputs = sum(event['status'] == 'stop' for _, event in events)
    direct_stop = row.get('goal_mode') == 'direct' and (goal_status == 'declared_done' or stop_outputs > 0)
    state = 'stopped' if direct_stop else goal_status
    active_end = number(row.get('window_active_ended_at_s'), 'window_active_ended_at_s', minimum=start)
    active_end_source = 'recorded'
    if active_end is None:
        active_end_source = 'fixed_cutoff'
        active_end = cutoff
        if goal_status != 'running':
            timestamps = [time for time, _ in _window_events(row.get('goal_events', []), start, cutoff)]
            if events:
                timestamps.append(events[-1][0])
            if timestamps:
                active_end_source = 'terminal_event'
                active_end = max(timestamps)
    active_end = min(active_end, cutoff)
    if events and events[-1][0] > active_end:
        raise ValueError('system event follows the active window end')
    early = active_end < cutoff - WINDOW_TOLERANCE_S
    reference_exceeds_window = None if reference is None else reference > duration + WINDOW_TOLERANCE_S

    metrics, counts = _output_metrics(events, jobs, start, cutoff, active_end, duration)
    counts.update(s1_inferences=sum(event.get('s1_ms') is not None for _, event in events),
                  s2_submissions=len(jobs), s2_completions=completed,
                  stop_outputs=stop_outputs)
    metrics.update(
        s1_hz=counts['s1_inferences'] / duration,
        s2_completion_rate=completed / len(jobs) if jobs else None,
        window_ended_early_rate=int(early),
        stopped_rate=int(state == 'stopped'),
        running_rate=int(state == 'running'),
        premature_stop_rate=int(state == 'stopped') if reference_exceeds_window else None,
    )
    return {
        'scene_id': _identifier(row.get('scene_id'), 'scene_id'),
        'protocol': row.get('protocol'),
        'duration_s': duration,
        'active_duration_s': active_end - start,
        'active_end_source': active_end_source,
        'reference_duration_s': reference,
        'reference_exceeds_window': reference_exceeds_window,
        'goal_status': goal_status,
        'task_state': state,
        'window_ended_early': early,
        'premature_stop': bool(metrics['premature_stop_rate']) if reference_exceeds_window else None,
        'counts': counts,
        'metrics': metrics,
    }


def _load_group(path, warmup, references):
    skipped, rows = [], {}
    for index, (line_number, row) in enumerate(_json_rows(path)):
        try:
            if index < warmup:
                skipped.append(row.get('path_key', row.get('episode_id')))
                continue
            key = _episode_id(row)
            if key in rows:
                raise ValueError(f'duplicate retained episode {key!r}')
            rows[key] = _analyze(row, references.get(key))
        except (ValueError, TypeError, AttributeError, KeyError) as error:
            raise ValueError(f'{path}:{line_number}: {error}') from error
    if not rows:
        raise ValueError(f'{path} has no measured episodes after removing {warmup} warmup records')
    return rows, skipped


def _macro(rows, metric_names, *, paired=None, resamples=0, seed=0):
    results = {}
    for metric in metric_names:
        by_scene = defaultdict(list)
        for key, row in rows.items():
            first = row['metrics'][metric]
            second = paired[key]['metrics'][metric] if paired is not None else None
            if first is not None and (paired is None or second is not None):
                by_scene[row['scene_id']].append((first, second))
        scene_means = [mean([first for first, _ in by_scene[scene]]) for scene in sorted(by_scene)]
        support = dict(n_episodes=sum(len(pairs) for pairs in by_scene.values()), n_scenes=len(by_scene))
        if paired is None:
            results[metric] = {'mean': mean(scene_means), **support}
            continue
        variant_means = [mean([second for _, second in by_scene[scene]]) for scene in sorted(by_scene)]
        deltas = {scene: [value - baseline] for scene, baseline, value in
                  zip(sorted(by_scene), scene_means, variant_means)}
        results[metric] = {
            'baseline_mean': mean(scene_means), 'variant_mean': mean(variant_means),
            'delta': mean([value[0] for value in deltas.values()]),
            'ci95': bootstrap(deltas, resamples, seed), **support,
        }
    return results


def _check_pair(key, first, second):
    if first['scene_id'] != second['scene_id']:
        raise ValueError(f'conflicting scenes for paired episode {key!r}')
    for field in ('duration_s', 'reference_duration_s'):
        a, b = first[field], second[field]
        if a is not None and b is not None and not math.isclose(a, b, rel_tol=0, abs_tol=WINDOW_TOLERANCE_S):
            raise ValueError(f'conflicting {field} for paired episode {key!r}')


def summarize(inputs, *, warmup=1, episodes=None, resamples=2000, seed=0):
    """Average episode metrics within scenes and resample paired scene differences."""
    if type(warmup) is not int or warmup < 0 or type(resamples) is not int or resamples < 0:
        raise ValueError('warmup and bootstrap resamples must be nonnegative integers')
    paths = [Path(path) for path in inputs]
    if not paths or len({path.resolve() for path in paths}) != len(paths):
        raise ValueError('specify distinct input files')
    references = {} if episodes is None else _reference_durations(Path(episodes))
    stems = Counter(path.stem for path in paths)
    groups = {}
    for path in paths:
        rows, skipped = _load_group(path, warmup, references)
        label = path.stem if stems[path.stem] == 1 else str(path.resolve())
        groups[label] = {'input': str(path), 'warmup_episode_ids': skipped, 'episodes': rows}

    shared = sorted(set.intersection(*(set(group['episodes']) for group in groups.values())))
    first_group = next(iter(groups.values()))
    first_row = next(iter(first_group['episodes'].values()))
    metrics = sorted(first_row['metrics'])
    comparisons = []
    for (baseline, left), (variant, right) in combinations(groups.items(), 2):
        a, b = left['episodes'], right['episodes']
        paired = sorted(a.keys() & b.keys())
        for key in paired:
            _check_pair(key, a[key], b[key])
        comparisons.append({
            'baseline': baseline, 'variant': variant, 'matched_episode_ids': paired,
            'baseline_only_episode_ids': sorted(a.keys() - b.keys()),
            'variant_only_episode_ids': sorted(b.keys() - a.keys()),
            'metrics': _macro({key: a[key] for key in paired}, metrics, paired=b, resamples=resamples, seed=seed),
        })
    for group in groups.values():
        rows = group['episodes']
        group['scene_macro'] = _macro(rows, metrics)
        group['matched_scene_macro'] = _macro({key: rows[key] for key in shared}, metrics)

    return {
        'schema_version': 1, 'warmup_per_input': warmup, 'matched_episode_ids': shared,
        'bootstrap_resamples': resamples, 'bootstrap_seed': seed,
        'definitions': {
            'window': 'Use the full fixed window, including startup and time after early exit. Exclude returns at or after cutoff.',
            'distinct_trajectory_rgb_output_hz': 'Count each RGB frame used by a trajectory return once per episode.',
            'distinct_s2_source_rgb_output_hz': 'Count each camera frame that sourced an S2 plan used by a trajectory once per episode.',
            'sensor_plan_age_ms': 'Age since capture of the camera frame that sourced the selected S2 plan, at each trajectory return.',
            'coverage': 'A trajectory covers time until the next return, active window end, 50 ms hold, or age limit, whichever comes first. Sensor coverage ages from camera capture. Trajectory coverage ages from S2 acquisition.',
            's2_replacements': 'Count the first trajectory of each new S2 plan after the first plan used in each generation. Post-first rate uses the remaining fixed window after the first trajectory.',
            's2_completion_rate': 'Count S2 jobs completed before cutoff, including unread jobs, divided by in-window submissions.',
            'premature_stop_rate': 'A task stopped by STOP among episodes whose reference duration exceeds the fixed window. Local STOPs followed by continued task execution leave the task running.',
            'aggregation': 'Mean episode metrics within each scene and weight scenes equally. Each pair uses its shared episodes with values in both groups and bootstraps scene differences.',
        },
        'groups': groups, 'paired_comparisons': comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, nargs='+', required=True, help='One JSONL file per run group')
    parser.add_argument('--warmup', type=int, default=1, help='Leading records to remove in each input (default: 1)')
    parser.add_argument('--episodes', type=Path, help='Replay episodes JSONL for reference durations in older logs')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resamples', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    try:
        report = summarize(args.input, warmup=args.warmup, episodes=args.episodes,
                           resamples=args.resamples, seed=args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
