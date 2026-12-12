"""Summarize episode JSONL and compare navigation runs on matched episodes."""

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean


def number(value, name, *, minimum=0, maximum=math.inf):
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f'{name} must be a finite number in [{minimum}, {maximum}]')
    return value


def count(value, name):
    value = number(value, name)
    if value is not None and int(value) != value:
        raise ValueError(f'{name} must be an integer')
    return None if value is None else int(value)


def flag(value, name):
    if isinstance(value, bool):
        return int(value)
    value = number(value, name, maximum=1)
    if value is not None and value not in (0, 1):
        raise ValueError(f'{name} must be true, false, 0, 1, or null')
    return None if value is None else int(value)


def mean(values):
    return fmean(values) if values else None


def quantile(ordered, probability):
    if not ordered:
        return None
    index = probability * (len(ordered) - 1)
    left, right = math.floor(index), math.ceil(index)
    return ordered[left] + (ordered[right] - ordered[left]) * (index - left)


def series_metrics(metrics, name, values):
    values = sorted(value for value in values if value is not None)
    metrics[f'{name}_mean'] = mean(values)
    metrics[f'{name}_p50'] = quantile(values, 0.50)
    metrics[f'{name}_p95'] = quantile(values, 0.95)


def navigation_metrics(record):
    success = flag(record.get('success'), 'success')
    length = number(record.get('TL'), 'TL')
    shortest = number(record.get('shortest_path_length'), 'shortest_path_length')
    error = record.get('NE')
    oracle = record.get('osr')
    # Older simulator logs use negative sentinel values for these two fields.
    error = number(error, 'NE', minimum=-math.inf)
    oracle = number(oracle, 'osr', minimum=-math.inf, maximum=1)
    spl = None
    ndtw_xy = number(record.get('ndtw_xy'), 'ndtw_xy', maximum=1)
    if success is not None:
        spl = number(record.get('spl'), 'spl', maximum=1)
        if success == 0:
            if spl not in (None, 0):
                raise ValueError('A failed episode cannot have positive SPL')
            spl = 0
        elif spl is None and shortest is not None and length is not None:
            denominator = max(shortest, length)
            spl = shortest / denominator if denominator > 0 else 1.0
    return {
        'success_rate': success,
        'proximity_success_rate': flag(record.get('proximity_success'), 'proximity_success'),
        'stopped_rate': flag(record.get('stopped'), 'stopped'),
        'spl': spl,
        'ndtw_xy': ndtw_xy,
        'sdtw_xy': ndtw_xy * success if ndtw_xy is not None and success is not None else None,
        'navigation_error_m': error if error is not None and error >= 0 else None,
        'oracle_success_rate': flag(oracle, 'osr') if oracle is not None and oracle >= 0 else None,
        'path_length_m': length,
        'shortest_path_length_m': shortest,
    }


def collision_metrics(record):
    collisions = count(record.get('collision_count'), 'collision_count')
    steps = count(record.get('collision_steps'), 'collision_steps')
    observed = count(record.get('observed_steps'), 'observed_steps')
    if steps is not None and observed is not None and steps > observed:
        raise ValueError('collision_steps exceeds observed_steps')
    rate = steps / observed if steps is not None and observed else None
    collided = int(collisions > 0) if collisions is not None else None
    if rate is not None:
        if steps > 0 and collided == 0:
            raise ValueError('collision_count is zero despite collision_steps')
        if collided is None:
            collided = int(steps > 0)
    return {'collision_count': collisions, 'collision_episode_rate': collided, 'collision_step_rate': rate}


def subgoal_metrics(record):
    outcomes = record.get('step_outcomes')
    if outcomes is not None and not isinstance(outcomes, dict):
        raise ValueError('step_outcomes must be an object')
    outcomes = None if outcomes is None else Counter(outcomes.values())
    subgoals = record.get('subgoals')
    if subgoals is not None and not isinstance(subgoals, list):
        raise ValueError('subgoals must be an array')
    known = [flag(subgoal.get('success'), 'subgoals[].success') for subgoal in subgoals or []]
    verified = [value for value in known if value is not None]
    return outcomes, {
        'subgoals_logged': sum(outcomes.values()) if outcomes is not None else None,
        'subgoal_stop_rate': outcomes['stop'] / sum(outcomes.values()) if outcomes else None,
        'subgoal_timeout_rate': (outcomes['step_timeout'] + outcomes['task_timeout']) / sum(outcomes.values())
        if outcomes
        else None,
        'subgoals_annotated': len(verified) if subgoals is not None else None,
        'subgoal_annotation_coverage': len(verified) / len(subgoals) if subgoals else None,
        'subgoal_success_rate': mean(verified),
    }


def system_metrics(record):
    duration = number(record.get('duration_s'), 'duration_s')
    events = record.get('system_events')
    if events is not None and not isinstance(events, list):
        raise ValueError('system_events must be an array')
    metrics = {'duration_s': duration}
    statuses = Counter()
    reasons = Counter()
    s1_ms, s2_ms, s2_age_ms, s2_age_ticks, reuse, blocked, prefix, selector_prefix, risk = ([] for _ in range(9))
    s1_observed = s2_observed = False
    s2_submitted = []
    for event in events or []:
        if event.get('status'):
            statuses[event['status']] += 1
        if event.get('reason'):
            reasons[event['reason']] += 1
        s1_observed |= 's1_ms' in event
        s2_observed |= 's2_completed' in event or 's2_ms' in event
        s1_ms.append(number(event.get('s1_ms'), 's1_ms'))
        if 's2_completed' in event:
            s2_ms.extend(number(job['s2_ms'], 's2_completed[].s2_ms') for job in event['s2_completed'])
        else:
            s2_ms.append(number(event.get('s2_ms'), 's2_ms'))
        if event.get('s2_plan_id') is not None:
            reuse.append(flag(event.get('s2_reused'), 's2_reused'))
        s2_submitted.append(flag(event.get('s2_submitted'), 's2_submitted'))
        s2_age_ms.append(number(event.get('s2_age_ms'), 's2_age_ms'))
        s2_age_ticks.append(count(event.get('s2_age_ticks'), 's2_age_ticks'))
        blocked.append(flag(event.get('blocked'), 'blocked'))
        prefix.append(number(event.get('trajectory_prefix_error_m'), 'trajectory_prefix_error_m'))
        selector_prefix.append(number(event.get('prefix_error_m'), 'prefix_error_m'))
        risk.append(number(event.get('peak_risk'), 'peak_risk', maximum=1))

    episode_prefix = record.get('trajectory_prefix_error_m')
    if episode_prefix is not None:
        prefix = [number(value, 'trajectory_prefix_error_m') for value in episode_prefix]
    for name, values in (
        ('s1_latency_ms', s1_ms),
        ('s2_latency_ms', s2_ms),
        ('s2_age_ms', s2_age_ms),
        ('s2_age_ticks', s2_age_ticks),
        ('trajectory_prefix_error_m', prefix),
        ('selector_prefix_error_m', selector_prefix),
        ('selector_peak_risk', risk),
        ('goal_planning_latency_ms', [number(value, 'planning_ms') for value in record.get('planning_ms') or []]),
    ):
        series_metrics(metrics, name, values)

    submission_flags = [value for value in s2_submitted if value is not None]
    counts = {
        'agent_tick_count': len(events) if events is not None else None,
        's1_inference_count': sum(value is not None for value in s1_ms) if s1_observed else None,
        's2_completion_count': sum(value is not None for value in s2_ms) if s2_observed else None,
        's2_submission_count': sum(submission_flags) if submission_flags else None,
    }
    for frequency, tally in (
        ('agent_tick_hz', 'agent_tick_count'),
        ('s1_hz', 's1_inference_count'),
        ('s2_hz', 's2_completion_count'),
    ):
        metrics[frequency] = counts[tally] / duration if counts[tally] is not None and duration else None
    metrics.update(counts)
    # Keep polling, completed S1 calls and actually returned trajectories distinct.
    labeled = sum(statuses.values())
    metrics['trajectory_output_hz'] = statuses['trajectory'] / duration if labeled and duration else None
    emitted = [event for event in events or [] if event.get('status') == 'trajectory']
    # Source ticks can restart after switching subtasks. Count only plans
    # actually used to issue a trajectory, excluding late and rejected plans.
    used = None
    if labeled and all(event.get('s2_plan_id') is not None for event in emitted):
        used = len({(event.get('s2_generation'), event['s2_plan_id']) for event in emitted})
    metrics['used_s2_plan_count'] = used
    metrics['used_s2_plan_hz'] = used / duration if used is not None and duration else None
    series_metrics(metrics, 'emitted_plan_age_ms', [number(e.get('s2_age_ms'), 's2_age_ms') for e in emitted])
    metrics['stale_plan_rate'] = statuses['stale_plan'] / labeled if labeled else None
    metrics['s2_reuse_rate'] = mean([value for value in reuse if value is not None])
    metrics['selector_blocked_tick_rate'] = mean([value for value in blocked if value is not None])
    metrics['trajectory_prefix_sample_count'] = sum(value is not None for value in prefix) if prefix else None
    return metrics, statuses, reasons


def episode_metrics(record, cluster_key=None):
    if not isinstance(record, dict):
        raise ValueError('Expected an episode object')
    info = record.get('info', {})
    if not isinstance(info, dict):
        raise ValueError('info must be an object')
    fields = {**info, **record}
    key = fields.get('path_key')
    if key is None and fields.get('episode_id') is not None:
        key = str(fields['episode_id'])
        if fields.get('trajectory_id') is not None:
            key = f"{fields['trajectory_id']}_{key}"
    if not isinstance(key, (str, int)) or isinstance(key, bool) or not str(key).strip():
        raise ValueError('Expected a stable path_key or episode_id')
    key = str(key)
    cluster = fields.get(cluster_key) if cluster_key else key
    if not isinstance(cluster, (str, int)) or isinstance(cluster, bool) or not str(cluster).strip():
        raise ValueError(f'Expected a cluster identifier at {cluster_key!r}')
    navigation = navigation_metrics(fields)
    collisions = collision_metrics(fields)
    outcomes, subgoals = subgoal_metrics(fields)
    system, statuses, reasons = system_metrics(fields)
    success = navigation['success_rate']
    goal_status = fields.get('goal_status') or None
    declared_done = int(goal_status == 'declared_done') if goal_status is not None else None
    fail_reason = fields.get('fail_reason') or None
    failure_reason = None
    if success == 0:
        failure_reason = fail_reason if fail_reason not in (None, 'success') else goal_status or 'unspecified'
    metrics = {**navigation, **collisions, **subgoals, **system, 'declared_done_rate': declared_done}
    return {
        'path_key': key,
        'cluster': cluster,
        'metrics': metrics,
        'failure_reason': failure_reason,
        'termination_reason': fail_reason,
        'goal_status': goal_status,
        'subgoal_outcomes': outcomes,
        'system_statuses': statuses,
        'system_reasons': reasons,
    }


def bootstrap(groups, resamples, seed):
    count_groups = len(groups)
    if count_groups < 2 or not resamples:
        return None
    rng = random.Random(seed)
    groups = list(groups.values())
    if all(len(group) == 1 for group in groups):
        values = [group[0] for group in groups]
        draws = [fmean(rng.choices(values, k=count_groups)) for _ in range(resamples)]
    else:
        values = [(sum(group), len(group)) for group in groups]
        draws = []
        for _ in range(resamples):
            draw = rng.choices(values, k=count_groups)
            draws.append(sum(total for total, _ in draw) / sum(size for _, size in draw))
    draws.sort()
    return [quantile(draws, 0.025), quantile(draws, 0.975)]


def summarize_values(values, resamples, seed):
    groups = defaultdict(list)
    for cluster, value in values:
        groups[cluster].append(value)
    return {
        'mean': mean([value for _, value in values]),
        'ci95': bootstrap(groups, resamples, seed),
        'n': len(values),
        'n_clusters': len(groups),
    }


def summarize_variant(episodes, metric_names, resamples, seed):
    rows = [episodes[key] for key in sorted(episodes)]
    failures, termination, goals, subgoals, system, reasons, done_check = (Counter() for _ in range(7))
    for row in rows:
        if row['failure_reason'] is not None:
            failures[row['failure_reason']] += 1
        if row['termination_reason'] is not None:
            termination[row['termination_reason']] += 1
        if row['goal_status'] is not None:
            goals[row['goal_status']] += 1
        if row['goal_status'] == 'declared_done':
            success = row['metrics']['success_rate']
            done_check[{0: 'verified_failure', 1: 'verified_success', None: 'unverified'}[success]] += 1
        subgoals.update(row['subgoal_outcomes'] or {})
        system.update(row['system_statuses'])
        reasons.update(row['system_reasons'])
    statistics = {}
    for name in metric_names:
        values = [(row['cluster'], row['metrics'].get(name)) for row in rows]
        statistics[name] = summarize_values(
            [(cluster, value) for cluster, value in values if value is not None], resamples, seed
        )
    return {
        'episodes': len(rows),
        'metrics': statistics,
        'navigation_failures': failures,
        'termination_reasons': termination,
        'goal_statuses': goals,
        'declared_done_verification': done_check,
        'subgoal_outcomes': subgoals,
        'system_statuses': system,
        'system_reasons': reasons,
    }


def compare_variants(baseline, variant, metric_names, resamples, seed):
    keys = sorted(baseline.keys() & variant.keys())
    for key in keys:
        if baseline[key]['cluster'] != variant[key]['cluster']:
            raise ValueError(f'Conflicting cluster identifiers for paired episode {key!r}')
    statistics = {}
    for name in metric_names:
        pairs = []
        for key in keys:
            reference = baseline[key]['metrics'].get(name)
            estimate = variant[key]['metrics'].get(name)
            if reference is not None and estimate is not None:
                pairs.append((baseline[key]['cluster'], reference, estimate))
        delta = summarize_values([(cluster, value - reference) for cluster, reference, value in pairs], resamples, seed)
        statistics[name] = {
            'delta': delta['mean'],
            'ci95': delta['ci95'],
            'n_pairs': delta['n'],
            'n_clusters': delta['n_clusters'],
            'baseline_mean': mean([reference for _, reference, _ in pairs]),
            'variant_mean': mean([value for _, _, value in pairs]),
        }
    return {
        'matched_episodes': len(keys),
        'baseline_only': sorted(baseline.keys() - variant.keys()),
        'variant_only': sorted(variant.keys() - baseline.keys()),
        'metrics': statistics,
    }


def aggregate(variants, baseline=None, *, resamples=2000, seed=0, cluster_key=None):
    metric_names = sorted(
        {name for episodes in variants.values() for row in episodes.values() for name in row['metrics']}
    )
    return {
        'schema_version': 1,
        'uncertainty': {'bootstrap_resamples': resamples, 'seed': seed, 'cluster_key': cluster_key, 'confidence': 0.95},
        'variants': {
            label: summarize_variant(episodes, metric_names, resamples, seed) for label, episodes in variants.items()
        },
        'baseline': baseline,
        'paired_comparisons': {
            label: compare_variants(variants[baseline], episodes, metric_names, resamples, seed)
            for label, episodes in variants.items()
            if baseline is not None and label != baseline
        },
    }


def load_variants(specs, cluster_key):
    variants = {}
    for spec in specs:
        label, separator, path = spec.partition('=')
        if not separator or not label or not path:
            raise ValueError('--variant must be NAME=EPISODES.jsonl')
        episodes = variants.setdefault(label, {})
        with Path(path).open(encoding='utf-8-sig') as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = episode_metrics(json.loads(line), cluster_key)
                    key = row['path_key']
                    if key in episodes:
                        raise ValueError(f'duplicate episode {key!r} in variant {label!r}')
                    episodes[key] = row
                except (ValueError, TypeError, KeyError, AttributeError) as error:
                    raise ValueError(f'{path}:{line_number}: {error}') from error
    for label, episodes in variants.items():
        if not episodes:
            raise ValueError(f'No episodes for variant {label!r}')
    return variants


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', action='append', required=True, metavar='NAME=EPISODES.jsonl')
    parser.add_argument('--baseline', help='Compare each other variant against this name on matched episodes')
    parser.add_argument('--cluster-key', help='Resample independent scene or route clusters using this field')
    parser.add_argument('--resamples', type=int, default=2000, help='Bootstrap iterations. Set 0 to disable intervals')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, help='Summary JSON path. Defaults to standard output')
    parser.add_argument('--episodes-output', type=Path, help='Optional normalized episode JSONL')
    args = parser.parse_args(argv)
    if args.resamples < 0:
        parser.error('--resamples must be nonnegative')
    try:
        input_paths = {Path(spec.partition('=')[2]).resolve() for spec in args.variant}
        outputs = [path.resolve() for path in (args.output, args.episodes_output) if path is not None]
        if len(outputs) != len(set(outputs)) or input_paths.intersection(outputs):
            raise ValueError('Input logs and output files must have distinct paths')
        variants = load_variants(args.variant, args.cluster_key)
        if args.baseline is not None and args.baseline not in variants:
            raise ValueError(f'Unknown baseline {args.baseline!r}')
        report = aggregate(
            variants, args.baseline, resamples=args.resamples, seed=args.seed, cluster_key=args.cluster_key
        )
        serialized = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        if args.output is None:
            print(serialized)
        else:
            args.output.write_text(serialized + '\n', encoding='utf-8')
        if args.episodes_output is not None:
            with args.episodes_output.open('w', encoding='utf-8') as stream:
                for label, episodes in variants.items():
                    for key in sorted(episodes):
                        stream.write(
                            json.dumps({'variant': label, **episodes[key]}, ensure_ascii=False, allow_nan=False)
                        )
                        stream.write('\n')
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
