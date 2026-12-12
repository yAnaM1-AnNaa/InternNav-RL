"""Build an aggregate-only record from the original per-experiment reports.

Run in the research checkout with --root results/dualvln. Raw datasets, images,
instructions, absolute machine paths, credentials and weights stay out of Git.
"""
import argparse
import hashlib
import json
from pathlib import Path


def pick(item, keys):
    return {k: item[k] for k in keys}


def conditions(data, *, mode=None):
    if mode:
        chosen = [c for c in data['conditions'] if c['mode'] == mode]
        paired = [p for p in data['comparisons'] if p['baseline']['mode'] == p['comparison']['mode'] == mode]
        metrics = ('early_stop_rate', 'first_done_at_endpoint_rate', 'next_direction_accuracy', 'next_token_f1')
    else:
        chosen = data['conditions']
        paired = data['comparisons']
        metrics = ('endpoint_done_rate', 'failure_done_rate', 'failure_pair_correct_rate')
    if len(chosen) != 2 or len(paired) != 1:
        raise ValueError('Expected one supervised and one contrastive condition')
    comparison = paired[0]
    for idx, key in enumerate(('baseline', 'comparison')):
        name = comparison[key]
        if chosen[idx]['adapter'] != (name['adapter'] if isinstance(name, dict) else name):
            raise ValueError('Pairing mismatch')
    if chosen[0]['routes'] != chosen[1]['routes'] or chosen[0]['scenes'] != chosen[1]['scenes']:
        raise ValueError('Inconsistent denominators')
    return dict(routes=chosen[0]['routes'], scenes=chosen[0]['scenes'],
                supervised=pick(chosen[0]['route_macro'], metrics), paired=pick(chosen[1]['route_macro'], metrics),
                comparisons=pick(comparison['metrics'], metrics))


def trajectories(positions, turns):
    result = {}
    for report, stratum, metric in [
        (positions, 'all', 'prefix_error_m'), (positions, 'all', 'expert_error_m'),
        (turns, 'turn', 'abs_heading_error_deg'),
    ]:
        if report['only_a_routes'] or report['only_b_routes']:
            raise ValueError('Incomplete trajectory pairing')
        row = report['strata'][stratum][metric]
        diffs = row['paired_differences'] if report is turns else row['differences']
        result[metric] = dict(n=row.get('matched_samples', row.get('matched_frames')),
                              routes=row['matched_routes'], scenes=row['matched_scenes'],
                              means=row['means'],
                              vs_ten=diffs['b_adaptive_prefix_minus_a_default_mean'],
                              vs_four_shared=diffs['b_adaptive_prefix_minus_b_default_mean'])
    return result


def interactive(data):
    if (data['episodes'] <= 0 or sum(data['scene_sizes'].values()) != data['episodes'] or
            len(data['scene_sizes']) != data['scenes'] or min(data['scene_sizes'].values()) <= 0):
        raise ValueError('Incorrect scene or episode counts')
    if data['reference'] not in data['arms'] or set(data['paired']) != set(data['arms']) - {data['reference']}:
        raise ValueError('Every alternative must be paired with the reference')
    scores = {}
    for alias, report in data['arms'].items():
        if (sum(report['statuses'].values()) != data['episodes'] or
                not 0 <= report['successes'] <= report['statuses'].get('done', 0)):
            raise ValueError('Not all episodes were accounted for')
        scores[alias] = pick(report, ('successes', 'statuses', 'pairs', 'macro'))
        scores[alias]['policy'] = report['policy']
        scores[alias]['config'] = {k: v for k, v in report['config'].items() if k != 'model'}
        if 'recovery' in report:
            scores[alias]['recovery'] = report['recovery']
        if 'triggers' in report:
            scores[alias].update(pick(report, ('triggers', 'failures_at_trigger')))
    for alias, row in data['paired'].items():
        delta = scores[alias]['successes'] - scores[data['reference']]['successes']
        if delta != row['gained'] - row['lost']:
            raise ValueError('Inconsistent number of gains or losses')
    keys = ('success', 'spl', 'ne_m', 'oracle_success')
    keys += tuple(k for k in ('strict_1m', 's2') if k in scores[data['reference']]['macro'])
    if 'reference_paths' in data:
        keys += ('ndtw', 'sdtw')
    paired = {k: dict(gained=v['gained'], lost=v['lost'],
                      **{m: dict(delta=v['difference'][m], ci95=v['ci95'][m])
                         for m in keys})
              for k, v in data['paired'].items()}
    metadata = {k: data[k] for k in ('reference_paths', 'bootstrap', 'min_start_m', 'uid_sha256') if k in data}
    return dict(reference=data['reference'], episodes=data['episodes'], scenes=data['scenes'],
                scene_sizes=data['scene_sizes'], scores=scores, paired=paired, **metadata)


def timing(data):
    keys = ('s1_hz', 'distinct_trajectory_rgb_output_hz', 'distinct_s2_source_rgb_output_hz',
            's2_replacement_hz', 'sensor_plan_age_ms_p95', 'sensor_coverage_750ms', 'trajectory_coverage_750ms')
    values = {name: {k: group['matched_scene_macro'][k]['mean'] for k in keys}
              for name, group in data['groups'].items()}
    support = {name: {k: {field: group['matched_scene_macro'][k].get(field)
                          for field in ('n_episodes', 'n_scenes')} for k in keys}
               for name, group in data['groups'].items()}
    comparisons = {item['variant'] + '_minus_' + item['baseline']:
                   pick(item['metrics'], keys)
                   for item in data['paired_comparisons']}
    return dict(matched=len(data['matched_episode_ids']), warmup=data['warmup_per_input'],
                groups=values, support=support, comparisons=comparisons)


def motion_ablation(raw, expected_frames):
    names = set(raw['variants'])
    counts = raw['counts']
    if (counts['frames'] != expected_frames or counts['common'] != counts['frames']
            or any(raw['rejected'].values()) or sum(row['counts']['frames'] for row in raw['routes']) != expected_frames):
        raise ValueError('Incomplete replay in motion ablation')
    for key in names:
        if counts[key + '_block_change']:
            raise ValueError('Action mismatch in command-preserving comparison')
    stats = {}
    for metric, result in raw['summary'].items():
        if set(result['means']) != names:
            raise ValueError('Incomplete paired means')
        if metric.endswith('_m'):
            comparisons = {key: v for key, v in result['comparisons'].items()
                           if key.endswith('_minus_center') or key in (
                               'recenter_minus_block', 'weak_minus_handoff', 'uniform_minus_mixed')}
            stats[metric] = dict(**pick(result, ('n', 'routes', 'scenes', 'means')), comparisons=comparisons)
    return dict(variants=raw['variants'], counts=counts, summary=stats)


def compile_reports(root, extra=(), manifest=None):
    checksums = {}

    def read(name):
        if not (root / name).resolve().is_relative_to(root.resolve()):
            raise ValueError('Experiment files must be within the supplied root')
        body = (root / name).read_bytes()
        checksums[name] = hashlib.sha256(body).hexdigest()
        return json.loads(body)

    short, geometry, memory, navigation = {}, {}, {}, {}
    r3 = 'round3'
    earlier = f'{r3}/round2'
    for name, base, interventions in [
        ('seed42_g2', 'gdtest', 'gint'), ('seed42_g3', f'{earlier}/independent/gdtest', f'{earlier}/independent/gint'),
        ('seed314_g2', f'{r3}/fit_314/g2', f'{r3}/fit_314/g2_intervention'),
        ('seed314_g3', f'{r3}/fit_314/g3', f'{r3}/fit_314/g3_intervention'),
    ]:
        history = read(f'{base}/summary.json')
        pairs = read(f'{interventions}/summary.json')['results']
        short[name] = dict(self_history=conditions(history, mode='self_history'),
                           all=conditions(pairs['all']), ge2=conditions(pairs['displacement_ge_2m']))
    for name, prefix in [('main', 'metrics'), ('held', f'{earlier}/independent'), ('r314', f'{earlier}/seed314')]:
        for variant in ('original', '1', 'lock'):
            if variant == 'original' and name == 'main':
                a, b = f'{prefix}/joint_t10_prefill--t4s_prefill.json', f'{prefix}/turn_response.json'
            elif variant == 'original' or (name == 'held' and variant == '1'):
                method = 'original' if variant == 'original' else 'limited'
                a, b = f'{prefix}/joint_{method}.json', f'{prefix}/turn_{method}.json'
            else:
                folder = f'{r3}/prefix/{name}_{variant}'
                a, b = f'{folder}_paired_prefix.json', f'{folder}_trajectory_lag.json'
            geometry[f'{name}_{variant}'] = trajectories(read(a), read(b))
    for split in ('g2', 'g3'):
        for variant in ('landmark', 'coverage'):
            key = f'{variant}_{split}'
            raw = read(f'{r3}/{key}.json')
            retained = max(row['final_stored'][variant] for row in raw['routes'])
            if retained > 24:
                raise ValueError('Frame bank overflow')
            memory[key] = dict(max_stored=retained, **raw['summary'])
    old = {key: {name: read(f'{r3}/{key}/{i}.json')['summary'] for i, name in enumerate(('g2', 'g3'))}
           for key in ('old_views', 'start_views')}
    control = {}
    actions = {}
    for i, name in enumerate(('dev', 'main', 'held', 'r314')):
        one = read(f'{r3}/actions/{i}.json')
        if one['counts']['frames'] != one['counts']['common'] + sum(
                r['counts']['frames'] - r['counts'].get('common', 0) for r in one['routes']):
            raise ValueError('Missing trajectory results')
        actions[name] = pick(one, ('counts', 'rejected', 'summary'))
        results = read(f'{r3}/control_{name}.json')['summary']
        control[name] = {
            key: dict(**pick(row, ('eligible', 'matched', 'means', 'routes', 'scenes')),
                      vs_raw={arm: row['comparisons'][f'{arm}_minus_raw'] for arm in ('limited', 'limited_turn')})
            for key, row in results.items()
        }
    for name in ('gs_prior', 'landmark_prior', 'gs_far'):
        navigation[name] = interactive(read(f'{r3}/{name}/summary.json'))
    for name, path in [('ce_prior_66', 'ce_priors/result_6'), ('ce_prior_all', 'ce_priors/result_all'),
                       ('seen_v2', 'seen_v2/summary'), ('seen_stops', 'seen_v2/stops')]:
        navigation[name] = interactive(read(f'{r3}/{path}.json'))
    plan = manifest or {}
    full_route = {}
    for name, folder in [('g2', 'full_diag'), ('g3', 'full_confirm')]:
        if name == 'g3' and not plan.get('confirmation'):
            continue
        full = read(f'{r3}/{folder}/summary.json')
        full_route[name] = dict(
            fidelity=read(f'{r3}/{folder}/fidelity.json'),
            modes={c['mode']: pick(c, ('routes', 'scenes', 'decisions', 'generated_actions', 'route_macro'))
                   for c in full['conditions']},
            vs_teacher={item['comparison']['mode']: item['metrics'] for item in full['comparisons']},
        )
    from scripts.eval.rescore_rollouts import layout
    diagnostics = {}
    reports, audited = layout(plan.get('rollouts', {}))
    for key, path in reports.items():
        if not key or key in navigation:
            raise ValueError('Missing or repeated alias')
        navigation[key] = interactive(read(f'{r3}/{path}.json'))
    for key, spec in plan.get('rollouts', {}).items():
        report = navigation[key]
        if (report['episodes'] != spec['episodes'] or report['scenes'] != spec['scenes']
                or set(report['scores']) != set(spec['arms']) or report['reference'] != spec['reference']
                or ('uid_sha256' in spec and report.get('uid_sha256') != spec['uid_sha256'])):
            raise ValueError(f'Rollout summary disagrees with manifest for {key}')
    for key in audited:
        path = reports[key]
        detail = read(f'{r3}/{path}_diagnostics.json')
        match = navigation[key]
        if (set(detail['arms']) != set(match['scores']) or detail['episodes'] != match['episodes'] or
                detail['reference'] != match['reference'] or detail['scenes'] != match['scenes']):
            raise ValueError('Diagnostic and score reports disagree')
        for label, group in detail['arms'].items():
            if (sum(group['successful_terminal'].values()) != match['scores'][label]['successes'] or
                    sum(group['terminal'].values()) != match['episodes']):
                raise ValueError('Mismatch in number of successful stops')
        diagnostics[key] = detail['arms']
    additions = {k: read(f'{r3}/{v}.json') for k, v in plan.get('aggregates', {}).items()}
    if 'motion_ablations' in plan:
        additions['motion_ablations'] = {
            name: motion_ablation(read(f'{r3}/{spec["path"]}.json'), actions[spec['cohort']]['counts']['frames'])
            for name, spec in plan['motion_ablations'].items()}
    if 'timing' in plan:
        additions['timing'] = timing(read(f"{r3}/{plan['timing']}.json"))
    for mapping in extra:
        name, _, path = mapping.partition('=')
        if not name or name in navigation or not path or Path(path).is_absolute() or '..' in Path(path).parts:
            raise ValueError('Use a unique key=relative/path/to/summary.json within --root')
        navigation[name] = interactive(read(path))
    timings = read('metrics/timing_test.json')
    speed = {k: {m: row['mean'] for m, row in v['matched_scene_macro'].items()}
             for k, v in timings['groups'].items()}
    transfer = read(f'{earlier}/metrics/subtask_transfer.json')['strata']['expert_next']
    weights = {}
    for name in ['goal1.pt', 'goal_pair.pt', 'round3/fit_314/plain.pt', 'round3/fit_314/paired.pt',
                 'round3/full.pt', *plan.get('weights', [])]:
        if not (root / name).resolve().is_relative_to(root.resolve()):
            raise ValueError('Checkpoints must be within the experiment root')
        if (root / name).is_file():
            weights[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
        else:
            raise ValueError(f'Missing checkpoint {name}')
    return dict(short_goals=short, full_route=full_route, preprocessing=read(f'{r3}/cpu_cache.json'),
                trajectory_replay=geometry, memory_replay=memory, multiscale=control,
                subtask_transfer=transfer, timing=speed, interactive=navigation,
                old_observations=old, exported_commands=actions, rollout_diagnostics=diagnostics,
                additional=additions, weight_sha256=weights, source_sha256=checksums)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/dualvln'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--extra', action='append', default=[], help='name=path within --root')
    parser.add_argument('--manifest', type=Path, help='Explicit list of experiments in the final report')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes()) if args.manifest else {}
    result = compile_reports(args.root, args.extra, manifest)
    body = json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n'
    if '/root/' in body or ':\\' in body:
        raise ValueError('Unexpected machine-specific path in aggregate record')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(body, encoding='utf8')
    print(len(result['source_sha256']), 'reports,', len(result['weight_sha256']), 'adapters')


if __name__ == '__main__':
    main()
