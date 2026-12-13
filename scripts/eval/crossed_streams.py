"""Cross visual retrieval and trajectory blending on timestamped video, reversing the launch order."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.summarize_streams import _analyze, _check_pair

# Same four inputs as the original two groups, but include both missing cells.
CASES = {
    'answer': ('bounded', 'adaptive_prefix'),
    'memory': ('coverage_start', 'adaptive_prefix'),
    'block': ('bounded', 'preserve_block'),
    'answer_block': ('coverage_start', 'preserve_block'),
    'handoff': ('coverage_start', 'handoff'),
    'center': ('coverage_start', 'center'),
    'motion': ('coverage_start', 'center'),
}
ORDERS = {'forward': list(CASES), 'reverse': list(reversed(CASES))}
HASHES = {
    'adaptive_prefix': 'c9766fd79bdc72391f65f79e48e4cb59532e5a3a743de4fc3a3fa99cc7020302',
    'preserve_block': '3d0c656a205d3469f2c8aa45718bf88952a80b4ddb40decbd1ed96006c14d16a',
    'handoff': '8398e001205b18c821e2c85820e62f8bd8dec2a0dba33e4e848b8c9d90e1d44d',
    'center': '3b43784b8e79bd1af8457981d941e8093f2b10c85c52e5bace72102d09f81583',
    'correction': '45b7ba647d34693fe5ddfd1fd92ffd1d442eb70bc7b2eebcd6a36db94cd4693b',
    'episodes': '4ca31629c3db54ee9de321ce53f1965fd7cdbca3d6e0f4f78aae6b31fb47325b',
}
COMMON = dict(PREPROCESS_CACHE='1', S1_CUDA_GRAPH='1', S1_RGB_GRAPH='1', S1_FAST_PATH='1',
              GOAL_MODE='direct', VECTORIZED_VISION='1', S1_EULER_STEPS='4', S1_NOISE='shared',
              QUERY_ORDER='answer_first', SNAPSHOT_HISTORY='1')
EMPTY = ('S2_MAX_AGE_MS', 'S2_MAX_AGE_TICKS', 'ANSWER_CACHE', 'ENABLE_ANCHOR_PREFIX_CACHE', 'MEMORY_ISOLATE',
         'MEMORY_GAIN', 'PLANNING_MEMORY_ADAPTER', 'GOAL_MODEL', 'GOAL_TAGGER', 'GOAL_LORA', 'GOAL_BOUNDARIES',
         'GOAL_OUTLINE', 'VERIFY_GOAL_DONE', 'STREAM_CORRECTION')
METRICS = ('distinct_trajectory_rgb_output_hz', 's2_replacement_hz', 'sensor_plan_age_ms_mean',
           'sensor_coverage_750ms', 'trajectory_output_hz', 'distinct_s2_source_rgb_output_hz',
           'sensor_plan_age_ms_p95', 'trajectory_interval_ms_p95', 'trajectory_prefix_error_mm', 's1_ms')
CONTRASTS = {
    'combined': dict(answer_block=1., answer=-1.),
    'memory_adaptive': dict(memory=1., answer=-1.),
    'memory_preserve': dict(answer_block=1., block=-1.),
    'preserve_bounded': dict(block=1., answer=-1.),
    'preserve_memory': dict(answer_block=1., memory=-1.),
    'memory_main': dict(memory=.5, answer_block=.5, block=-.5, answer=-.5),
    'preserve_main': dict(block=.5, answer_block=.5, memory=-.5, answer=-.5),
    'interaction': dict(answer_block=1., memory=-1., block=-1., answer=1.),
    'handoff_minus_preserve': dict(handoff=1., answer_block=-1.),
    'motion_minus_center': dict(motion=1., center=-1.),
    'motion_minus_handoff': dict(motion=1., handoff=-1.),
}


def settings(root, case):
    bank, mode = CASES[case]
    config = Path(__file__).resolve().parent/'configs'/('nextdit_'+mode+'.json')
    if fingerprint(config) != HASHES[mode]:
        raise ValueError('Trajectory configuration changed')
    flags = dict(COMMON, ATTN_IMPLEMENTATION='sdpa', TRAJECTORY_CONFIG=str(config), VISUAL_HISTORY_MODE=bank)
    if case == 'motion':
        path = root/'motion/lateral/stream_motion.json'
        if fingerprint(path) != HASHES['correction']:
            raise ValueError('Unexpected stream correction')
        flags['STREAM_CORRECTION'] = str(path)
    return flags


def seal(root, episodes):
    if fingerprint(episodes) != HASHES['episodes']:
        raise ValueError('Unexpected video manifest')
    rows = [json.loads(raw) for raw in episodes.read_bytes().splitlines() if raw.strip()]
    if len(rows) != 15 or len({r['scene_id'] for r in rows[1:]}) != 7:
        raise ValueError('Expected one warmup and 14 trials over 7 scenes')
    rgb = {}
    for row in rows:
        for step in row['steps']:
            image = step['image']
            if image not in rgb:
                rgb[image] = fingerprint(episodes.parent/image)
    stamps = {name: settings(root, name)['VISUAL_HISTORY_MODE'] for name in CASES}
    manifest = dict(orders=ORDERS, settings=stamps, inputs=HASHES, frames=len(rgb),
                    frames_sha256=hashlib.sha256(json.dumps(rgb, sort_keys=True).encode()).hexdigest(),
                    code=fingerprint(Path(__file__)), probe=fingerprint(Path(__file__).with_name('probe_goal_stream.py')))
    write_once(root/'crossed/manifest.json', manifest)
    return rows


def audit(row, source, case):
    runtime = row['runtime']
    history, mode = CASES[case]
    if (row['scene_id'] != source['scene_id'] or str(row['path_key']) != str(source['episode_id'])
            or row['protocol'] != 'timestamped_rgb_stream' or row['seed'] != 42 or row['duration_s'] != 7.
            or row['max_poll_hz'] != 30 or any(runtime[k] != v for k, v in COMMON.items())
            or Path(runtime['TRAJECTORY_CONFIG']).name != 'nextdit_'+mode+'.json'
            or runtime['VISUAL_HISTORY_MODE'] != history or bool(runtime.get('STREAM_CORRECTION')) != (case == 'motion')
            or any(runtime.get(k) for k in EMPTY if k != 'STREAM_CORRECTION')):
        raise ValueError('Mismatched run conditions')
    if case == 'motion' and Path(runtime['STREAM_CORRECTION']).name != 'stream_motion.json':
        raise ValueError('Unexpected controller')
    entry = _analyze(row, None)
    times, differences, corrections = [], [], []
    for e in row['system_events']:
        if e['status'] != 'trajectory' or not row['window_started_at_s'] <= e['event_at_s'] <= row['window_ended_at_s']:
            continue
        audit = (e['trajectory_selection'] or {}).get('stream_correction')
        if (audit is not None) != (case == 'motion'):
            raise ValueError('Missing or unexpected correction')
        if audit:
            if (audit['source'] != e['s2_plan_id'] or audit['group'] != 'motion'
                    or not 0 <= audit.get('max_m', 0.) <= .04000001):
                raise ValueError('Invalid correction telemetry')
            corrections.append(audit)
        times.append(e['s1_ms'])
        if e['trajectory_prefix_error_m'] is not None:
            differences.append(1000*e['trajectory_prefix_error_m'])
    entry['metrics'].update(s1_ms=float(np.mean(times)) if times else None,
                            trajectory_prefix_error_mm=float(np.mean(differences)) if differences else None)
    entry['correction'] = dict(total=len(corrections), changed=sum(x['applied'] for x in corrections),
                               skipped=sum(x['skipped'] for x in corrections),
                               latency_ms=[x['ms'] for x in corrections if not x['skipped']])
    return entry


def inspect(log, episodes, case):
    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    data = [audit(row, ref, case) for row, ref in zip(rows, episodes, strict=True)]
    return data[1:]


def run(root, episodes, references, model, order):
    folder = root/'crossed'/order
    folder.mkdir(exist_ok=True, parents=True)
    for case in ORDERS[order]:
        dest = folder/(case+'.jsonl')
        if dest.exists():
            inspect(dest, references, case)
            continue
        flags = settings(root, case)
        env = os.environ.copy()
        for key in EMPTY:
            env.pop('INTERNVL_'+key, None)
        env.update({'INTERNVL_'+k: v for k, v in flags.items()})
        stem = case+'_'+str(time.time_ns())
        partial = folder/(stem+'.partial')
        print('BEGIN', order, case, time.strftime('%FT%T'), flush=True)
        command = [sys.executable, '-u', '-m', 'scripts.eval.probe_goal_stream', '--episodes', str(episodes),
                   '--model', str(model), '--output', str(partial), '--duration-s', '7', '--max-poll-hz', '30',
                   '--replay-rgb', '--seed', '42']
        with (folder/(stem+'.log')).open('xb') as sink:
            subprocess.run(command, env=env, stdout=sink, stderr=subprocess.STDOUT, check=True)
        inspect(partial, references, case)
        partial.rename(dest)
        print('END', order, case, time.strftime('%FT%T'), flush=True)


def estimate(data, weights, *, draws=5000):
    """Matched follow-up contrasts. Repetitions do not create new scenes or independent episodes."""
    if not weights or not data:
        raise ValueError('Empty contrast or no observations')
    results = {}
    base = next(iter(data.values()))[next(iter(weights))]
    for metric in METRICS:
        scenes = {}
        indices = []
        for j, ref in enumerate(base):
            values = []
            for group in data.values():
                for key, w in weights.items():
                    trial = group[key][j]
                    _check_pair(j, ref, trial)
                    value = trial['metrics'][metric]
                    values.append(None if value is None else value*w/len(data))
            if None in values:
                continue
            if not np.isfinite(values).all():
                raise ValueError('Invalid metric')
            scenes.setdefault(ref['scene_id'], []).append(sum(values))
            indices.append(j)
        if not scenes:
            results[metric] = dict(mean=None, scenes=0, episodes=0, ci95=None)
            continue
        x = np.array([np.mean(scenes[scene]) for scene in sorted(scenes)])
        selector = np.random.default_rng(42).integers(len(x), size=(draws, len(x)))
        ci = np.quantile(x[selector].mean(1), [.025, .975]).tolist() if len(x) > 1 else None
        results[metric] = dict(mean=float(x.mean()), scenes=len(x), episodes=len(indices), ci95=ci)
    return results


def summary(data):
    settings = {key: estimate(data, {key: 1.}) for key in CASES}
    contrasts = {key: estimate(data, weights) for key, weights in CONTRASTS.items()}
    corrections = [r['correction'] for d in data.values() for r in d['motion']]
    latency = [x for item in corrections for x in item['latency_ms']]
    audit = {key: sum(r[key] for r in corrections) for key in ('total', 'changed', 'skipped')}
    audit['ms_p50_p95'] = np.quantile(latency, [.5, .95]).tolist() if latency else None
    return dict(arms=settings, contrasts=contrasts, correction=audit)


def score(root, episodes):
    path = root/'crossed'
    data, stamps = {}, {}
    for order in ORDERS:
        logs = {k: path/order/(k+'.jsonl') for k in CASES}
        stamps[order] = {k: fingerprint(p) for k, p in logs.items()}
        data[order] = {k: inspect(p, episodes, k) for k, p in logs.items()}
    write_record(path/'values.json', data)
    report = {order: summary({order: rows}) for order, rows in data.items()}
    report.update(average=summary(data), bootstrap=dict(unit='scene', draws=5000, seed=42),
                  manifest=fingerprint(path/'manifest.json'), values_sha256=fingerprint(path/'values.json'), files=stamps)
    write_record(path/'summary.json', report)
    for k, row in report['average']['arms'].items():
        print(k, [v['mean'] for v in row.values()])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--order', choices=list(ORDERS))
    parser.add_argument('--model', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    references = seal(args.root, args.episodes)
    if args.check_only:
        for label in ('answer', 'answer_block', 'handoff'):
            check = inspect(args.root/'timing'/(label+'.jsonl'), references, label)
            print('CHECK', label, len(check))
    elif args.order:
        if not args.model:
            parser.error('Specify --model when running the probe')
        run(args.root, args.episodes, references, args.model, args.order)
    else:
        score(args.root, references)
