"""Run exported stream wrappers on real recorded plans, with their true sensor and plan timestamps."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.command_filter import commands
from internnav.model.utils.lateral_correction import LateralCorrector
from internnav.model.utils.stream_correction import StreamCorrection
from internnav.model.utils.trajectory_selection import TrajectorySelector
from scripts.eval.analyze_executed_motion import calibrated_weights, check_control, frozen_weights
from scripts.eval.moving_replay import _arc, _distance, _prefix_error, _read_recording, _sample, _world_path
from scripts.eval.paired_prefix import _recording_paths
from scripts.eval.replay_command_filter import GRIDS, PANELS, aggregate
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_route_panel import load
from scripts.train.fit_lateral_correction import prepare


def check_sequence(samples, indices, wrappers, models):
    if len(samples) != len(indices) or np.any(np.diff(indices) < 1):
        raise ValueError('Wrong sensor timestamps')
    online = {k: LateralCorrector(m) for k, m in models.items()}
    direct = {k: LateralCorrector(m) for k, m in models.items()}
    for wrapper in wrappers.values():
        wrapper.reset()
    counts, possible, metrics = Counter(), Counter(), defaultdict(list)
    prev, after_skip = None, False
    for tick, obs in zip(indices, samples, strict=True):
        if obs.reset:
            prev = None
        raw = obs.paths['center']
        paths = {'center': raw}
        expected = commands(raw)
        counts['frames'] += 1
        counts['empty'] += int(not expected)
        if not 0 <= obs.source <= tick:
            raise ValueError('Unexpected plan time')
        for name, wrapper in wrappers.items():
            tested, info = wrapper.apply(raw, obs.pose, int(tick), obs.source)
            if info['skipped'] != (not expected):
                raise ValueError('Unexpected production skip')
            if expected:
                reference = online[name].apply(raw, obs.pose, obs.source, interrupted=obs.reset or after_skip)
                if info['restarted'] != (obs.reset or after_skip):
                    raise ValueError('Unexpected restart')
            else:
                online[name].reset()
                reference = raw
            if not np.array_equal(reference, tested):
                raise ValueError('Wrapper and causal model disagree at matched resets')
            original = direct[name].apply(raw, obs.pose, obs.source, interrupted=obs.reset)
            counts['different_'+name] += int(not np.array_equal(original, tested))
            counts['edited_'+name] += int(check_control(raw, tested, expected))
            paths[name] = tested
        after_skip = not expected
        curr = {name: _world_path(plan, obs.pose) for name, plan in paths.items()}
        for key, grid in GRIDS.items():
            possible['expert'+key] += 1
            dist = [_distance(obs.expert[key], _sample(p, _arc(p), grid)) for p in curr.values()]
            if None not in dist:
                metrics['expert'+key].append(dist)
            if prev is not None:
                possible['prefix'+key] += 1
                gaps = [_prefix_error(prev[name], p, obs.pose, grid) for name, p in paths.items()]
                if None not in gaps:
                    metrics['prefix'+key].append(gaps)
        prev = curr
    return dict(counts=dict(counts), possible=dict(possible), support={k: len(v) for k, v in metrics.items()},
                means={k: np.mean(v, 0).tolist() for k, v in metrics.items()})


def run(root, records, panel):
    models = frozen_weights(root)
    models['balanced'] = calibrated_weights(root)
    selector = TrajectorySelector.from_file(Path(__file__).with_name('configs')/'nextdit_center.json', 'cpu')
    weights = {k: root/'motion/lateral'/('stream_'+k+'.json') for k in models}
    wrappers = {k: StreamCorrection.load(path, selector) for k, path in weights.items()}
    if any(load(path)['model'] != models[k] for k, path in weights.items()):
        raise ValueError('Exported weights differ from selected models')
    folder, routes, frames, _ = PANELS[panel]
    manifest = root/'motion/filter'/(panel+'.json')
    expected = {(r['scene'], r['route']): r['sha256'] for r in load(manifest)['routes']}
    files = _recording_paths(records/folder/'prefill')
    if set(expected) != set(files) or len(files) != routes:
        raise ValueError('Recording mismatch')
    rows = []
    for (scene, route), path in files.items():
        if fingerprint(path) != expected[scene, route]:
            raise ValueError('Changed archived file')
        rec = _read_recording(path)
        if rec.sensor_stride != 1:
            raise ValueError('Stream reset semantics require consecutive sensor ticks')
        out = check_sequence(prepare(rec), rec.indices, wrappers, models)
        rows.append(dict(scene=scene, route=route, **out))
    result = aggregate(rows, ['center', *models])
    if result['counts']['frames'] != frames:
        raise ValueError('Missing frames')
    result.update(weights={k: fingerprint(v) for k, v in weights.items()}, panel=panel, rows=rows,
                  inputs=fingerprint(manifest), bootstrap=dict(unit='scene', seed=42, draws=5000))
    write_record(root/'motion/deployed'/(panel+'.json'), result)
    print('VERIFIED', panel, result['counts'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--recordings', type=Path, required=True)
    parser.add_argument('--panel', choices=PANELS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.recordings, args.panel)
