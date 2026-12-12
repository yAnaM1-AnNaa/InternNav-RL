"""Estimate coarse subtask progress from traveled distance using training recordings only."""
import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

from scripts.eval.interactive_policy import relative_turn
from scripts.eval.run_interactive import write_record


KINDS = ('rotation', 'stop', 'turn', 'move')


def kind(step):
    if relative_turn(step) is not None:
        return 'rotation'
    if re.match(r'(?:stop|wait|stand|stay|pause)\b', step.strip(), re.I):
        return 'stop'
    if re.match(r'(?:turn|take (?:a |the )?(?:left|right)|make (?:a )?(?:left|right))\b', step.strip(), re.I):
        return 'turn'
    return 'move'


def progress(steps, distances, moved_m):
    """Remove completed prefixes with a fixed 0.5 m margin. Never remove the last step."""
    if not steps or not math.isfinite(moved_m) or moved_m < 0:
        raise ValueError('Expected at least one instruction and nonnegative movement')
    boundary = 0.
    for i, step in enumerate(steps[:-1]):
        meters = distances[kind(step)]
        if not math.isfinite(meters) or meters < .25:
            raise ValueError('Invalid subtask length')
        boundary += meters
        if moved_m < boundary + .5:
            return i
    return len(steps)-1


def samples(path, root):
    for key, rows in grouped(path).items():
        scene, route = key
        if not scene.isalnum() or not route.isdecimal():
            raise ValueError('Invalid recording identity')
        with np.load(root / scene / route / 'state.npz', allow_pickle=False) as state:
            pose = state['poses']
        if pose.ndim != 2 or pose.shape[1] != 3 or not np.isfinite(pose).all():
            raise ValueError('Invalid recorded poses')
        travel = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pose[:, :2], axis=0), axis=1))]
        for row in rows:
            steps = row['steps']
            ids = []
            for step in steps:
                image = PurePosixPath(step['image'])
                if image.parent != PurePosixPath('frames', scene, route) or not image.stem.isdecimal():
                    raise ValueError('Mismatched image and recording')
                ids.append(int(image.stem))
            if (len(ids) < 2 or ids[0] != 0 or ids[-1] >= len(pose) or min(np.diff(ids)) <= 0
                    or steps[-1]['target'] != 'DONE'
                    or any(not item['target'].startswith('NEXT ') for item in steps[:-1])):
                raise ValueError('Expected ordered subtask decision frames, from the start to DONE')
            yield key, [s['target'][5:] for s in steps[:-1]], travel, ids


def grouped(path):
    records = defaultdict(list)
    seen = set()
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        key = row['scene_id'], str(row['route_id'])
        uid = (*key, str(row['episode_id']))
        if uid in seen:
            raise ValueError('Duplicate instruction')
        records[key].append(row)
        seen.add(uid)
    if not records:
        raise ValueError('Empty split')
    return records


def estimate(rows):
    spans, scenes, routes = defaultdict(list), set(), set()
    count = 0
    for key, steps, travel, ids in rows:
        scenes.add(key[0])
        routes.add(key)
        count += 1
        for step, meters in zip(steps, np.diff(travel[ids]), strict=True):
            spans[kind(step)].append(float(meters))
    overall = [x for values in spans.values() for x in values]
    if not overall:
        raise ValueError('Empty training data')

    def median(values):
        return max(.25, float(np.median(values)))

    return dict(instructions=count, scenes=sorted(scenes), routes=len(routes), segments=len(overall),
                counts={name: len(spans[name]) for name in KINDS}, median_m=median(overall),
                distances={name: median(spans[name] or overall) for name in KINDS})


def evaluate(rows, model):
    records = defaultdict(list)
    fixed = dict.fromkeys(KINDS, model['median_m'])
    for key, steps, travel, ids in rows:
        if key[0] in model['scenes']:
            raise ValueError('Overlap with training scene')
        truth = np.repeat(np.arange(len(steps)), np.diff(ids))
        values = [float(np.mean(truth == 0))]
        for lengths in (fixed, model['distances']):
            estimates = [progress(steps, lengths, x) for x in travel[:ids[-1]]]
            values.append(float(np.mean(truth == estimates)))
        records[key].append(values)
    if not records:
        raise ValueError('Empty progress evaluation')
    means = [np.mean(items, axis=0) for items in records.values()]
    return dict(scenes=len({k[0] for k in records}), routes=len(records),
                instructions=sum(map(len, records.values())),
                accuracy=dict(zip(('first', 'global_median', 'classified'), np.mean(means, axis=0).tolist())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes', type=Path, required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--test', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    model = estimate(samples(args.train, args.routes))
    held = set()
    tests = []
    for path in args.test:
        scenes = {key[0] for key in grouped(path)}
        if held & scenes:
            raise ValueError('Overlapping evaluation scenes')
        held |= scenes
        tests.append(evaluate(samples(path, args.routes), model))
    report = dict(training=model, test=tests)
    write_record(args.output, report)
    print(report)


if __name__ == '__main__':
    main()
