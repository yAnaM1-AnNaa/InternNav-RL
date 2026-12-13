"""Locate the next subtask on expert recordings, with reference or automatically segmented instructions."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.instruction_spans import words
from internnav.model.utils.route_outline import InvalidOutline
from internnav.model.utils.step_progress import FEATURES, StepTracker, design
from internnav.model.utils.step_types import KINDS
from internnav.model.utils.tagged_outline import ContextOutline
from scripts.eval.predict_start_outlines import digest
from scripts.eval.predict_text_panels import FIXED
from scripts.eval.route_progress import progress
from scripts.eval.run_interactive import write_record
from scripts.train.fit_step_progress import check_disjoint, read

METHODS = ('first', 'global_median', 'classified', *FEATURES)
METRICS = ('correct', 'suffix_iou', 'skips', 'behind', 'backward')
CONDITIONS = ('reference', 'automatic')


def automatic(tagger, instruction):
    try:
        record = tagger.partition(instruction)
        return tagger.commands(record), [0, *record['cuts']], False
    except InvalidOutline:
        return [instruction], [0], True


def suffix_metrics(n, target_start, estimate):
    """Both retained sequences are suffixes of the same instruction, so the intersection is the shorter one."""
    a, b = np.asarray(target_start), np.asarray(estimate)
    if (a.shape != b.shape or a.ndim != 1 or not len(a) or min(a.min(), b.min()) < 0
            or max(a.max(), b.max()) >= n):
        raise ValueError('Invalid starting token or unequal horizon')
    iou = (n-np.maximum(a, b))/(n-np.minimum(a, b))
    return dict(correct=a == b, suffix_iou=iou, skips=b > a, behind=b < a, backward=np.diff(b, prepend=b[0]) < 0)


def learned(tracker, steps, poses, history, *, check_stream):
    data = design(steps, history, tracker.lengths, tracker.mode)
    values = tracker.probabilities(data).numpy()
    stats = dict(checked=0, max_error=0., changed=0)
    if check_stream:
        tracker.reset()
        online = []
        for pose in poses:
            tracker.observe(pose)
            online.append(tracker.predict(steps)['probabilities'])
        online = np.asarray(online)
        stats.update(checked=len(online), max_error=float(np.abs(values-online).max()),
                     changed=int((online.argmax(1) != values.argmax(1)).sum()))
        if stats['max_error'] > 2.e-5:
            raise ValueError('Causal online probabilities differ from offline predictions')
        values = online
    return values, stats


def assess(row, steps, starts, trackers, prior, condition, *, check_stream=False):
    """No reference boundaries or future movement enter the prediction functions."""
    count = len(words(row.instruction))
    n = len(row.poses)
    fixed = dict.fromkeys(KINDS, prior['median_m'])
    guesses = {'first': np.zeros(n, dtype=int)}
    for name, distances in [('global_median', fixed), ('classified', prior['distances'])]:
        guesses[name] = np.array([progress(steps, distances, d) for d in row.history[:, 0]])
    probability, audits = {}, {}
    for key, net in trackers.items():
        probability[key], audits[key] = learned(net, steps, row.poses, row.history, check_stream=check_stream)
        guesses[key] = probability[key].argmax(axis=1)
    # References are used exclusively for scoring.
    truth = row.target.numpy()
    expected = np.asarray(row.cuts)[truth]
    result = {k: {} for k in ('all', 'multiple', 'later')}
    for name, chosen in guesses.items():
        prediction = np.asarray(starts)[chosen]
        scores = suffix_metrics(count, expected, prediction)
        if name in probability and condition == 'reference':
            # This target is only defined when segment identities match.
            scores['ce'] = -np.log(probability[name][np.arange(n), truth].clip(1.e-15, 1.))
        for group in result:
            if group == 'multiple' and len(row.steps) == 1:
                continue
            start = n//2 if group == 'later' else 0
            result[group][name] = {k: float(v[start:].mean()) for k, v in scores.items()}
    return result, audits


def report(rows, condition, group, *, draws=5000):
    by_route = defaultdict(list)
    for item in rows:
        block = item[condition][group]
        if block:
            by_route[item['scene'], item['route']].append(block)
    if not by_route:
        raise ValueError('Empty progress cohort')
    scenes = sorted({s for s, _ in by_route})
    sizes = Counter(s for s, _ in by_route)
    indices = np.random.default_rng(42).integers(len(scenes), size=(draws, len(scenes)))
    multiplicity = np.stack([(indices == i).sum(1) for i in range(len(scenes))], axis=1)
    denom = multiplicity @ np.array([sizes[s] for s in scenes])
    values, means, pairs = {}, {}, {}
    for name in METHODS:
        keys = list(METRICS)
        if name in FEATURES and condition == 'reference':
            keys.append('ce')
        means[name] = {}
        for k in keys:
            sums = Counter()
            for (s, _), instructions in by_route.items():
                sums[s] += float(np.mean([r[name][k] for r in instructions]))
            totals = np.array([sums[s] for s in scenes])
            values[name, k] = totals
            means[name][k] = float(totals.sum()/len(by_route))
    for a, b in [('classified', 'distance'), ('classified', 'history'), ('distance', 'history')]:
        differences = {}
        for k in means[a]:
            change = values[b, k] - values[a, k]
            interval = np.quantile((multiplicity @ change)/denom, [.025, .975]).tolist()
            differences[k] = dict(delta=float(change.sum()/len(by_route)), ci95=interval)
        pairs[b+'_minus_'+a] = differences
    return dict(scenes=len(scenes), routes=len(by_route), instructions=sum(map(len, by_route.values())),
                means=means, paired=pairs)


def evaluate(folder, root, archive, name, *, check_stream):
    training, development, test = [read(folder, k) for k in ['train', 'dev', name]]
    check_disjoint(training[0], development[0], test[0])
    directory = root/'progress'
    meta = json.loads((directory/'training.json').read_bytes())
    previous = json.loads((archive/'progress.json').read_bytes())
    if (training[1] != meta['train'] or development[1] != meta['dev'] or meta['prior'] != previous['training']
            or digest(root/'context/context.pt') != FIXED['context']):
        raise ValueError('Changed development set, classification model or distance priors')
    trackers = {}
    for kind in FEATURES:
        path = directory/(kind+'.pt')
        if digest(path) != meta['methods'][kind]['sha256']:
            raise ValueError('Progress model changed')
        trackers[kind] = StepTracker.load(path)
    segmenter = ContextOutline(root/'context/context.pt')
    rows = []
    runtime = {k: dict(checked=0, max_error=0., changed=0) for k in FEATURES}
    for row in test[0]:
        steps, positions, rejected = automatic(segmenter, row.instruction)
        record = dict(scene=row.key[0], route=row.key[1], uid=row.uid, frames=len(row.poses),
                      rejected=rejected, reference_steps=len(row.steps), predicted_steps=len(steps),
                      identical=positions == row.cuts)
        for group, instructions, starts in [('reference', row.steps, row.cuts), ('automatic', steps, positions)]:
            record[group], checks = assess(row, instructions, starts, trackers, meta['prior'], group,
                                           check_stream=check_stream)
            for key, stats in checks.items():
                total = runtime[key]
                total['checked'] += stats['checked']
                total['changed'] += stats['changed']
                total['max_error'] = max(total['max_error'], stats['max_error'])
        rows.append(record)
        if len(rows) % 50 == 0:
            print('PROGRESS', name, len(rows), len(test[0]), flush=True)
    scores = {cond: {key: report(rows, cond, key) for key in ('all', 'multiple', 'later')}
              for cond in CONDITIONS}
    old = previous['test'][0 if name == 'g2' else 1]['accuracy']
    reproduced = {k: scores['reference']['all']['means'][k]['correct'] for k in old}
    if any(abs(old[k]-reproduced[k]) > 1.e-12 for k in old):
        raise ValueError(f'Cannot recover original accuracy {old} versus {reproduced}')
    out = directory/('online' if check_stream else 'batch')/name
    write_record(out/'values.json', rows)
    summary = dict(group=name, test=test[1], training_sha256=digest(directory/'training.json'),
                   scores=scores, runtime=runtime, rejected=sum(r['rejected'] for r in rows),
                   exact=sum(r['identical'] for r in rows), values_sha256=digest(out/'values.json'),
                   bootstrap=dict(draws=5000, seed=42, unit='scene'))
    write_record(out/'summary.json', summary)
    print('VERIFIED', name, len(rows), runtime, flush=True)
    for cond in CONDITIONS:
        print(cond, [round(m['correct'], 5) for m in scores[cond]['all']['means'].values()], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'root', 'archive'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--check-stream', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    for label in ('g2', 'g3'):
        evaluate(args.data, args.root, args.archive, label, check_stream=args.check_stream)
