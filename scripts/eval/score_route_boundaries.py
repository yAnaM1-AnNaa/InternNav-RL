"""Test action-aligned segmentation, downstream localization and retention of language-only boundaries."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.context_boundaries import ContextSegmenter, decode
from internnav.model.utils.instruction_spans import attach_end_verbs, partition, words
from internnav.model.utils.route_outline import InvalidOutline
from internnav.model.utils.step_progress import StepTracker, design
from internnav.model.utils.tagged_outline import ContextOutline
from scripts.eval.predict_start_outlines import digest
from scripts.eval.predict_text_panels import FIXED
from scripts.eval.route_boundaries import measures
from scripts.eval.run_interactive import write_record
from scripts.eval.score_step_progress import suffix_metrics
from scripts.eval.score_text_panels import measure, report
from scripts.train.fit_route_boundaries import SEEDS
from scripts.train.fit_step_progress import check_disjoint, read

MAIN = ('context', 'adjust', 'scratch', 'adapt')
HELD_INPUTS = '0b62285d8cf9900d4e2a0bb93b56818a1cb1ca9ddd233fbc6ba49ce1507cfc3c'
HELD_LABELS = 'ed035afa968922057d3bf5f2d14e308ccfc121f6e0ec9fe103d734b7d39c23cd'


def load_taggers(root):
    folder = root/'alignment'
    summary = json.loads((folder/'summary.json').read_bytes())
    if digest(folder/'config.json') != summary['config']:
        raise ValueError('Unknown adapted weights')
    source = root/'context/context.pt'
    if digest(source) != FIXED['context']:
        raise ValueError('Wrong initial tagger')
    models = {'context': ContextSegmenter.load(source)}
    for name in MAIN[1:]:
        models_to_load = {name: summary['models'][name]['weight']}
        for row in summary['models'][name].get('runs', []):
            models_to_load[name+'_'+str(row['seed'])] = row['weight']
        for tag, weight in models_to_load.items():
            path = folder/(tag+'.pt')
            if digest(path) != weight['sha256']:
                raise ValueError('Changed parameters')
            models[tag] = ContextSegmenter.load(path)
    expected = [*MAIN, *(f'{k}_{s}' for s in SEEDS for k in ('scratch', 'adapt'))]
    return {k: models[k] for k in expected}


def predict(models, texts):
    """Labels and poses cannot enter the segmentation models."""
    result = {}
    for key, model in models.items():
        batches = (texts[i:i+64] for i in range(0, len(texts), 64))
        values = [v for batch in batches for v in model.scores(batch)]
        if len(values) != len(texts):
            raise ValueError('Incomplete batch')
        result[key] = (model.threshold, values)
    if result['context'][1] != result['adjust'][1]:
        raise ValueError('Threshold control changed raw outputs')
    return result


def commands(text, cuts):
    try:
        steps = ContextOutline.commands(dict(spans=partition(text, cuts)))
        return steps, [0, *cuts], False
    except InvalidOutline:
        return [text], [0], True


def locate(text, past, tracker, cuts):
    steps, offsets, rejected = commands(text, cuts)
    z = design(steps, past, tracker.lengths, tracker.mode)
    choices = tracker.probabilities(z).argmax(-1).numpy()
    return np.asarray(offsets)[choices], rejected


def diagnostics(text, labels, outputs, i, main=MAIN):
    expected = attach_end_verbs(text, labels)
    values = {}
    for name in main:
        threshold, scores = outputs[name]
        cuts = decode(scores[i], threshold)
        revised = attach_end_verbs(text, cuts)
        matched = measures(expected, revised)
        values[name] = dict(attached_exact=matched['exact_splits'], attached_f1=matched['boundary_f1'],
                            extra=len(set(cuts)-set(labels)), missed=len(set(labels)-set(cuts)))
    return values


def paired(items, key, names, *, draws=5000):
    """Bootstrap paired scene totals and normalize by each resample's number of routes."""
    groups = defaultdict(list)
    for row in items:
        groups[row['scene'], row['route']].append(row[key])
    scenes = sorted({scene for scene, _ in groups})
    fields = list(items[0][key][names[0]])
    sums = np.zeros((len(scenes), len(names), len(fields)))
    counts = np.zeros(len(scenes), dtype=int)
    for (scene, _), members in groups.items():
        index = scenes.index(scene)
        counts[index] += 1
        sums[index] += np.mean([[[r[m][k] for k in fields] for m in names] for r in members], axis=0)
    rng = np.random.default_rng(42)
    ix = rng.integers(len(scenes), size=(draws, len(scenes)))
    replicates = sums[ix].sum(1)/counts[ix].sum(1)[:, None, None]
    average = sums.sum(0)/counts.sum()

    def pack(x):
        return dict(zip(fields, x.tolist(), strict=True))

    diffs = {}
    for i, name in enumerate(names):
        for j in range(i):
            delta = replicates[:, i]-replicates[:, j]
            ci = np.quantile(delta, [.025, .975], axis=0)
            diffs[name+'_minus_'+names[j]] = dict(delta=pack(average[i]-average[j]), ci95=pack(ci.T))
    return dict(means={n: pack(v) for n, v in zip(names, average, strict=True)}, paired=diffs)


def evaluate(root, name, inputs, refs, models, *, video=None, experiment='alignment', main=MAIN, audit=None):
    folder = root/experiment/name
    texts = [r['instruction'] for r in inputs]
    results = predict(models, texts)
    checks = audit(name, texts, results) if audit is not None else None
    write_record(folder/'predictions.json', results)
    if video is not None:
        rows, tracker = video
        previous = json.loads((root/'progress/online'/name/'values.json').read_bytes())
        if [r['uid'] for r in previous] != [r.uid for r in rows]:
            raise ValueError('Wrong video set')
    values = []
    for i, (r, ref) in enumerate(zip(inputs, refs, strict=True)):
        if any(r[k] != ref[k] for k in ('scene', 'route', 'uid')):
            raise ValueError('Unpaired instructions')
        text, labels = texts[i], ref['reference']
        scores = {k: measure(text, labels, probs[i], threshold) for k, (threshold, probs) in results.items()}
        item = dict(uid=r['uid'], scene=r['scene'], route=r['route'], reference=labels, scores=scores)
        if video is not None:
            row = rows[i]
            estimates = {k: decode(results[k][1][i], results[k][0]) for k in main}
            # Using projected reference cuts is a diagnostic only. The learned models never see them.
            estimates['projected'] = labels
            metrics = {}
            target = np.asarray(row.cuts)[row.target.numpy()]
            for key, cuts in estimates.items():
                index, rejected = locate(text, row.history, tracker, cuts)
                test = suffix_metrics(len(words(text)), target, index)
                metrics[key] = {k: float(x.mean()) for k, x in test.items()}
                metrics[key]['rejected'] = float(rejected)
                if key != 'projected' and int(not rejected) != scores[key]['valid']:
                    raise ValueError('Deployment differs from offline parser')
            prev = previous[i]['automatic']['all']['history']
            if any(abs(v-metrics['context'][k]) > 1e-11 for k, v in prev.items()):
                raise ValueError('Different original history predictions')
            item.update(cuts=estimates, localization=metrics, detail=diagnostics(text, labels, results, i, main))
        elif scores['context']['complete'] != ref['scores']['context']['complete']:
            raise ValueError('Different original language score')
        values.append(item)
    write_record(folder/'values.json', values)
    out = report(values, list(models))
    if video is not None:
        out.update(localization=paired(values, 'localization', [*main, 'projected']),
                   detail=paired(values, 'detail', list(main)))
    out.update(values_sha256=digest(folder/'values.json'), prediction_sha256=digest(folder/'predictions.json'),
               training=digest(root/experiment/'summary.json'))
    if checks is not None:
        out['switching'] = checks
    write_record(folder/'summary.json', out)
    for k in main:
        x = out['methods'][k]
        progress = out.get('localization', {}).get('means', {}).get(k, {}).get('correct')
        print('ALIGN', name, k, x['correct'], round(x['route_macro']['complete'], 5),
              round(x['gap_bce'], 6), round(progress, 5) if progress is not None else '-', flush=True)


def score_panels(root, data, models, **options):
    splits = {name: read(data, name) for name in ('train', 'dev', 'g2', 'g3')}
    check_disjoint(*(x[0] for x in splits.values()))
    folder = root/'progress'
    stamp = json.loads((folder/'training.json').read_bytes())
    weights = folder/'history.pt'
    if (stamp['methods']['history']['sha256'] != digest(weights) or
            any(splits[k][1] != stamp[k] for k in ('train', 'dev'))):
        raise ValueError('Different progress model or training data')
    tracker = StepTracker.load(weights)
    for name in ('g2', 'g3'):
        rows = splits[name][0]
        texts = [dict(uid=r.uid, scene=r.key[0], route=r.key[1], instruction=r.instruction) for r in rows]
        labels = [dict(uid=r.uid, scene=r.key[0], route=r.key[1], reference=r.cuts[1:]) for r in rows]
        evaluate(root, name, texts, labels, models, video=(rows, tracker), **options)
    source = root/'transfer/inputs/held.json'
    truth = root/'transfer/scores/fixed/held/values.json'
    if digest(source) != HELD_INPUTS or digest(truth) != HELD_LABELS:
        raise ValueError('Not the original language comparison')
    evaluate(root, 'held', json.loads(source.read_bytes())['rows'], json.loads(truth.read_bytes()), models, **options)


def score(root, data):
    score_panels(root, data, load_taggers(root))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ('data', 'root'):
        parser.add_argument('--'+opt, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    score(args.root, args.data)
