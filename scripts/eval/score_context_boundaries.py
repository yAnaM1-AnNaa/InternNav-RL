"""Run independent taggers without annotations, then evaluate full route-level triplets."""

import argparse
import json
import math
from pathlib import Path

import torch

from internnav.model.utils.context_boundaries import ContextSegmenter, decode
from internnav.model.utils.instruction_spans import BoundaryModel, features, partition, project, words
from scripts.eval.predict_start_outlines import digest, read_starts, verify_rows
from scripts.eval.route_boundaries import measures
from scripts.eval.run_interactive import write_record
from scripts.eval.score_clause_adapter import cohort
from scripts.eval.score_clause_transfer import FROZEN, references, sample_hash
from scripts.eval.score_fgr_boundaries import summarize
from scripts.eval.source_retention import outline
from scripts.train.fit_context_boundaries import calibration


def checked_weights(folder):
    meta = json.loads((folder/'summary.json').read_bytes())
    config = json.loads((folder/'config.json').read_bytes())
    if config['seeds'] != [42, 314, 2026] or meta['config'] != digest(folder/'config.json'):
        raise ValueError('Unregistered seeds or changed fit configuration')
    weights = {}
    for kind in ['context', 'local']:
        group = meta['models'][kind]
        weights[kind] = group['weight']
        if [r['seed'] for r in group['runs']] != config['seeds']:
            raise ValueError('Missing training run')
        for r in group['runs']:
            weights[f"{kind}_{r['seed']}"] = r['weight']
    for label, info in weights.items():
        if info['file'] != label+'.pt' or digest(folder/info['file']) != info['sha256']:
            raise ValueError('Checkpoint changed')
    return weights


def predict(folder, starts):
    weights = checked_weights(folder)
    rows = read_starts(starts)
    if sample_hash(r['uid'] for r in rows) != FROZEN['held']:
        raise ValueError('Unexpected prediction inputs')
    texts = [r['instruction'] for r in rows]
    predictions = {}
    for label in weights:
        net = ContextSegmenter.load(folder/(label+'.pt'))
        scores = [p for i in range(0, len(texts), 128) for p in net.scores(texts[i:i+128])]
        predictions[label] = dict(threshold=net.threshold, scores=scores)
    record = dict(weights=weights, source=digest(starts), ids=[r['uid'] for r in rows], models=predictions)
    target = folder/'predictions.json'
    if target.exists() and json.loads(target.read_bytes()) != record:
        raise ValueError('Outputs changed for the same destination')
    write_record(target, record)
    print('PREDICTED', len(rows), len(weights), digest(target))


def boundary_metrics(text, expected, cuts):
    spans = [r['text'] for r in partition(text, cuts)]
    if ''.join(spans) != text:
        raise ValueError('Lost source text')
    flags = measures(expected, cuts)
    return dict(complete=flags['exact_splits'], boundary_f1=flags['boundary_f1'], count=flags['correct_count'])


def verify_panel(inputs, record, weights):
    if record['weights'] != weights or record['ids'] != [r['uid'] for r in inputs]:
        raise ValueError('Mismatched prediction panel')
    if weights.keys() != record['models'].keys():
        raise ValueError('Missing or unexpected taggers')
    for results in record['models'].values():
        for row, scores in zip(inputs, results['scores'], strict=True):
            if len(scores) != len(words(row['instruction']))-1:
                raise ValueError('Wrong candidate count')
            decode(scores, results['threshold'])


def comparisons():
    return [('large', 'context'), ('large_guided', 'context'), ('local', 'context'),
            ('context', 'context_unbounded'), ('large', 'local')] + [
        ('large', kind+'_'+str(seed)) for kind in ['context', 'local'] for seed in (42, 314, 2026)
    ]


def summarize_subset(items, subset, previous, draws=5000):
    report = summarize(items, replicates=draws, pairs=comparisons())
    if report['uid_sha256'] != FROZEN[subset]:
        raise ValueError('Cohort mismatch')
    for name in ('large', 'large_guided'):
        for key in ('complete', 'boundary_f1', 'count'):
            if abs(report['route_macro'][name][key]-previous['route_macro'][name][key]) > 1e-12:
                raise ValueError('Previous controls did not replicate')
    all_labels = list(report['route_macro'])
    report['correct'] = {k: int(sum(r['scores'][k]['complete'] for r in items)) for k in all_labels}
    report['flips'] = {}
    for a, b in comparisons():
        pairs = [(r['scores'][a]['complete'], r['scores'][b]['complete']) for r in items]
        report['flips'][b+'_minus_'+a] = dict(gained=sum(x < y for x, y in pairs), lost=sum(x > y for x, y in pairs))
    return report


def score(folder, archive, clauses):
    held, views, tasks = cohort(archive)
    weights = checked_weights(folder)
    blob = folder/'predictions.json'
    record = json.loads(blob.read_bytes())
    verify_panel(held, record, weights)
    starts = archive/'ce_starts/held.jsonl'
    train_manifest = json.loads((archive/'fgr_split/training.json').read_bytes())
    prior = json.loads((archive/'fgr_split/summary.json').read_bytes())
    previous = json.loads((archive/'transfer.json').read_bytes())
    classifier = archive/'fgr_split/large.json'
    first = archive/'ce_predict/predictions.jsonl'
    if (record['source'] != digest(starts) or held != read_starts(starts)
            or digest(clauses) != FROZEN['clauses'] or previous['fingerprints'] != FROZEN
            or digest(classifier) != train_manifest['settings']['large']['weights']
            or digest(first) != previous['predictions']):
        raise ValueError('Mismatched task, evaluation labels or control weights')
    training = json.loads((folder/'config.json').read_bytes())
    if (training['train'] != train_manifest['settings']['large']['sample']
            or training['dev'] != train_manifest['development']):
        raise ValueError('Mismatched train/dev membership')
    old = [json.loads(line) for line in first.read_bytes().splitlines()]
    verify_rows(views, old)
    guidance = {v['uid']: outline(v['answers']['source']) for v in old}
    gold = references(views, tasks, json.loads(clauses.read_bytes()))
    held_ids = {row['uid'] for row in held}
    reserved = {row['sha256'] for row in views if row['uid'] not in held_ids}
    text_model = BoundaryModel.load(classifier)
    items, logistic, labels = [], [], []
    probabilities = {name: r['scores'] for name, r in record['models'].items()}
    for i, row in enumerate(held):
        uid, text = row['uid'], row['instruction']
        expected = project(text, gold[uid])
        labels.append(expected)
        # Reuse the exact same controls, including the old source-preserving LoRA vote.
        controls = dict(large=text_model(text)['cuts'],
                        large_guided=text_model(text, guidance[uid], attach_end=True)['cuts'])
        logistic.append([1./(1.+math.exp(-text_model.log_odds(f))) for f in features(text)])
        models = record['models']
        cuts = {name: decode(values[i], models[name]['threshold']) for name, values in probabilities.items()}
        cuts['context_unbounded'] = decode(probabilities['context'][i], models['context']['threshold'], None)
        cuts.update(controls)
        scores = {key: boundary_metrics(text, expected, indices) for key, indices in cuts.items()}
        items.append(dict(uid=uid, key=(row['scene'], row['route']), scores=scores,
                          target=expected, cuts=cuts, new_start=row['sha256'] not in reserved))
    probabilities['large'] = logistic
    valid = [i for i, cuts in enumerate(labels)
             if None not in cuts and cuts == sorted(set(cuts)) and all(0 < k <= len(logistic[i]) for k in cuts)]
    selected = [labels[i] for i in valid]
    quality = {key: calibration(selected, [values[i] for i in valid]) for key, values in probabilities.items()}
    panel = dict(weights=weights, prediction_sha256=digest(blob), valid_labels=len(valid),
                 over_six=sum(len(s) > 5 for s in labels), calibration=quality)
    for name, subset in [('held', items), ('new_start', [r for r in items if r['new_start']])]:
        panel[name] = summarize_subset(subset, name, prior[name])
        print('SCORED', name, panel[name]['correct'], panel[name]['paired']['context_minus_large']['complete'])
    write_record(folder/'scores.json', items)
    write_record(folder/'benchmark.json', panel)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--starts', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--clauses', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.starts and not args.archive and not args.clauses:
        predict(args.folder, args.starts)
    elif args.archive and args.clauses and not args.starts:
        score(args.folder, args.archive, args.clauses)
    else:
        parser.error('Use --starts for prediction or --archive and --clauses for scoring')
