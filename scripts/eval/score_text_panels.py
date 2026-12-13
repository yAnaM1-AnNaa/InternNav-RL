"""Score sealed gap predictions against public FGR2R labels without conflating text and navigation."""
import argparse
import ast
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from internnav.model.utils.context_boundaries import decode
from internnav.model.utils.instruction_spans import partition, project, words
from internnav.model.utils.route_outline import InvalidOutline
from internnav.model.utils.tagged_outline import ContextOutline
from scripts.eval.predict_start_outlines import digest
from scripts.eval.predict_text_panels import ALL, FIXED, check, weights
from scripts.eval.route_boundaries import measures
from scripts.eval.run_interactive import write_record
from scripts.eval.score_clause_adapter import cohort
from scripts.eval.score_clause_transfer import FROZEN, normalize, references
from scripts.eval.text_panels import PANELS, corpus, inputs
from scripts.train.fit_context_boundaries import fingerprint
from scripts.train.fit_fgr_boundaries import registered_corpus
from scripts.train.fit_wordpiece_boundaries import DATA_ID

FIELDS = ('complete', 'boundary_f1', 'executable', 'valid', 'unbounded', 'mean_instruction_bce')


def public_labels(routes):
    targets = {}
    for r in routes:
        groups = r.get('new_instructions')
        if isinstance(groups, str):
            try:
                groups = ast.literal_eval(groups)
            except (SyntaxError, ValueError):
                groups = None
        instructions = r['instructions']
        for i, source in enumerate(instructions):
            key = f"{r['scan']}/{r['path_id']}/{i}"
            if key in targets:
                raise ValueError('Duplicate source key')
            cuts = None
            reason = None
            if not isinstance(groups, list) or len(groups) != len(instructions):
                reason = 'count_or_corrupt'
            else:
                clauses = groups[i]
                if not isinstance(clauses, list) or not clauses or not all(
                        isinstance(row, list) and row and all(isinstance(w, str) and w.strip() for w in row)
                        for row in clauses):
                    reason = 'empty_or_malformed'
                else:
                    cuts = project(source, [' '.join(row) for row in clauses])
                    if None in cuts:
                        reason = 'unmatched'
                    elif cuts != sorted(set(cuts)):
                        reason = 'repeated'
                    elif cuts and not 1 <= cuts[0] <= cuts[-1] < len(words(source)):
                        reason = 'outside'
            targets[key] = (cuts if not reason else None, reason)
    return targets


def targets_for(folder, archive, clauses, name, rows):
    if name == 'held':
        chosen, views, tasks = cohort(archive)
        if [r['uid'] for r in rows] != [r['uid'] for r in chosen] or digest(clauses) != FROZEN['clauses']:
            raise ValueError('Incompatible held labels')
        gold = references(views, tasks, json.loads(clauses.read_bytes()))
        out = {r['uid']: (project(r['instruction'], gold[r['uid']]), None) for r in rows}
    else:
        out = public_labels(corpus(folder, name)[0])
    if list(out) != [r['uid'] for r in rows]:
        raise ValueError('Reference identifiers differ')
    return out


def threshold(root, archive, key):
    if key == 'large':
        return json.loads((archive/'fgr_split/large.json').read_bytes())['threshold']
    if key in FIXED:
        return json.loads((root/'context/summary.json').read_bytes())['models'][key]['development']['chosen']['threshold']
    return json.loads((root/'encoder/training'/(key+'.json')).read_bytes())['development']['chosen']['threshold']


def load_predictions(root, archive, panel, inputs_file, rows, models):
    result, provenance = {}, {}
    for name in models:
        path = root/'transfer/predictions'/panel/(name+'.json')
        values = json.loads(path.read_bytes())
        _, signature = weights(root, archive, name)
        if (values['panel'] != panel or values['name'] != name or values['source'] != digest(inputs_file)
                or values['weights'] != signature or values['threshold'] != threshold(root, archive, name)
                or values['ids'] != [r['uid'] for r in rows]):
            raise ValueError('Unregistered prediction metadata or different cutoff')
        check(rows, values['probabilities'])
        result[name] = values['threshold'], values['probabilities']
        provenance[name] = dict(weights=signature, threshold=values['threshold'], file=digest(path))
    return result, provenance


def measure(text, expected, scores, cutoff):
    if len(set(expected)) != len(expected) or any(k is None or not 1 <= k <= len(scores) for k in expected):
        raise ValueError('Invalid label')
    cuts = decode(scores, cutoff)
    uncapped = decode(scores, cutoff, limit=None)
    spans = partition(text, cuts)
    if ''.join(row['text'] for row in spans) != text:
        raise ValueError('Content lost')
    valid = True
    try:
        if (len(text) > 1000 or '<|' in text or any(not c.isprintable() and c not in '\r\n\t' for c in text)):
            raise InvalidOutline('Unusable original text')
        ContextOutline.commands(dict(spans=spans))
    except InvalidOutline:
        valid = False
    result = measures(expected, cuts)
    nll = brier = 0.
    for i, p in enumerate(scores, 1):
        y = int(i in expected)
        brier += (p-y)**2
        nll -= math.log(max(p if y else 1.-p, 1.e-15))
    return dict(complete=int(cuts == expected), boundary_f1=result['boundary_f1'], valid=int(valid),
                unbounded=int(uncapped == expected), executable=int(valid and cuts == expected),
                nll=nll, brier=brier, gaps=len(scores), mean_instruction_bce=nll/max(1, len(scores)),
                tp=len(set(cuts) & set(expected)), predicted=len(cuts), reference=len(expected))


def report(items, models, *, draws=5000):
    if not items or len(set(r['uid'] for r in items)) != len(items):
        raise ValueError('Duplicate or empty benchmark')
    groups = defaultdict(list)
    for r in items:
        groups[(r['scene'], r['route'])].append(r)
    scenes = sorted({s for s, _ in groups})
    by_scene = Counter(scene for scene, _ in groups)
    sizes = np.array([by_scene[s] for s in scenes])
    indices = np.random.default_rng(42).integers(0, len(scenes), size=(draws, len(scenes)))
    multiplicity = np.stack([(indices == i).sum(axis=1) for i in range(len(scenes))], axis=1)
    denominator = multiplicity @ sizes
    per_scene, success, methods = {}, {}, {}

    def table(values):
        return dict(zip(FIELDS, values.tolist(), strict=True))

    for method in models:
        rows = [r['scores'][method] for r in items]
        sums = {k: math.fsum(v[k] for v in rows) for k in rows[0]}
        matrix = defaultdict(list)
        for (scene, _), members in groups.items():
            matrix[scene].append(np.mean([[r['scores'][method][k] for k in FIELDS] for r in members], axis=0))
        totals = np.stack([np.sum(matrix[s], 0) for s in scenes])
        per_scene[method] = totals
        success[method] = np.array([v['complete'] for v in rows], bool)
        methods[method] = dict(correct=int(sums['complete']), accuracy=sums['complete']/len(rows),
                               rejected=int(len(rows)-sums['valid']), executable=int(sums['executable']),
                               unbounded=int(sums['unbounded']), gaps=int(sums['gaps']),
                               gap_bce=sums['nll']/sums['gaps'], brier=sums['brier']/sums['gaps'],
                               precision=sums['tp']/sums['predicted'] if sums['predicted'] else None,
                               recall=sums['tp']/sums['reference'] if sums['reference'] else None,
                               by_scene={s: table(totals[i]/sizes[i]) for i, s in enumerate(scenes)},
                               route_macro=table(totals.sum(axis=0)/len(groups)))
    pairs = {}
    for j, trial in enumerate(models):
        for base in models[:j]:
            if (base not in ('large', 'local', 'context') and
                    base.split('_')[1:] != trial.split('_')[1:]):
                continue
            delta = per_scene[trial]-per_scene[base]
            boot = (multiplicity @ delta)/denominator[:, None]
            ci = np.quantile(boot, [.025, .975], axis=0).T
            gain = int((success[trial] & ~success[base]).sum())
            lost = int((~success[trial] & success[base]).sum())
            pairs[trial+'_minus_'+base] = dict(delta=table(delta.sum(axis=0)/len(groups)),
                                               ci95=dict(zip(FIELDS, ci.tolist(), strict=True)),
                                               gained=gain, lost=lost)
    return dict(n=len(items), routes=len(groups), scenes=len(scenes), methods=methods, paired=pairs,
                over_six=sum(len(row['reference'])>5 for row in items), bootstrap=dict(draws=draws, seed=42,
                                                                                     unit='scene'))

def evaluate(args, panel, sources):
    root, archive = args.root, args.archive
    models = [key for key in ALL if key in args.models]
    if not models or len(set(args.models)) != len(args.models):
        raise ValueError('Need distinct models')
    source = root/'transfer/inputs'/(panel+'.json')
    manifest = inputs(root/'corpus', archive, panel)
    if manifest != json.loads(source.read_bytes()):
        raise ValueError('Wrong inference inputs')
    rows = manifest['rows']
    predictions, run = load_predictions(root, archive, panel, source, rows, models)
    labels = targets_for(root/'corpus', archive, args.clauses, panel, rows)
    texts, paths = sources
    main, clean = [], []
    reasons = Counter()
    excluded = []
    overlap = Counter()
    for i, row in enumerate(rows):
        key, text = row['uid'], row['instruction']
        route_key = row['scene'], str(row['route'])
        duplicate_text = normalize(text) in texts
        duplicate_route = route_key in paths
        overlap.update(text=int(duplicate_text), route=int(duplicate_route),
                       either=int(duplicate_route or duplicate_text))
        target, reason = labels[key]
        if reason:
            reasons[reason] += 1
            excluded.append(dict(uid=key, reason=reason))
            continue
        scores = {name: measure(text, target, seq[i], cutoff) for name, (cutoff, seq) in predictions.items()}
        item = dict(uid=key, scene=row['scene'], route=row['route'], reference=target, scores=scores)
        main.append(item)
        if not (duplicate_text or duplicate_route):
            clean.append(item)
    primary = report(main, models)
    if panel == 'held':
        baseline = json.loads((root/'context/benchmark.json').read_bytes())['held']
        for method in models:
            if method in FIXED and primary['methods'][method]['correct'] != baseline['correct'][method]:
                raise ValueError('Known held results have not been reproduced')
    result = dict(panel=panel, source=digest(source), predictions=run, original=len(rows),
                  scenes=manifest['scenes'], routes=manifest['routes'], excluded=excluded,
                  reasons=dict(reasons), overlap=dict(overlap), main=primary,
                  lower_bound={k: v['correct']/len(rows) for k, v in primary['methods'].items()})
    if len(clean) != len(main):
        result['distinct'] = report(clean, models) if clean else None
    else:
        result['distinct'] = 'same_as_main'
    output = root/'transfer/scores'/args.tag/panel
    write_record(output/'values.json', main)
    result['values_sha256'] = digest(output/'values.json')
    write_record(output/'summary.json', result)
    print('PANEL', panel, len(rows), len(main), dict(reasons), dict(overlap))
    for name, m in primary['methods'].items():
        print('SCORED', panel, name, m['correct'], round(m['gap_bce'], 6),
              round(m['route_macro']['complete'], 5), 'invalid', m['rejected'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('train', 'dev', 'starts', 'manifest', 'clauses', 'root', 'archive'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--exclude', type=Path, nargs=2, required=True)
    parser.add_argument('--models', choices=ALL, nargs='+', default=list(FIXED))
    parser.add_argument('--panels', choices=PANELS, nargs='+', default=list(PANELS))
    parser.add_argument('--tag', choices=['fixed', 'first', 'complete'], required=True)
    options = parser.parse_args()
    training, validation = registered_corpus(options)
    if fingerprint([training, validation]) != DATA_ID:
        raise ValueError('Training labels changed')
    corpus_text = {normalize(row['goal']) for row in training+validation}
    corpus_keys = {tuple(row['key'][:2]) for row in training+validation}
    for cohort_name in options.panels:
        evaluate(options, cohort_name, (corpus_text, corpus_keys))
