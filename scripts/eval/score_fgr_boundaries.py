"""Evaluate small and scaled in-domain text baselines on exactly the frozen FGR2R camera cohorts."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from internnav.model.utils.instruction_spans import BoundaryModel, project
from scripts.eval.capture_route_starts import sample_hash
from scripts.eval.goal_diagnostics import macro, paired_bootstrap
from scripts.eval.interactive_vln import route_episodes
from scripts.eval.predict_start_outlines import digest, read_starts, verify_rows
from scripts.eval.route_boundaries import measures
from scripts.eval.run_interactive import write_record
from scripts.eval.score_clause_transfer import FROZEN, excluded_routes, references
from scripts.eval.source_retention import outline, retention
from scripts.train.fit_fgr_boundaries import ARCHIVE

PAIRS = (('small', 'large'), ('large', 'large_attach'), ('large', 'large_vote'),
         ('large_attach', 'large_guided'), ('lexical_attach', 'large'), ('source', 'large'))


def estimate(row, target, generated, models):
    text = row['instruction']
    expected = project(text, target)
    scores = {}
    for name, key, vote, attach in (
        ('lexical_attach', 'frozen', False, True),
        ('small', 'small', False, False), ('small_attach', 'small', False, True),
        ('large', 'large', False, False), ('large_attach', 'large', False, True),
        ('large_vote', 'large', True, False), ('large_guided', 'large', True, True),
    ):
        result = models[key](text, generated if vote else None, attach_end=attach)
        steps = [v['text'] for v in result['spans']]
        if ''.join(steps) != text:
            raise ValueError('Source sequence changed')
        flags = measures(expected, project(text, steps))
        scores[name] = dict(complete=flags['exact_splits'], boundary_f1=flags['boundary_f1'],
                            count=flags['correct_count'])
    flags = measures(expected, project(text, generated), valid=bool(generated))
    scores['source'] = dict(complete=flags['exact_splits'] * retention(text, generated)['verbatim_words'],
                            boundary_f1=flags['boundary_f1'], count=flags['correct_count'])
    return dict(uid=row['uid'], key=(row['scene'], row['route']), scores=scores)


def summarize(items, replicates=5000, *, pairs=PAIRS):
    if not items or len({r['uid'] for r in items}) != len(items):
        raise ValueError('Empty or repeated sample')
    grouped = defaultdict(lambda: defaultdict(list))
    for record in items:
        for label, stats in record['scores'].items():
            grouped[label][record['key']].append(stats)
    if any(len(v) != 3 for groups in grouped.values() for v in groups.values()):
        raise ValueError('Incomplete route triplet')
    means = {label: {k: macro(v) for k, v in group.items()} for label, group in grouped.items()}
    paired = {}
    for ref, alt in pairs:
        if means[ref].keys() != means[alt].keys():
            raise ValueError('Mismatched routes')
        paired[alt+'_minus_'+ref] = paired_bootstrap(means[ref], means[alt], replicates, 42)
    return dict(instructions=len(items), routes=len(means['large']), scenes=len({r['key'][0] for r in items}),
                uid_sha256=sample_hash(r['uid'] for r in items), paired=paired, replicates=replicates, seed=42,
                route_macro={k: macro(list(v.values())) for k, v in means.items()})


def run(root, clauses):
    weights = root/'fgr_split'
    manifest = json.loads((weights/'training.json').read_bytes())
    if manifest['archive'] != ARCHIVE:
        raise ValueError('Unknown training split')
    paths = {k: weights/(k+'.json') for k in ('small', 'large')}
    if any(digest(path) != manifest['settings'][k]['weights'] for k, path in paths.items()):
        raise ValueError('Weights changed since fitting')
    paths['frozen'] = root/'boundary.json'
    data = root/'raw/val_unseen.json.gz'
    original = json.loads((root/'transfer.json').read_bytes())
    starts, predictions = root/'ce_starts/starts.jsonl', root/'ce_predict/predictions.jsonl'
    if (digest(paths['frozen']) != FROZEN['text'] or digest(clauses) != FROZEN['clauses']
            or digest(data) != FROZEN['raw'] or digest(starts) != original['camera']
            or digest(predictions) != original['predictions'] or original['fingerprints'] != FROZEN):
        raise ValueError('Unregistered annotations or predictions')
    rows = read_starts(starts)
    outputs = [json.loads(line) for line in predictions.read_bytes().splitlines()]
    verify_rows(rows, outputs)
    tasks = {r.uid: r for r in route_episodes(data)}
    excluded = excluded_routes([root/p for p in ('ce_main/direct', 'ce_extra/direct', 'ce_distant_prior/stationary')], tasks)
    reserved = {r['sha256'] for r in rows if (r['scene'], r['route']) in excluded}
    lookup = references(rows, tasks, json.loads(clauses.read_bytes()))
    models = {k: BoundaryModel.load(path) for k, path in paths.items()}
    items = [estimate(row, lookup[row['uid']], outline(output['answers']['source']), models)
             for row, output in zip(rows, outputs, strict=True)]
    result = dict(weights={k: digest(path) for k, path in paths.items()})
    for label, cohort, selected in (
        ('held', 'held', [item for item in items if item['key'] not in excluded]),
        ('new_start', 'new_start', [item for item, row in zip(items, rows) if row['sha256'] not in reserved]),
        ('full', 'all', items),
    ):
        report = summarize(selected)
        if report['uid_sha256'] != FROZEN[cohort]:
            raise ValueError('Cohort changed')
        for check in ('lexical_attach', 'source'):
            for metric in ('complete', 'boundary_f1'):
                if abs(report['route_macro'][check][metric]-original[label]['route_macro'][check][metric]) > 1e-12:
                    raise ValueError('Frozen control mismatch')
        result[label] = report
        print(label, report['instructions'], report['paired']['large_minus_small']['complete'], flush=True)
    write_record(weights/'summary.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--clauses', required=True, type=Path)
    args = parser.parse_args()
    run(args.root, args.clauses)
