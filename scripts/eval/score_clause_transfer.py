"""Compare frozen segmenters to unmodified FGR2R clauses after start-view inference."""
import argparse
import ast
import json
from collections import Counter, defaultdict
from pathlib import Path

from internnav.model.utils.instruction_spans import BoundaryModel, project
from scripts.eval.capture_route_starts import group_starts, sample_hash
from scripts.eval.goal_diagnostics import macro, paired_bootstrap
from scripts.eval.interactive_policy import split_sentences
from scripts.eval.interactive_vln import route_episodes
from scripts.eval.predict_start_outlines import digest, read_starts, verify_rows
from scripts.eval.route_boundaries import measures
from scripts.eval.run_interactive import write_record
from scripts.eval.source_retention import outline, retention

# Frozen before running either adapter on the R2R-CE start views. See fgr_transfer_plan.md.
FROZEN = {
    'original': '6d490a704f834e28cbad26714d188feccf67091002dd5206ff6df5409c85e757',
    'source': 'b6cbdc7620307405cdecd87399ea189fbd45efbf7aa68f27214d78bc081a60bc',
    'text': '5d8fada9219d721d54ac6c1a3ac5f7bbf8afe718396caf2d486b13904c7d7952',
    'clauses': '9f15b5ac72b444e02d61c4eac44935508cf3c6cf2d8fdd5a0e13df3f52accbf0',
    'raw': 'd173d8028537f30ab652dc5d24ead737e2b6010b6a4599f974351685710d18e8',
    'all': 'a31b6605f43d6beab8be0465d7b1beae1b9bfdbcc7dda709c93e360c7b6e3d4c',
    'held': '6eadc5afae099d578ceaa1c669672bed08df7d9681bc0d06846a356beb90d068',
    'new_start': '3f63729ecdb2be57091fd85a3d31c970dc3bc2c5d8bde8b122b8c9672d8ed461',
}


def normalize(s):
    return ' '.join(s.casefold().split())


def references(starts, tasks, routes):
    """Join only on scene and full source. Require one path per triplet and one triplet per path."""
    index = defaultdict(list)
    for row in routes:
        groups = row['new_instructions']
        if isinstance(groups, str):
            groups = ast.literal_eval(groups)
        for text, clauses in zip(row['instructions'], groups, strict=True):
            index[row['scan'], normalize(text)].append((row['path_id'], clauses))
    ids = {r['uid'] for r in starts}
    if len(ids) != len(starts) or ids != tasks.keys():
        raise ValueError('Expected one camera per instruction')
    paths, routes_seen, result = {}, {}, {}
    for row in starts:
        task = tasks[row['uid']]
        key = task.scene, task.route
        if (row['scene'], row['route'], row['instruction']) != (*key, task.instruction):
            raise ValueError('Mismatched instruction or route')
        hits = index[task.scene, normalize(task.instruction)]
        if len(hits) != 1:
            raise ValueError('Expected a unique text match in the same scene')
        path_id, clauses = hits[0]
        if (paths.setdefault(key, path_id) != path_id or
                routes_seen.setdefault((task.scene, path_id), task.route) != task.route):
            raise ValueError('Inconsistent trajectory to FGR2R mapping')
        if not isinstance(clauses, list) or not clauses or not all(
                isinstance(seq, list) and seq and all(isinstance(w, str) for w in seq) for seq in clauses):
            raise ValueError('Malformed public clause sequence')
        result[task.uid] = [' '.join(seq) for seq in clauses]
    return result


def excluded_routes(inputs, tasks):
    seen = set()
    for root in inputs:
        found = set()
        for path in sorted(root.glob('*/*.json')):
            row = json.loads(path.read_bytes())
            task = tasks[row['uid']]
            key = task.scene, task.route
            if (key in seen or key in found or key != (row['task']['scene'], row['task']['route']) or
                    task.instruction != row['task']['instruction']):
                raise ValueError('Overlapping or mismatched interaction exclusions')
            found.add(key)
        if not found:
            raise ValueError('Missing reserved route list')
        seen.update(found)
    return seen


def candidates(goal, answers, model):
    # The text-only punctuation rule has no model output budget or STOP parser.
    yield 'sentence', split_sentences(goal), False
    proposed = {k: outline(v) for k, v in answers.items()}
    for name, steps in proposed.items():
        yield name, steps, False
    for name, label, attach in [('lexical', None, False), ('lexical_attach', None, True),
                                ('original_attach', 'original', True), ('source_vote', 'source', False),
                                ('source_attach', 'source', True), ('gray_attach', 'gray', True)]:
        spans = model(goal, proposed.get(label), attach_end=attach)
        parts = [r['text'] for r in spans['spans']]
        if ''.join(parts) != goal:
            raise ValueError('Lost source content')
        yield name, parts, bool(label and not spans['used_outline'])


def estimate(row, reference, answers, model):
    goal = row['instruction']
    expected = project(goal, reference)
    item = dict(uid=row['uid'], key=(row['scene'], row['route']), steps=len(reference),
                missing=expected.count(None), results={})
    for label, steps, fallback in candidates(goal, answers, model):
        stats = retention(goal, steps)
        pred = project(goal, steps)
        values = measures(expected, pred, valid=bool(steps))
        values['complete'] = values['exact_splits'] * stats['verbatim_words']
        values['word_sequence'] = float(stats['verbatim_words'])
        values['end_loss'] = float(stats['end_lost']) if stats['end_present'] else None
        extra = dict(invalid=int(not steps), fallback=int(fallback), complete=int(values['complete']),
                     unprojected=pred.count(None))
        item['results'][label] = values, {**stats, **extra}
    return item


def summarize(items, *, draws=5000):
    if not items or len({r['uid'] for r in items}) != len(items):
        raise ValueError('Missing or duplicate rows')
    groups = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(Counter)
    for row in items:
        for label, (values, extras) in row['results'].items():
            groups[label][row['key']].append(values)
            counts[label].update(extras)
    if any(len(v) != 3 for rows in groups.values() for v in rows.values()):
        raise ValueError('All three variants must be kept together')
    means = {label: {key: macro(v) for key, v in rows.items()} for label, rows in groups.items()}
    comparisons = {}
    for ref, alt in [('lexical_attach', 'source_attach'), ('sentence', 'source_attach'),
                     ('original_attach', 'source_attach'), ('gray_attach', 'source_attach'),
                     ('original', 'source'), ('gray', 'source'), ('lexical', 'source_vote')]:
        if means[ref].keys() != means[alt].keys():
            raise ValueError('Unpaired routes')
        comparisons[alt+'_minus_'+ref] = paired_bootstrap(means[ref], means[alt], draws, 42)
    scenes = sorted({r['key'][0] for r in items})
    by_scene = {}
    for scene in scenes:
        primary = {label: [v['complete'] for k, v in means[label].items() if k[0] == scene]
                   for label in ('lexical_attach', 'source_attach')}
        by_scene[scene] = dict(routes=len(primary['lexical_attach']),
                               **{k: sum(v)/len(v) for k, v in primary.items()})
    return dict(instructions=len(items), routes=len(means['sentence']), scenes=len(scenes),
                uid_sha256=sample_hash(r['uid'] for r in items), bootstrap=dict(unit='scene', seed=42, draws=draws),
                reference_splits=sum(r['steps']-1 for r in items), unprojected=sum(r['missing'] for r in items),
                unprojected_rows=sum(bool(r['missing']) for r in items), over_six=sum(r['steps']>6 for r in items),
                counts={k: dict(c) for k, c in counts.items()}, by_scene=by_scene, paired=comparisons,
                route_macro={k: macro(list(v.values())) for k, v in means.items()})


def score(args):
    meta = json.loads((args.predictions/'config.json').read_bytes())
    rows = read_starts(args.starts)
    tasks = list(route_episodes(args.episodes))
    group_starts(tasks)
    tasks = {task.uid: task for task in tasks}
    excluded = excluded_routes(args.exclude, tasks)
    held_ids = {uid for uid, task in tasks.items() if (task.scene, task.route) not in excluded}
    used_images = {row['sha256'] for row in rows if row['uid'] not in held_ids}
    new_start_ids = {row['uid'] for row in rows if row['sha256'] not in used_images}
    checks = dict(original=meta['original'], source=meta['source'], text=digest(args.weights),
                  clauses=digest(args.clauses), raw=digest(args.episodes),
                  all=sample_hash(tasks), held=sample_hash(held_ids), new_start=sample_hash(new_start_ids))
    if checks != FROZEN:
        raise ValueError('Models, data or route cohorts differ from the frozen transfer plan')
    if (meta['starts'] != digest(args.starts) or meta['uid_sha256'] != checks['all'] or
            meta['count'] != len(rows)):
        raise ValueError('Predictions do not match the camera manifest')
    path = args.predictions/'predictions.jsonl'
    predictions = [json.loads(line) for line in path.read_bytes().splitlines()]
    if len(rows) != len(predictions):
        raise ValueError('Missing generated outputs')
    verify_rows(rows, predictions)
    lookup = references(rows, tasks, json.loads(args.clauses.read_bytes()))
    model = BoundaryModel.load(args.weights)
    items = [estimate(row, lookup[row['uid']], pred['answers'], model) for row, pred in zip(rows, predictions)]
    scores = dict(fingerprints=checks, predictions=digest(path), camera=digest(args.starts),
                  batch_size=meta['batch_size'])
    for tag, ids in [('held', held_ids), ('new_start', new_start_ids), ('full', set(tasks))]:
        trial = summarize([item for item in items if item['uid'] in ids])
        trial['images'] = len({row['sha256'] for row in rows if row['uid'] in ids})
        scores[tag] = trial
        print(tag, trial['instructions'], trial['routes'], trial['scenes'],
              trial['paired']['source_attach_minus_lexical_attach']['complete'])
    write_record(args.output, scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('episodes', 'starts', 'clauses', 'weights', 'predictions', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--exclude', type=Path, nargs='+', required=True,
                        help='One logged policy folder per reserved interaction cohort')
    score(parser.parse_args())
