"""Measure source-word retention and boundary fidelity with and without LoRA split proposals."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from internnav.model.utils.instruction_spans import END, WORD, BoundaryModel, project
from internnav.model.utils.route_outline import parse_outline
from scripts.eval.goal_diagnostics import macro, paired_bootstrap
from scripts.eval.interactive_policy import split_sentences
from scripts.eval.route_boundaries import check_splits, load, measures
from scripts.eval.route_fidelity import collect_actions
from scripts.eval.run_interactive import write_record
from scripts.train.outline_examples import source_targets

DIRECTION = {'left', 'right', 'straight', 'forward', 'ahead'}


def words(text):
    return WORD.findall(text.casefold())


def retention(goal, steps):
    a, b = words(goal), words(' '.join(steps))
    counts = dict(verbatim_words=int(a == b))
    for kind, vocab in (('end', END), ('direction', DIRECTION)):
        x, y = ([w for w in tokens if w in vocab] for tokens in (a, b))
        counts.update({kind + '_present': int(bool(x)),
                       kind + '_lost': int(bool(x) and not y),
                       kind + '_added': int(not x and bool(y)),
                       kind + '_changed': int(x != y)})
    return counts


def outline(text):
    try:
        return parse_outline(text)
    except ValueError:
        return []


def variants(row, model, sequential, plan, replacement=None):
    goal, targets, key = row['goal'], row['targets'], row['key']
    if (not plan or (plan['scene'], plan['route'], plan['instruction'], plan['reference'])
            != (key[0], key[1], goal, targets) or len(sequential) != len(targets)):
        raise ValueError('Expected the same instruction in every source')
    for j, item in enumerate(sequential):
        if ((item['scene_id'], str(item['route_id']), str(item['episode_id'])) != key or
                (item['input_goal'], item['expected'], item['step_index']) != (goal, targets[j], j)):
            raise ValueError('Inconsistent decision history')
    reference, _ = collect_actions(targets)
    prediction, terminal = collect_actions([item['generated'] for item in sequential])
    rgb, gray = (outline(plan['answers'][k]) for k in ('rgb', 'gray'))
    yield 'reference', reference, True, {}
    sentences, end = collect_actions(['NEXT ' + s for s in split_sentences(goal)] + ['DONE'])
    yield 'sentence', sentences, end == 'DONE', {}
    yield 'stepwise', prediction, bool(prediction) and terminal == 'DONE', {}
    yield 'outline', rgb, bool(rgb), {}
    methods = [('lexical', None), ('guided', rgb), ('gray_guided', gray),
               ('lexical_attach', None), ('guided_attach', rgb)]
    if replacement is not None:
        if any(replacement[k] != plan[k] for k in ('scene', 'route', 'line', 'instruction', 'reference')):
            raise ValueError('Replacement model evaluated on different inputs')
        for field, label in [('rgb', 'trained'), ('gray', 'trained_gray')]:
            source = outline(replacement['answers'][field])
            yield label, source, bool(source), {}
            if field == 'rgb':
                methods.append(('trained_guided', source))
                methods.append(('trained_attach', source))
    for name, proposal in methods:
        result = model(goal, proposal, attach_end=name.endswith('_attach'))
        parts = [span['text'] for span in result['spans']]
        if ''.join(parts) != goal or project(goal, parts) != result['cuts']:
            raise ValueError('Invalid source span partition')
        extra = dict(used_outline=int(result['used_outline']),
                     long_span=int(any(len(s.strip()) > 180 for s in parts)))
        yield name, parts, True, extra


def indexed(plans):
    items = {}
    for item in plans:
        if item['line'] in items:
            raise ValueError('Duplicate proposal')
        items[item['line']] = item
    return items


def evaluate(dataset, model, predictions, plans, *, replacement=None, replicates=5000):
    by_line = defaultdict(list)
    for row in predictions:
        if row['mode'] == 'self_history':
            by_line[row['episode_line']].append(row)
    by_outline = indexed(plans)
    other = indexed(replacement) if replacement is not None else None
    if other is not None and other.keys() != by_outline.keys():
        raise ValueError('Replacement requires all original instructions')
    grouped = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(Counter)
    adjusted = 0
    for row in dataset:
        n, key = row['line'], row['key'][:2]
        labels = [t[5:] for t in row['targets'][:-1]]
        expected = [words(t) for t in labels]
        reference = source_targets(row['goal'], labels)
        source_cuts = project(row['goal'], reference)
        adjusted += sum(a != b for a, b in zip(source_cuts, row['splits'], strict=True))
        methods = variants(row, model, by_line.pop(n, []), by_outline.pop(n, None),
                           other[n] if other is not None else None)
        for name, steps, valid, extra in methods:
            stats = retention(row['goal'], steps)
            counts[name].update(stats)
            counts[name].update(extra)
            counts[name]['invalid'] += int(not valid)
            if name == 'reference':
                continue
            predicted = project(row['goal'], steps)
            metrics = measures(row['splits'], predicted, valid=valid)
            metrics['exact_route'] = float(valid and expected == [words(s) for s in steps])
            metrics['source_exact'] = float(valid and [words(s) for s in reference] == [words(s) for s in steps])
            metrics['source_boundary_f1'] = measures(source_cuts, predicted, valid=valid)['boundary_f1']
            metrics['verbatim_words'] = float(stats['verbatim_words'])
            metrics['end_loss'] = float(stats['end_lost']) if stats['end_present'] else None
            grouped[name][key].append(metrics)
    if by_line or by_outline or not dataset:
        raise ValueError('Unmatched or empty predictions')
    estimates = {name: {key: macro(rows) for key, rows in group.items()} for name, group in grouped.items()}
    comparisons = {}
    paired = [('lexical', 'guided'), ('outline', 'guided'), ('gray_guided', 'guided'),
              ('sentence', 'guided_attach'), ('lexical_attach', 'guided_attach')]
    if other is not None:
        paired.extend([('outline', 'trained'), ('trained_gray', 'trained'), ('lexical', 'trained'),
                       ('guided', 'trained_guided'), ('guided_attach', 'trained_attach'),
                       ('lexical_attach', 'trained_attach')])
    for ref, alt in paired:
        comparisons[f'{alt}_minus_{ref}'] = paired_bootstrap(estimates[ref], estimates[alt], replicates, 42)
    return dict(instructions=len(dataset), routes=len(estimates['guided']), adjusted=adjusted,
                scenes=len({key[0] for key in estimates['guided']}),
                counts={name: dict(c) for name, c in counts.items()},
                route_macro={name: macro(list(rows.values())) for name, rows in estimates.items()},
                paired=comparisons, bootstrap=dict(draws=replicates, seed=42, unit='scene'))


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', nargs='+', type=Path, required=True)
    parser.add_argument('--stepwise', nargs='+', type=Path, required=True)
    parser.add_argument('--outline', nargs='+', type=Path, required=True)
    parser.add_argument('--replacement', nargs='+', type=Path, help='Optional source-supervised outline outputs')
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if any(paths and len(paths) != len(args.test) for paths in (args.stepwise, args.outline, args.replacement)):
        parser.error('Expected one set of predictions per test split')
    model = BoundaryModel.load(args.weights)
    datasets = list(map(load, args.test))
    check_splits(*datasets)
    result = dict(weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(), test=[])
    for i, (rows, step, plan, path) in enumerate(zip(datasets, args.stepwise, args.outline, args.test)):
        replacement = read(args.replacement[i]) if args.replacement else None
        score = evaluate(rows, model, read(step), read(plan), replacement=replacement)
        score['manifest_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        paths = [step, plan] + ([args.replacement[i]] if args.replacement else [])
        score['prediction_sha256'] = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
        result['test'].append(score)
        print(score['instructions'], {k: round(v['boundary_f1'], 4) for k, v in score['route_macro'].items()})
    write_record(args.output, result)


if __name__ == '__main__':
    main()
