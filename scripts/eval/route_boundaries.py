"""Project action boundaries onto instruction words and compare with a supervised text control."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from internnav.model.utils.instruction_spans import BoundaryModel, features, project
from internnav.model.utils.route_outline import parse_outline
from scripts.eval.goal_diagnostics import macro, paired_bootstrap
from scripts.eval.interactive_policy import split_sentences
from scripts.eval.route_fidelity import collect_actions
from scripts.eval.run_interactive import write_record


def measures(expected, predicted, *, valid=True):
    """A boundary is an internal split, excluding the beginning and end of the instruction."""
    matched = len((set(expected) & set(predicted)) - {None})
    size = len(expected) + len(predicted)
    return dict(exact_splits=float(valid and None not in expected and predicted == expected),
                boundary_f1=float(valid)*(2*matched/size if size else 1.),
                multi_f1=float(valid)*2*matched/size if expected else None,
                correct_count=float(valid and len(expected) == len(predicted)),
                signed_count_error=float(len(predicted) - len(expected)), valid=float(valid))


def load(path):
    data = []
    seen = set()
    for i, line in enumerate(path.read_text(encoding='utf8').splitlines(), 1):
        if line.strip():
            r = json.loads(line)
            key = (r['scene_id'], str(r['route_id']), str(r['episode_id']))
            if key in seen:
                raise ValueError('Duplicate episode')
            seen.add(key)
            targets = [s['target'] for s in r['steps']]
            steps, terminal = collect_actions(targets)
            if terminal != 'DONE' or not steps or len(steps)+1 != len(targets):
                raise ValueError('Incomplete reference')
            data.append(dict(key=key, line=i, goal=r['goal'], targets=targets, splits=project(r['goal'], steps)))
    if not data:
        raise ValueError('Empty input')
    return data


def fit(training, dev, *, export=None):
    import numpy as np
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    vocab = DictVectorizer()
    x, y = [], []
    for row in training:
        for index, features_i in enumerate(features(row['goal']), 1):
            x.append(features_i)
            y.append(index in row['splits'])
    model = LogisticRegression(C=1., solver='liblinear', max_iter=300, random_state=42)
    model.fit(vocab.fit_transform(x), y)

    def scores(text):
        vec = list(features(text))
        return model.predict_proba(vocab.transform(vec))[:, 1] if vec else np.empty(0)

    def cuts(values, threshold):
        # Respect the same six-part maximum. Ties prefer earlier words.
        order = np.argsort(-values, kind='stable')
        return sorted(int(j)+1 for j in order[:5] if values[j] >= threshold)

    prepared = [(r, scores(r['goal'])) for r in dev]
    grid = []
    for threshold in [i/20 for i in range(2, 19)]:
        grouped = defaultdict(list)
        for row, values in prepared:
            grouped[row['key'][:2]].append(measures(row['splits'], cuts(values, threshold)))
        score = macro([macro(rows) for rows in grouped.values()])['boundary_f1']
        grid.append((score, threshold))
    _, threshold = max(grid, key=lambda x: (x[0], -abs(x[1]-.5)))
    settings = dict(threshold=threshold, dev_f1_by_threshold={str(t): v for v, t in grid},
                    train_rows=len(training), dev_rows=len(dev), candidates=len(x), positives=sum(y))
    if export is not None:
        weights = {key: float(value) for key, value in zip(vocab.get_feature_names_out(), model.coef_[0])}
        params = dict(format=BoundaryModel.FORMAT, threshold=threshold,
                      intercept=float(model.intercept_[0]), weights=weights)
        portable = BoundaryModel(params)
        for row in training + dev:
            text = row['goal']
            if portable(text)['cuts'] != cuts(scores(text), threshold):
                raise ValueError('Export changed classifier predictions')
        write_record(export, params)
    return lambda text: cuts(scores(text), threshold), settings


def evaluate(dataset, classifier, *, stepwise=None, outline=None):
    online = defaultdict(list)
    for pred in stepwise or ():
        if pred['mode'] == 'self_history':
            online[pred['episode_line']].append(pred)
    planned = {}
    for pred in outline or ():
        if pred['line'] in planned:
            raise ValueError('Duplicated outline')
        planned[pred['line']] = pred
    lines = {r['line'] for r in dataset}
    if (stepwise is not None and online.keys() != lines) or (outline is not None and planned.keys() != lines):
        raise ValueError('Missing or extra predictions')
    grouped = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(Counter)
    for r in dataset:
        line = r['line']
        key = r['key'][:2]
        goal = r['goal']
        expected = r['splits']
        variants = {'sentence': (project(goal, split_sentences(goal)), True),
                    'logistic': (classifier(goal), True)}
        if online:
            sequence = online[line]
            if ([item['step_index'] for item in sequence] != list(range(len(r['targets']))) or
                    [item['expected'] for item in sequence] != r['targets'] or any(
                        (item['scene_id'], item['route_id']) != key or item['input_goal'] != goal for item in sequence)):
                raise ValueError('Mismatched stepwise predictions')
            predicted, end = collect_actions([v['generated'] for v in sequence])
            # A step list that never ends is not an exact segmentation.
            variants['stepwise'] = (project(goal, predicted), bool(predicted) and end == 'DONE')
        if planned:
            item = planned[line]
            if (item['instruction'] != goal or item['reference'] != r['targets'] or
                    (item['scene'], item['route']) != key):
                raise ValueError('Mismatched outline predictions')
            try:
                predicted = parse_outline(item['answers']['rgb'])
            except ValueError:
                predicted = []
            variants['outline'] = (project(goal, predicted), bool(predicted))
        for name, (predicted, valid) in variants.items():
            values = measures(expected, predicted, valid=valid)
            grouped[name][key].append(values)
            counts[name].update(dict(correct=int(values['exact_splits']), predicted=len(predicted),
                                     unaligned=predicted.count(None), invalid=int(not valid)))
    means = {name: {key: macro(rows) for key, rows in group.items()} for name, group in grouped.items()}
    return dict(instructions=len(dataset), routes=len(means['sentence']), scenes=len({r['key'][0] for r in dataset}),
                reference_splits=sum(len(r['splits']) for r in dataset),
                unaligned_reference=sum(r['splits'].count(None) for r in dataset),
                counts={k: dict(v) for k, v in counts.items()},
                route_macro={k: macro(list(rows.values())) for k, rows in means.items()},
                vs_text={k: paired_bootstrap(means['logistic'], rows, 5000, 42)
                         for k, rows in means.items() if k != 'logistic'})


def check_splits(*datasets):
    scenes = set()
    for rows in datasets:
        here = {r['key'][0] for r in rows}
        if not here or scenes.intersection(here):
            raise ValueError('Missing or overlapping scenes across train, dev, or evaluation')
        scenes.update(here)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True, type=Path)
    parser.add_argument('--dev', required=True, type=Path)
    parser.add_argument('--test', nargs='+', required=True, type=Path)
    parser.add_argument('--stepwise', nargs='+', type=Path)
    parser.add_argument('--outline', nargs='+', type=Path)
    parser.add_argument('--export', type=Path, help='Optional inference weights in portable JSON format')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if any(paths and len(paths) != len(args.test) for paths in (args.stepwise, args.outline)):
        parser.error('Supply one predictions file per test split')
    train, dev, *tests = map(load, (args.train, args.dev, *args.test))
    check_splits(train, dev, *tests)
    classifier, report = fit(train, dev, export=args.export)
    print('dev threshold', report['threshold'], 'max route F1', max(report['dev_f1_by_threshold'].values()))
    report['test'] = []
    for i, rows in enumerate(tests):
        def read(paths):
            return map(json.loads, paths[i].read_text(encoding='utf8').splitlines()) if paths else None

        scores = evaluate(rows, classifier, stepwise=read(args.stepwise), outline=read(args.outline))
        report['test'].append(scores)
        print(scores['instructions'], scores['reference_splits'], scores['unaligned_reference'])
        print(scores['counts'])
        for name, item in scores['route_macro'].items():
            print(name, {k: round(x, 4) for k, x in item.items() if x is not None})
    write_record(args.output, report)
