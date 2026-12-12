"""Project action boundaries onto instruction words and compare with a supervised text control."""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from internnav.model.utils.route_outline import parse_outline
from scripts.eval.goal_diagnostics import WORD, macro, paired_bootstrap
from scripts.eval.interactive_policy import split_sentences
from scripts.eval.route_fidelity import collect_actions
from scripts.eval.run_interactive import write_record

JOINERS = {'and', 'then', 'again'}


def words(text):
    return [s for s in WORD.findall(text.casefold()) if s not in JOINERS]


def stem(word):
    # Cheap equivalence for common changes introduced in the aligned labels.
    if len(word) > 4 and word.endswith('ies'):
        return word[:-3] + 'y'
    if len(word) > 4 and word.endswith('ing'):
        return word[:-3]
    if len(word) > 3 and word.endswith('s') and not word.endswith('ss'):
        return word[:-1]
    return word


def project(text, steps):
    """Monotone edit alignment, then take the first matched content token in each later step.

    A missing projection remains a separate unmatched boundary. It cannot disappear from
    either denominator, or match a similarly unprojectable position in another list.
    """
    source = words(text)
    seq = [(s, i) for i, step in enumerate(steps) for s in words(step)]
    n = len(source)
    dp = [list(range(0, (n+1)*4, 4))]
    src = [stem(s) for s in source]
    for i, (s, _) in enumerate(seq, 1):
        prev = dp[-1]
        new = [i*4]
        w = stem(s)
        for j, a in enumerate(src, 1):
            cost = 0 if s == source[j-1] else 1 if w == a else 6
            new.append(min(prev[j-1]+cost, prev[j]+4, new[j-1]+4))
        dp.append(new)
    i, j = len(seq), n
    first = [None]*len(steps)
    while i and j:
        token, part = seq[i-1]
        cost = 0 if token == source[j-1] else 1 if stem(token) == src[j-1] else 6
        if dp[i][j] == dp[i-1][j-1] + cost:
            if cost < 4:
                first[part] = j-1
            i, j = i-1, j-1
        elif dp[i][j] == dp[i][j-1] + 4:
            j -= 1
        else:
            i -= 1
    return [k if k and k > 0 else None for k in first[1:]]


def measures(expected, predicted, *, valid=True):
    """A boundary is an internal split, excluding the beginning and end of the instruction."""
    matched = len((set(expected) & set(predicted)) - {None})
    size = len(expected) + len(predicted)
    return dict(exact_splits=float(valid and None not in expected and predicted == expected),
                boundary_f1=float(valid)*(2*matched/size if size else 1.),
                multi_f1=float(valid)*2*matched/size if expected else None,
                correct_count=float(valid and len(expected) == len(predicted)),
                signed_count_error=float(len(predicted) - len(expected)), valid=float(valid))


def features(text):
    tokens = [m for m in WORD.finditer(text) if m[0].casefold() not in JOINERS]
    lower = [t[0].casefold() for t in tokens]
    for j in range(1, len(tokens)):
        fragment = text[tokens[j-1].end():tokens[j].start()].casefold()
        gap = ' '.join(re.findall(r'[.,;!?]|\w+', fragment))
        token = lower[j]
        out = {f'word{offset}': lower[j+offset] if 0 <= j+offset < len(tokens) else '#'
               for offset in range(-2, 3)}
        out.update(previous_pair=lower[j-1]+'|'+token, start_pair=token+'|'+out['word1'],
                   gap=gap, gap_word=gap+'|'+token, capital=tokens[j][0][0].isupper(),
                   punct=bool(re.search('[.!?]', fragment)), position=j/len(tokens),
                   before_verb=token in ('go', 'walk', 'turn', 'enter', 'exit', 'take', 'pass', 'continue',
                                         'move', 'make', 'head', 'cross', 'follow', 'leave', 'stop', 'wait'))
        yield out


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


def fit(training, dev):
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
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if any(paths and len(paths) != len(args.test) for paths in (args.stepwise, args.outline)):
        parser.error('Supply one predictions file per test split')
    train, dev, *tests = map(load, (args.train, args.dev, *args.test))
    check_splits(train, dev, *tests)
    classifier, report = fit(train, dev)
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
