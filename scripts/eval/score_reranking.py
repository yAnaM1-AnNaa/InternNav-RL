"""Choose one likelihood weight on development instructions and score full held route triplets."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from scripts.eval.predict_start_outlines import digest
from scripts.eval.route_boundaries import measures
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import write_record
from scripts.eval.score_route_boundaries import HELD_LABELS, paired

WEIGHTS = (0., .1, .25, .5, 1., 2., 4., 'n1')
METHODS = ('raw', 'first', 'n1', 'mix')


def select(options, weight):
    def score(x):
        return -x['nll'] if weight == 'n1' else x['score']-weight*x['nll']
    return max(options, key=score, default=None)


def accuracy(option, expected):
    if option is None:
        return dict(complete=0., boundary_f1=0., valid=0.)
    data = measures(expected, option['cuts'])
    return dict(complete=data['exact_splits'], boundary_f1=data['boundary_f1'], valid=1.)


def dev_select(records, targets):
    if not records or len(records) != len(targets) or {r['uid'] for r in records} != set(targets):
        raise ValueError('Development set mismatch')
    grid = []
    for w in WEIGHTS:
        total = Counter()
        for row in records:
            total.update(accuracy(select(row['options'], w), targets[row['uid']]))
        grid.append(dict(weight=w, correct=int(total['complete']), f1=total['boundary_f1']/len(records)))
    return dict(grid=grid, chosen=max(grid, key=lambda m: (m['correct'], m['f1'])), n=len(records))


def records(folder, tag, cfg, name):
    path = folder/(name+'.json')
    data = folder/tag
    result = json.loads((data/(name+'.json')).read_bytes())
    if (result['config'] != digest(data/'config.json') or digest(path) != cfg['samples'][name]['sha256']
            or len(result['scores']) != cfg['samples'][name]['plans']):
        raise ValueError('Incomplete likelihood ledger')
    scores = {(x['uid'], x['rank']): x for x in result['scores']}
    rows = []
    for sample in json.loads(path.read_bytes()):
        item = {k: sample[k] for k in ('scene', 'route', 'uid')}
        options = []
        for j, c in enumerate(sample['candidates']):
            if c['target'] is None:
                continue
            r = scores.pop((item['uid'], j))
            if r['tokens'] != len(c['target']) or not math.isfinite(r['nll']) or r['nll'] < 0:
                raise ValueError('Loss does not match the exact token sequence')
            options.append(dict(rank=j, cuts=c['cuts'], score=c['score'], nll=r['nll']))
        rows.append(dict(item, options=options))
    if scores:
        raise ValueError('Unused candidates')
    return rows


def evaluate(rows, targets, choice):
    values = []
    counts = {name: Counter() for name in METHODS}
    for row, ref in zip(rows, targets, strict=True):
        if (row['uid'] != ref['uid'] or row['scene'] != ref['scene'] or str(row['route']) != str(ref['route'])):
            raise ValueError('Unmatched test reference')
        target = ref['reference']
        options = row['options']
        chosen = dict(raw=next((x for x in options if x['rank'] == 0), None),
                      first=select(options, 0.), n1=select(options, 'n1'), mix=select(options, choice))
        scores = {k: accuracy(v, target) for k, v in chosen.items()}
        if scores['raw']['complete'] != ref['scores']['context']['executable']:
            raise ValueError('Cannot reproduce original executable result')
        for key, s in scores.items():
            base = scores['first']['complete']
            counts[key].update(correct=int(s['complete']), valid=int(s['valid']),
                               gained=int(s['complete'] > base), lost=int(s['complete'] < base),
                               changed=int(chosen[key] != chosen['first']))
        values.append(dict(uid=row['uid'], route=row['route'], scene=row['scene'], scores=scores,
                           candidates=len(options), offered=any(x['cuts'] == target for x in options),
                           ranks={k: q['rank'] if q else None for k, q in chosen.items()}))
    report = paired(values, 'scores', list(METHODS))
    report.update(n=len(rows), counts=counts, oracle=sum(x['offered'] for x in values),
                  bootstrap=dict(unit='scene', seed=42, draws=5000))
    return values, report


def score(root, tag, adapter):
    if not tag.isidentifier() or not tag.isascii():
        raise ValueError('Bad reranker name')
    folder = root/'ranking'
    data = folder/tag
    config = json.loads((data/'config.json').read_bytes())
    manifest = folder/'manifest.json'
    cfg = json.loads(manifest.read_bytes())
    if config['manifest'] != digest(manifest) or config['weights'] != digest(adapter):
        raise ValueError('Different frozen adapter or proposal set')
    dev = records(folder, tag, cfg, 'dev')
    targets = folder/'dev_labels.json'
    if cfg['dev'] != digest(targets):
        raise ValueError('Development labels changed')
    selected = dev_select(dev, json.loads(targets.read_bytes()))
    write_once(data/'selection.json', selected)
    held = records(folder, tag, cfg, 'held')
    reference = root/'transfer/scores/fixed/held/values.json'
    if digest(reference) != HELD_LABELS:
        raise ValueError('Different test split')
    values, report = evaluate(held, json.loads(reference.read_bytes()), selected['chosen']['weight'])
    write_record(data/'values.json', values)
    report.update(development=selected, hashes={k: digest(data/(k+'.json')) for k in
                                               ('config', 'dev', 'selection', 'held', 'values')})
    write_record(data/'summary.json', report)
    print('RANKED', tag, selected['chosen'], report['oracle'], report['counts'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    args = parser.parse_args()
    score(args.root, args.tag, args.adapter)
