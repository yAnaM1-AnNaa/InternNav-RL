"""Recompute gap losses independently from saved probabilities, including rejected commands."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path, sha=None):
    data = path.read_bytes()
    if sha and hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f'Unexpected file digest for {path}')
    return json.loads(data)


def recompute(rows, key, probs, threshold):
    """Use one concatenated array and a stable sort to check the original row-wise scorer."""
    labels, predictions = [], []
    capped, uncapped = [], []
    if not 0 < threshold < 1:
        raise ValueError('Missing gap threshold')
    for r in rows:
        y = np.zeros(len(probs[r['uid']]), bool)
        ref = np.asarray(r['reference'], dtype=int)
        if len(np.unique(ref)) != len(ref) or np.any((ref < 1) | (ref > len(y))):
            raise ValueError('Unexpected reference location')
        y[ref-1] = True
        p = np.asarray(probs[r['uid']], dtype=np.float64)
        if p.ndim != 1 or not np.all((p >= 0.) & (p <= 1.)):
            raise ValueError('Invalid saved probability')
        chosen = p >= threshold
        uncapped.append(np.array_equal(chosen, y))
        chosen[np.argsort(-p, kind='stable')[5:]] = False
        capped.append(np.array_equal(chosen, y))
        pred = r['scores'][key]
        if (pred['complete'] != capped[-1] or pred['unbounded'] != uncapped[-1]
                or pred['gaps'] != len(y) or pred['predicted'] != int(chosen.sum())
                or pred['tp'] != int((chosen & y).sum())):
            raise ValueError(f"Cut mismatch for {key} and {r['uid']}")
        labels.append(y)
        predictions.append(p)
    y = np.concatenate(labels)
    p = np.concatenate(predictions)
    loss = -np.log(np.clip(np.where(y, p, 1.-p), 1.e-15, 1.))
    sq = np.square(y-p)
    offsets = np.r_[0, np.cumsum(list(map(len, labels)))]
    for field, vector in [('nll', loss), ('brier', sq)]:
        saved = np.array([r['scores'][key][field] for r in rows])
        by_row = np.array([vector[a:b].sum() for a, b in zip(offsets[:-1], offsets[1:])])
        if not np.allclose(saved, by_row, atol=1.e-10, rtol=0):
            raise ValueError(f'Loss mismatch for {key} and {field}')
    if not np.any(y) or np.all(y):
        raise ValueError('Need both gap classes')
    return dict(cutoff=threshold, gaps=len(y), positives=int(y.sum()), correct=int(np.sum(capped)),
                uncapped=int(np.sum(uncapped)), gap_bce=float(loss.mean()), brier=float(sq.mean()),
                positive_bce=float(loss[y].mean()), negative_bce=float(loss[~y].mean()),
                fraction_nll_positive=float(loss[y].sum()/loss.sum()) if loss.sum() > 0 else None,
                clipped=int((np.abs(y-p) > 1.-1.e-15).sum()))


def contrasts(rows, left, right, draws=5000):
    """NLL and count differences per gap and per complete instruction. Resample paired scenes."""
    totals = defaultdict(lambda: np.zeros(4))
    lower_wrong = higher_correct = gained = lost = 0
    for row in rows:
        a, b = (row['scores'][k] for k in (left, right))
        if a['gaps'] != b['gaps']:
            raise ValueError('Unequal gap count')
        diff = b['nll']-a['nll']
        changed = b['complete']-a['complete']
        totals[row['scene']] += [diff, a['gaps'], changed, 1]
        gained += int(changed > 0)
        lost += int(changed < 0)
        lower_wrong += int(diff < 0 and changed < 0)
        higher_correct += int(diff > 0 and changed > 0)
    matrix = np.stack([totals[s] for s in sorted(totals)])
    idx = np.random.default_rng(42).integers(len(matrix), size=(draws, len(matrix)))
    boot = matrix[idx].sum(1)
    if np.any(boot[:, 1] <= 0):
        raise ValueError('Empty gap resample')
    delta = matrix.sum(0)
    result = dict(gained=gained, lost=lost, improved_loss_but_lost=lower_wrong,
                  higher_loss_but_gained=higher_correct, seed=42, scenes=len(matrix), draws=draws)
    for label, i in [('bce', 0), ('complete', 2)]:
        values = boot[:, i]/boot[:, i+1]
        result[label] = dict(delta=float(delta[i]/delta[i+1]), ci95=np.quantile(values, [.025, .975]).tolist())
    return result


def audit(root, panel):
    folder = root/'transfer'/'scores'/'complete'/panel
    summary = read(folder/'summary.json')
    rows = read(folder/'values.json', summary['values_sha256'])
    source = read(root/'transfer'/'inputs'/f'{panel}.json', summary['source'])
    expected = [r['uid'] for r in source['rows']]
    other = root/'combination'/panel
    stack = read(other/'summary.json')
    bundle = read(other/'predictions.json', stack['predictions'])
    extra = read(other/'values.json', stack['values'])
    if len(expected) != len(set(expected)) or bundle['source'] != summary['source']:
        raise ValueError('Unpaired input tables')
    for row, duplicate in zip(rows, extra, strict=True):
        if (any(row[k] != duplicate[k] for k in ('uid', 'scene', 'route', 'reference'))
                or any(row['scores'][k] != duplicate['scores'][k] for k in ('context', 'lora', 'full'))):
            raise ValueError('Base methods differ across reports')
        row['scores'].update(duplicate['scores'])
    results = {}
    for k in rows[0]['scores']:
        if k in bundle['outputs']:
            pred = bundle['outputs'][k]
            ids, threshold = expected, pred['threshold']
            metrics = stack['methods'][k]
        else:
            cfg = summary['predictions'][k]
            pred = read(root/'transfer'/'predictions'/panel/f'{k}.json', cfg['file'])
            ids, threshold = pred['ids'], cfg['threshold']
            if pred['threshold'] != threshold or ids != expected or pred['source'] != summary['source']:
                raise ValueError('Input order or threshold changed')
            metrics = summary['main']['methods'][k]
        values = recompute(rows, k, dict(zip(ids, pred['probabilities'], strict=True)), threshold)
        for field in ('gap_bce', 'brier', 'correct', 'gaps'):
            if abs(values[field]-metrics[field]) > 1.e-10:
                raise ValueError('Differing summary')
        results[k] = values
    pairs = [('large', 'context'), ('local', 'context'), ('context', 'lora'), ('context', 'full'),
             ('context', 'stack'), ('scale', 'stack'), ('equal', 'stack'), ('context', 'scale')]
    for suffix in ('', '_42', '_314', '_2026'):
        pairs.extend([('frozen'+suffix, 'lora'+suffix), ('lora'+suffix, 'full'+suffix)])
    diffs = {b+'_minus_'+a: contrasts(rows, a, b) for a, b in pairs}
    return dict(source=summary['source'], panel=panel, n=len(rows), methods=results, contrasts=diffs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    dest = args.root/'checks'/'gap_loss'
    dest.mkdir(exist_ok=True, parents=True)
    for name in ('test', 'held', 'val_seen'):
        result = audit(args.root, name)
        (dest/(name+'.json')).write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
        print('MATCHED', name, result['n'], len(result['methods']), len(result['contrasts']))
