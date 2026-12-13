"""Split teacher-forced loss into disjoint terms and reproduce held decoding from numeric CSV.

Needs only NumPy and Python. No instructions, tokens, simulator images or model weights in the tables.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np

NLL = ('tokens', 'separators', 'correct', 'nll', 'delimiter_nll', 'eos_nll')
DECODE = ('outcome', 'complete', 'boundary_f1', 'word_sequence', 'valid', 'relaxed')
CATEGORIES = ('exact', 'wrong_boundary', 'changed_words', 'over_six', 'invalid_json', 'invalid_command')
METRICS = ('token_ce', 'delimiter_ce', 'eos_ce', 'other_ce', 'example_ce', 'token_accuracy',
           'complete', 'boundary_f1', 'word_sequence', 'valid', 'relaxed')
PANEL = '03f7a8877aeac0bd44c469164fc423583d4d461aef887b613df26b25f750b2e2'
ALL_UIDS = '6eadc5afae099d578ceaa1c669672bed08df7d9681bc0d06846a356beb90d068'
ELIGIBLE_UIDS = '01ea52fa5cca6ec9f2bb83b4ea9910007a36bb1a2a731374a029fed04ad5c043'


def uid_hash(ids):
    return hashlib.sha256(''.join(x+'\n' for x in sorted(ids)).encode()).hexdigest()


def save(path, rows):
    with path.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def extract(root):
    parent = root/'outline_audit'
    audit = json.loads((parent/'summary.json').read_bytes())
    raw = (parent/'values.json').read_bytes()
    if audit['values_sha256'] != hashlib.sha256(raw).hexdigest():
        raise ValueError('Decoding evidence has changed')
    data = json.loads(raw)
    held = json.loads((root/'held_loss/summary.json').read_bytes())
    rows = []
    for tag, weight in audit['weights'].items():
        source = json.loads((root/'held_loss'/(tag+'.json')).read_bytes())
        if held['weights'][tag] != weight or source['weight'] != weight:
            raise ValueError('Loss and decoding checkpoints differ')
        losses = {v['uid']: v for v in source['examples']}
        for record in data:
            uid = record['uid']
            loss = losses.pop(uid, {})
            if loss != record.get('nll', {}).get(tag, {}):
                raise ValueError('Original loss rows do not match')
            item = dict(uid=uid, scene=record['scene'], route=record['route'], model=tag,
                        excluded=record['excluded'] or '', reference_cuts=len(record['target']))
            item.update({k: loss.get(k, '') for k in NLL})
            item.update({k: record['scores'][tag][k] for k in DECODE})
            rows.append(item)
        if losses:
            raise ValueError('Unmatched teacher-forced records')
    return rows, held, audit


def contribution(row):
    """Loss columns form (value sum, count). Each instruction contributes one EOS."""
    y = np.zeros((len(METRICS), 2))
    values = [float(row[k]) for k in DECODE[1:]]
    if (row['outcome'] not in CATEGORIES or not all(0 <= x <= 1 for x in values)
            or values[0] != int(row['outcome'] == 'exact')
            or any(values[i] not in (0., 1.) for i in (2, 3, 4))):
        raise ValueError('Invalid generation record')
    y[6:, 0], y[6:, 1] = values, 1
    if row['excluded']:
        if row['excluded'] not in ('over_six', 'protocol') or any(row[k] != '' for k in NLL):
            raise ValueError('Excluded target must have no NLL')
        return y
    tokens, cuts, correct = (int(row[k]) for k in NLL[:3])
    total, part, end = (float(row[k]) for k in NLL[3:])
    remaining = total-part-end
    if (not 0 <= correct <= tokens or tokens <= cuts+1 or not 0 <= cuts <= 5
            or cuts != int(row['reference_cuts']) or (cuts == 0 and part != 0)
            or not all(math.isfinite(x) and x >= 0 for x in (remaining, part, end))):
        raise ValueError('Impossible target or loss partition')
    y[:6] = [(total, tokens), (part, cuts), (end, 1), (remaining, tokens-cuts-1),
             (total/tokens, 1), (correct, tokens)]
    return y


def groups(rows):
    sets = defaultdict(dict)
    for r in rows:
        table = sets[r['model']]
        if r['uid'] in table or not r['uid'].startswith(r['scene']+'/'):
            raise ValueError('Repeated instruction or invalid scene')
        table[r['uid']] = r
    old = sets['reference']
    if (len(sets) < 2 or uid_hash(old) != ALL_UIDS or uid_hash(k for k in old if not old[k]['excluded']) != ELIGIBLE_UIDS
            or Counter(x['excluded'] for x in old.values()) != {'': 1284, 'over_six': 45, 'protocol': 3}):
        raise ValueError('Incomplete or changed held benchmark')
    keys = ('uid', 'route', 'excluded', 'reference_cuts', 'tokens', 'separators')
    if uid_hash('|'.join(str(r[k]) for k in keys) for r in old.values()) != PANEL:
        raise ValueError('Targets, routes or token counts changed')
    n = Counter((x['scene'], x['route']) for x in old.values())
    if len(n) != 444 or set(n.values()) != {3} or len({x[0] for x in n}) != 10:
        raise ValueError('Missing route, scene or phrasing')
    for t in sets.values():
        if (t.keys() != old.keys() or any(t[uid][k] != old[uid][k] for uid in old for k in
                                         ('route', 'excluded', 'reference_cuts', 'tokens', 'separators'))):
            raise ValueError('Model panels are not paired')
    return sets


def draws_by_scene(n, draws=5000):
    """Match the two original resampling streams. Three phrasings per route imply equal route weights."""
    ce = np.random.default_rng(42).integers(n, size=(draws, n))
    rng = random.Random(42)
    decode = np.array([rng.choices(range(n), k=n) for _ in range(draws)])
    return [np.eye(n, dtype=np.int64)[d].sum(axis=1) for d in (ce, decode)]


def aggregate(rows, draws=5000):
    sets = groups(rows)
    old = sets['reference']
    scenes = sorted({x['scene'] for x in old.values()})
    resample = draws_by_scene(len(scenes), draws)
    metrics, cases = [], []
    totals = {}
    for tag, table in sets.items():
        raw = np.zeros((len(scenes), len(METRICS), 2))
        cases_for_model = Counter()
        for uid in old:
            row = table[uid]
            raw[scenes.index(row['scene'])] += contribution(row)
            diff = int(float(row['complete'])-float(old[uid]['complete']))
            cases_for_model[row['outcome']] += 1
            cases_for_model['gained'] += int(diff > 0)
            cases_for_model['lost'] += int(diff < 0)
            if not row['excluded']:
                cases_for_model['lower_loss_lost'] += int(diff < 0 and float(row['nll']) < float(old[uid]['nll']))
        totals[tag] = raw
        cases.append(dict(model=tag, **{k: cases_for_model[k] for k in
                                       (*CATEGORIES, 'gained', 'lost', 'lower_loss_lost')}))
    base = totals['reference']
    if list(base[:, :4, 1].sum(0)) != [44380, 3219, 1284, 39877]:
        raise ValueError('Unexpected token support')
    for tag, raw in totals.items():
        for i, name in enumerate(METRICS):
            den = raw[:, i, 1]
            diff = raw[:, i, 0]-base[:, i, 0]
            w = resample[int(i >= 6)]
            if np.any(den <= 0):
                raise ValueError('A scene has no observations')
            lower, upper = np.quantile((w @ diff)/(w @ den), [.025, .975])
            share = diff.sum()/base[:, 0, 1].sum() if i in (1, 2, 3) else ''
            metrics.append(dict(model=tag, metric=name, count=int(den.sum()), value=raw[:, i, 0].sum()/den.sum(),
                                delta=diff.sum()/den.sum(), lower=lower, upper=upper,
                                negative_scenes=int((diff < 0).sum()), contribution_to_total_ce=share))
    return metrics, cases


def verify_metrics(calculated, reference):
    if len(calculated) != len(reference):
        raise ValueError('Mismatched summary length')
    for a, b in zip(calculated, reference, strict=True):
        if a.keys() != b.keys():
            raise ValueError('Mismatched summary columns')
        for k, v in a.items():
            if isinstance(v, str):
                if v != b[k]:
                    raise ValueError(f'Labels differ in {k}')
            elif not math.isclose(v, float(b[k]), abs_tol=1e-10, rel_tol=1e-10):
                raise ValueError(f'Numeric mismatch in {k}')


def crosscheck(metrics, cases, held, audit):
    group = audit['cohorts']['held']
    for row in metrics:
        tag, key = row['model'], row['metric']
        if key == 'other_ce':
            continue
        gen = key in DECODE[1:]
        original = group['methods'][tag]['means'] if gen else held['scores'][tag]
        verify_metrics([dict(value=row['value'])], [dict(value=original[key])])
        if tag == 'reference' or (not gen and key not in ('token_ce', 'delimiter_ce')):
            continue
        p = group['paired'][tag+'_minus_reference']['paired'][key] if gen else held['minus_reference'][tag][key]
        verify_metrics([{k: row[k] for k in ('delta', 'lower', 'upper')}],
                       [dict(delta=p['delta'], lower=p['ci95'][0], upper=p['ci95'][1])])
    for case in cases:
        tag = case['model']
        if any(group['methods'][tag]['counts'][k] != case[k] for k in CATEGORIES):
            raise ValueError('Mismatch between generated and tabulated outcomes')


def check(folder, root=None):
    if root is not None:
        rows, held, audit = extract(root)
        folder.mkdir(exist_ok=True, parents=True)
        metrics, cases = aggregate(rows)
        crosscheck(metrics, cases, held, audit)
        save(folder/'instructions.csv', rows)
        save(folder/'metrics.csv', metrics)
        save(folder/'outcomes.csv', cases)
    rows = read(folder/'instructions.csv')
    metrics, cases = aggregate(rows)
    verify_metrics(metrics, read(folder/'metrics.csv'))
    verify_metrics(cases, read(folder/'outcomes.csv'))
    for c in cases:
        data = [r for r in metrics if r['model'] == c['model']]
        print(c['model'], *[f"{r['value']:.6f}" for r in data[:4]], 'decoded', c['exact'], '/ 1332')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--root', type=Path, help='Build and check from the original round 4 evidence')
    group.add_argument('--tables', type=Path, help='Check the portable CSV files only')
    args = parser.parse_args()
    check(args.tables or args.root/'tables/outlines', args.root)
