"""Paired associations between text difficulty and navigation within a physical route."""
import argparse
from collections import Counter, defaultdict
from itertools import permutations
import json
import math
from pathlib import Path

import numpy as np

from scripts.eval.predict_start_outlines import digest
from scripts.eval.run_interactive import write_record
from scripts.eval.score_outline_confidence import PANELS

OUTCOMES = ('success', 'spl', 'ndtw', 'oracle_success', 'timeout')
POLICIES = ('bounded', 'coverage_start')
PREDICTORS = ('gap_bce', 'gap_incorrect', 'answer_ce', 'answer_incorrect', 'words')
SEED = 42
N1 = 'c6a0c19ab89e0564812037b708695f5f9a4c7fef6657262cf199041e7a7d159d'
COMBINED = 'b5019849b139a2947587434426841c85678d270fe8d7bbe205a884fbf0b542ab'


def read_checked(folder, signature=None):
    meta = json.loads((folder/'summary.json').read_bytes())
    file = folder/'values.json'
    if digest(file) != meta['values_sha256'] or (signature and meta['values_sha256'] != signature):
        raise ValueError('Summary does not match recorded values')
    values = json.loads(file.read_bytes())
    table = {row['uid']: row for row in values}
    if not values or len(values) != len(table):
        raise ValueError('Repeated ID')
    return table, meta


def prepare(root):
    nav, n = read_checked(root/'scores/held_3')
    cuts, c = read_checked(root/'transfer/scores/complete/held', COMBINED)
    answers, a = read_checked(root/'outline_audit')
    if (not nav.keys() == cuts.keys() == answers.keys() or len(nav) != 1332 or
            a['weights'].get('seed42_e2') != N1 or c['source'] != PANELS['held'][0]):
        raise ValueError('Incompatible sample')
    grouped = defaultdict(list)
    for uid, r in nav.items():
        t, v = cuts[uid], answers[uid]
        key = r['scene'], r['route']
        if any((w['scene'], str(w['route'])) != key for w in (t, v)) or t['reference'] != v['target']:
            raise ValueError('Route or reference mismatch')
        text = t['scores']['context']
        answer = v.get('nll', {}).get('seed42_e2')
        if (not answer) != bool(v['excluded']) or (answer and answer['image'] != v['image']):
            raise ValueError('Invalid supervised token coverage')
        difficulty = dict(gap_bce=text['mean_instruction_bce'], gap_incorrect=1-int(text['complete']),
                          answer_ce=answer['nll']/answer['tokens'] if answer else None,
                          answer_incorrect=1-int(v['scores']['seed42_e2']['complete']), words=text['gaps']+1)
        grouped[key].append(dict(uid=uid, part=r['part'], image=v['image'], start_m=r['start_m'],
                                 exclusive=v['strict'], reason=v['excluded'], x=difficulty,
                                 y=[[r['scores'][k][m] for m in OUTCOMES] for k in POLICIES]))
    for rows in grouped.values():
        rows.sort(key=lambda w: w['part'])
        if ([v['part'] for v in rows] != [1, 2, 3] or len({v['image'] for v in rows}) != 1 or
                len({v['exclusive'] for v in rows}) != 1 or np.ptp([v['start_m'] for v in rows]) > 1.e-4):
            raise ValueError('Expected identical starts and exactly three different IDs')
    if len(grouped) != 444 or sum(rows[0]['exclusive'] for rows in grouped.values()) != 341:
        raise ValueError('Expected the original complete held triplets')
    return grouped, dict(nav=n['values_sha256'], cuts=c['values_sha256'], answers=a['values_sha256'])


def coefficients(values):
    """Mean of the tied low group minus mean of the tied high group, using no outcomes."""
    x = np.asarray([np.nan if v is None else float(v) for v in values])
    if len(x) != 3 or np.any(np.isinf(x)):
        raise ValueError('Expected three finite or missing values')
    if np.isfinite(x).sum() < 2:
        return None, 'missing'
    lo, hi = np.nanmin(x), np.nanmax(x)
    if lo == hi:
        return None, 'tie'
    return (x == lo)/(x == lo).sum()-(x == hi)/(x == hi).sum(), None


def permutation_test(coeff, y, weights, draws=20000):
    """Uniform independent within-route permutations, synchronized across policies."""
    rng = np.random.default_rng(SEED)
    perm = np.asarray(list(permutations(range(3))))
    terms = np.einsum('ri,rkij->rkj', coeff, y[:, perm, :])*weights[:, None, None]
    exact = np.sum(terms[:, 0, :], axis=0)
    extreme = np.zeros(y.shape[-1], dtype=int)
    for first in range(0, draws, 256):
        indices = rng.integers(6, size=(min(256, draws-first), len(weights)))
        scores = terms[np.arange(len(weights)), indices].sum(1)
        extreme += (np.abs(scores) >= np.abs(exact)-1.e-12).sum(0)
    return ((extreme+1)/(draws+1)).tolist()


def compare(grouped, key, *, boot=10000, draws=20000):
    skipped = Counter()
    retained, routes = [], []
    for (scene, route), rows in sorted(grouped.items()):
        x = [v['x'][key] for v in rows]
        coeff, reason = coefficients(x)
        if reason:
            skipped[reason] += 1
            continue
        retained.append((scene, coeff, np.array([r['y'] for r in rows], dtype=float)))
        routes.append(dict(scene=scene, route=route, x=x, uid=[r['uid'] for r in rows], c=coeff.tolist()))
    if not retained:
        raise ValueError(f'No varying routes for {key}')
    names, coef, raw = zip(*retained)
    scenes = sorted(set(names))
    sizes = Counter(names)
    weights = np.array([1./(len(scenes)*sizes[s]) for s in names])
    y, coef = np.stack(raw), np.stack(coef)
    if (not np.isfinite(y).all() or not np.isin(y[:, :, :, 0], [0., 1.]).all()
            or not math.isclose(weights.sum(), 1.)):
        raise ValueError('Invalid route outcomes')
    y = np.concatenate((y, y[:, :, 1:2]-y[:, :, :1]), axis=2)
    effects = np.einsum('ri,rijm->rjm', coef, y)
    for rec, delta in zip(routes, effects):
        rec['effect'] = delta.tolist()
    means = np.stack([effects[np.array(names) == s].mean(0) for s in scenes])
    delta = means.mean(0)
    group_a = np.einsum('r,ri,rijm->jm', weights, coef.clip(min=0.), y)
    group_b = np.einsum('r,ri,rijm->jm', weights, -coef.clip(max=0.), y)
    if not np.allclose(group_a-group_b, delta, atol=1.e-12, rtol=0.):
        raise ValueError('Weighting discrepancy')
    indices = np.random.default_rng(SEED).integers(len(scenes), size=(boot, len(scenes)))
    interval = np.quantile(means[indices].mean(1), [.025, .975], axis=0)
    pvalues = permutation_test(coef, y[:, :, :, 0], weights, draws)
    estimates = {}
    for j, mode in enumerate((*POLICIES, 'coverage_minus_bounded')):
        fields = {}
        for m, metric in enumerate(OUTCOMES):
            fields[metric] = dict(low=float(group_a[j, m]), high=float(group_b[j, m]),
                                  delta=float(delta[j, m]), ci95=interval[:, j, m].tolist())
        fields['success']['permutation_p'] = pvalues[j]
        estimates[mode] = fields
    return dict(n=len(routes), scenes=len(scenes), sizes=dict(sizes), skipped=dict(skipped),
                by_scene=dict(zip(scenes, means.tolist())), estimates=estimates), routes


def analyze(root):
    grouped, sha = prepare(root)
    result = dict(inputs=sha, fields=list(OUTCOMES), modes=[*POLICIES, 'coverage_minus_bounded'],
                  bootstrap=10000, permutations=20000, seed=SEED, reports={})
    destination = root/'scores/paraphrases'
    for name in ('main', 'exclusive'):
        cohort = {k: v for k, v in grouped.items() if name == 'main' or v[0]['exclusive']}
        report = result['reports'][name] = dict(routes=len(cohort), comparisons={})
        report['excluded'] = dict(Counter(v['reason'] for rows in cohort.values() for v in rows if v['reason']))
        for key in PREDICTORS:
            table, values = compare(cohort, key)
            out = destination/(name+'_'+key+'.json')
            write_record(out, values)
            report['comparisons'][key] = dict(**table, values=digest(out))
            s = table['estimates']['bounded']['success']
            print(name, key, table['n'], table['scenes'], round(s['delta'], 5), s['ci95'], s['permutation_p'])
    write_record(destination/'summary.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    analyze(parser.parse_args().root)
