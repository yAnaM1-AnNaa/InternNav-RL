"""Compare the same route IDs under different controls. Keep measured conditions explicit."""

from collections import Counter, defaultdict
import math

import numpy as np


def matched_estimates(items, baseline, trial, fields, *, multiplicity, draws=10000, seed=42):
    """Average the same number of paraphrases per route, then resample paired scenes."""
    if (not items or len({r['uid'] for r in items}) != len(items) or not fields or
            baseline == trial or 'success' not in fields or multiplicity < 1 or draws < 1):
        raise ValueError('Invalid paired comparison')
    columns = list(fields)
    grouped = defaultdict(list)
    for row in items:
        grouped[(row['scene'], row['route'])].append(row)
    if any(len(v) != multiplicity or {r['part'] for r in v} != set(range(1, multiplicity+1))
           for v in grouped.values()):
        raise ValueError('Missing or repeated chosen phrasing of a route')
    scenes = sorted({s for s, _ in grouped})
    displacements = {}
    result = dict(reference=baseline, trial=trial, episodes=len(items), routes=len(grouped),
                  scenes=len(scenes), phrasings=multiplicity, arms={},
                  bootstrap=dict(seed=seed, draws=draws, unit='scene'))
    index = columns.index('success')

    def name_table(array):
        return {k: float(x) for k, x in zip(columns, array, strict=True)}

    for name in (baseline, trial):
        table = np.array([[v['scores'][name][k] for k in columns] for v in items], dtype=float)
        if not np.isfinite(table).all() or not np.isin(table[:, index], [0, 1]).all():
            raise ValueError('Nonfinite metric or invalid success indicator')
        by_scene = defaultdict(list)
        consistent = Counter()
        for (scene, route), rows in grouped.items():
            block = np.array([[v['scores'][name][k] for k in columns] for v in rows], dtype=float)
            by_scene[scene].append(block.mean(axis=0))
            consistent[str(int(block[:, index].sum()))] += 1
        grouped_scores = np.stack([np.mean(by_scene[s], axis=0) for s in scenes])
        success = table[:, index].astype(bool)
        displacements[name] = grouped_scores, success
        result['arms'][name] = dict(successes=int(success.sum()), successes_per_route=dict(consistent),
                                    micro=name_table(table.mean(axis=0)), macro=name_table(grouped_scores.mean(axis=0)),
                                    by_scene={k: name_table(v) for k, v in zip(scenes, grouped_scores, strict=True)})
    a, x = displacements[baseline]
    b, y = displacements[trial]
    diff = b-a
    draw = np.random.default_rng(seed).integers(0, len(scenes), (draws, len(scenes)))
    bounds = np.quantile(diff[draw].mean(1), [.025, .975], axis=0).T.tolist()
    paired = dict(gained=int((~x & y).sum()), lost=int((x & ~y).sum()), difference=name_table(diff.mean(axis=0)),
                  ci95=dict(zip(columns, bounds, strict=True)))
    if len(scenes) > 1:
        paired['leave_one_out_success'] = {
            scene: float(np.delete(diff[:, index], i).mean()) for i, scene in enumerate(scenes)}
    paired['scenes_improved'] = int(np.sum(diff[:, index] > 1e-12))
    paired['scenes_declined'] = int(np.sum(diff[:, index] < -1e-12))
    paired['scenes_tied'] = sum(math.isclose(float(v), 0., abs_tol=1e-12) for v in diff[:, index])
    result['paired'] = paired
    return result
