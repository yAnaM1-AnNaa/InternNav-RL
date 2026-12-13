import math

import numpy as np
import pytest

from scripts.eval.check_panel_tables import ARMS, MEASURES, aggregate, dtw_score, reconstruct
from scripts.eval.reference_paths import ndtw


@pytest.mark.parametrize('n,m', [(1, 1), (1, 5), (6, 1), (21, 47), (110, 130)])
def test_vector_dtw_reproduces_rowwise_cost_with_stationary_positions(n, m):
    rng = np.random.default_rng(49)
    path = rng.normal(size=(n, 3)).cumsum(0)
    path = np.repeat(path, rng.integers(1, 3, size=n), axis=0)
    target = rng.normal(size=(m, 3)).cumsum(0)
    assert dtw_score(path, target) == pytest.approx(ndtw(path, target), abs=2.e-14)


def test_reconstruction_requires_explicit_stop_and_strict_three_metres():
    track = [[0., 0., 0.], [0., 0., .25]]
    event = dict(index=0, action='move_forward', moved_m=.25, info=dict(queries=[dict(down_replies=['↓', '1 2'])]))
    log = dict(events=[event, dict(index=1, action='done', info={})], positions=track,
               distances=[2.9, 3.0], elapsed_s=1., stats=dict(status='done'))
    r = reconstruct(log, track)
    assert (r['success'], r['missed_stop'], r['false_stop'], r['s2']) == (0., 1., 1., 3)
    log['distances'][1] = math.nextafter(3., -math.inf)
    assert reconstruct(log, track)['success'] == 1.
    log['events'][1]['action'] = log['stats']['status'] = 'blocked'
    assert reconstruct(log, track)['success'] == 0.
    log['events'][0]['moved_m'] = 2
    with pytest.raises(ValueError, match='movement'):
        reconstruct(log, track)


def test_scene_means_use_balanced_route_triplets_and_keep_zero_cells():
    items = []
    for scene, route in [('a', '1'), ('b', '2'), ('b', '3')]:
        for i in range(1, 4):
            r = dict(scene=scene, uid=f'{scene}/{route}_{i}', route=route, part=i, exclusive=1,
                     source='held', start_m=11.)
            for arm_id, arm in enumerate(ARMS):
                for key in MEASURES:
                    r[f'{arm}_{key}'] = int(key == 'success' and arm_id == 1 and scene == 'a')
            items.append(r)
    rows, scenes = aggregate(items, 3)
    assert (rows[0]['coverage_start_macro'], rows[0]['coverage_start_micro']) == (.5, 1/3)
    assert (rows[0]['gained'], rows[0]['lost'], rows[0]['lower'], rows[0]['upper']) == (3, 0, 0., 1.)
    assert len(scenes) == 2*len(rows)
    with pytest.raises(ValueError, match='triplets'):
        aggregate(items[:-1], 3)
    with pytest.raises(ValueError, match='repeated'):
        aggregate(items+items[:1], 3)
