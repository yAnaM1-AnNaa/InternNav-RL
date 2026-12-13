import numpy as np
import pytest

from scripts.eval.calibrate_stops import bins, impacts, paired, reliability, yield_at_trigger


def test_calibration_keeps_episodes_equal_and_places_probability_one_in_last_bin():
    a = bins(np.array([.1]), np.array([1.]))
    b = bins(np.array([1., .95, .90]), np.array([0., 0., 1.]))
    c = reliability([a, b])
    assert c['bins'][1]['mass'] == .5
    assert c['bins'][9]['mass'] == .5
    assert c['bins'][9]['observations'] == 3
    assert c['bins'][9]['predicted'] == pytest.approx(.95)
    assert c['bins'][2]['observed'] is None
    assert c['ece'] == pytest.approx((.9 + .95-1/3)/2)
    with pytest.raises(ValueError):
        bins(np.array([1.01]), np.array([1.]))


def test_first_trigger_yield_counts_only_episodes_with_a_call():
    rows = [dict(trigger=dict(near=a, finish=b, p_near=.5, p_finish=.2, moved=int(a != b)))
            for a, b in [(1, 0), (1, 0), (1, 1), (0, 1), (0, 0)]]
    out = yield_at_trigger(rows+[dict(trigger=None)])
    assert [out[k] for k in ('calls', 'changed', 'gained', 'lost', 'both', 'neither')] == [5, 3, 2, 1, 1, 1]
    assert out['predicted'] == pytest.approx(.3)
    assert out['observed'] == pytest.approx(.2)


def test_cost_is_a_paired_contrast_and_scenes_get_equal_weight():
    rows = []
    for scene, route, success, wrong in [('A', 1, 1, -1), ('B', 2, -1, 1), ('B', 3, 0, 1)]:
        for part in (1, 2, 3):
            delta = impacts({'success': success, 'false_stop': wrong})
            rows.append(dict(scene=scene, route=route, part=part, effects=delta))
    scores = paired(rows, 3)
    assert scores['cost_0']['delta'] == .25
    assert scores['cost_0.5']['delta'] == .25
    assert scores['cost_0.5']['ci95'] == [-1., 1.5]
    with pytest.raises(ValueError):
        paired(rows[:-1], 3)
