import numpy as np
import pytest

from scripts.train.calibrate_lateral_mix import GRID, choose, interpolate


def test_minimax_omits_negligible_endpoint_difference_and_is_scale_invariant():
    values = {k: dict(distance=0.030-0.001*a, turning=0.004+0.002*a, tiny=0.007+2.e-6*a)
              for k, a in GRID.items()}
    best = choose(values)
    assert best['used'] == ['distance', 'turning']
    assert best['alpha'] == .5
    assert best['scores'][best['selected']]['worst'] == pytest.approx(.5)
    for row in values.values():
        row['distance'] *= 10
    assert choose(values)['alpha'] == .5


def test_score_is_unclipped_and_ties_use_mean_then_smallest_weight():
    values = {k: dict(x=1., y=1.) for k in GRID}
    values['mix00']['x'] = 0.
    values['mix16']['y'] = 0.
    values['mix01'] = dict(x=2., y=0.)
    values['mix03'] = dict(x=.5, y=.5)
    values['mix04'] = values['mix07'] = dict(x=.5, y=.4)
    outcome = choose(values)
    assert outcome['selected'] == 'mix04'
    assert outcome['scores']['mix01']['worst'] == 2.
    values['mix03']['x'] = np.nan
    with pytest.raises(ValueError):
        choose(values)
    del values['mix03']
    with pytest.raises(ValueError):
        choose(values)


def test_one_multiplication_matches_blending_both_unbounded_predictions():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(300, 21))
    short = rng.normal(size=(4, 4))
    long = rng.normal(size=(21, 4))
    shape, motion = dict(features='shape', weights=short), dict(features='motion', weights=long)
    for a in GRID.values():
        joint = interpolate(shape, motion, a)
        assert joint['features'] == 'motion'
        assert np.allclose(x @ np.asarray(joint['weights']), (1-a)*(x[:, :4] @ short) + a*(x @ long))
    with pytest.raises(ValueError):
        interpolate(shape, motion, 1.01)
    with pytest.raises(ValueError):
        interpolate(motion, shape, .5)
