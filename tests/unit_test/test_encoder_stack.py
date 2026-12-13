import numpy as np
import pytest
from scipy.special import expit

from scripts.eval.score_encoder_stack import gap_difference
from scripts.train.fit_encoder_stack import BASES, combine, features, parameters


def test_ragged_lengths_and_logit_clipping():
    data = {k: [[.1], [], [.4, 1.], [0.]] for k in BASES}
    x, ends = features(data)
    assert np.isfinite(x).all() and list(ends) == [1, 1, 3, 4]
    model = parameters(x, np.array([0, 1, 1, 0]), 'equal')
    out = combine(x, ends, model)
    assert out[1] == []
    assert out[2] == pytest.approx([.4, .999999])
    assert out[3] == pytest.approx([1.e-6])
    data['lora'] = [[], [.1], [.4, 1.], [0.]]
    with pytest.raises(ValueError):
        features(data)


def test_nonnegative_stacking_and_single_model_calibration():
    x = np.array([[-1., 1., .1], [1., -1., -.1]]*100)
    y = np.array([0., 1.]*100)
    a = parameters(x, y, 'stack')
    assert a['weights'][0] > 1. and min(a['weights']) >= 0.
    assert a['weights'][1] == 0.
    b = parameters(x, y, 'scale')
    assert b['weights'][1:] == [0., 0.]
    assert combine(x, np.array([len(x)]), a)[0][1] > expit(1.)
    with pytest.raises(ValueError):
        combine(x, np.array([len(x)-1]), a)


def test_bootstrap_denominator_tracks_gap_count():
    def row(s, n, value):
        return dict(scene=s, scores=dict(a=dict(nll=0., gaps=n), b=dict(nll=value, gaps=n)))
    rows = [row('A', 10, 1.), row('B', 90, 18.)]
    gap = gap_difference(rows, 'a', 'b')
    assert gap['gaps'] == 100 and gap['delta'] == .19
    assert gap['ci95'] == pytest.approx([.1, .2])
