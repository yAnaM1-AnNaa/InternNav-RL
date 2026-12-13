import numpy as np
import pytest

from scripts.eval.analyze_instruction_variation import coefficients, compare, permutation_test


def test_support_and_ties():
    assert coefficients([1., 1., 1.]) == (None, 'tie')
    assert coefficients([None, None, 1.]) == (None, 'missing')
    assert np.allclose(coefficients([None, .2, .1])[0], [0., -1., 1.])
    assert np.allclose(coefficients([.5, .5, 1.])[0], [.5, .5, -1.])
    with pytest.raises(ValueError):
        coefficients([1., 0., np.inf])


def test_permutation_null_and_direction():
    y = np.array([[[1., 1.], [0., 0.], [0., 0.]]]*3)
    coeff = np.array([[1., 0., -1.]]*3)
    values = permutation_test(coeff, y, np.full(3, 1./3))
    assert values[0] == values[1]
    assert values[0] == pytest.approx(2/27, abs=.01)
    assert permutation_test(coeff, y*0., np.full(3, 1./3), 100) == [1., 1.]


def test_pair_and_scene_weights():
    def route(a, b):
        return [dict(x=dict(test=x), uid=str(i), y=[[z]*5, [1-z]*5])
                for i, (x, z) in enumerate(zip([1, 3, 5], [a, 1., b]))]
    sample = {('x', 'one'): route(1., 0.), ('y', 'two'): route(0., 0.), ('y', 'three'): route(0., 0.)}
    stats, values = compare(sample, 'test', boot=100, draws=100)
    bound = stats['estimates']['bounded']['success']
    assert bound['delta'] == .5 and bound['high'] == 0.
    assert stats['estimates']['coverage_minus_bounded']['success']['delta'] == -1.
    assert stats['n'] == 3 and len(values) == 3
