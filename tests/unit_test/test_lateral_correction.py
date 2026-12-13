from types import SimpleNamespace

import numpy as np
import pytest

from internnav.model.utils.command_filter import commands
from internnav.model.utils.lateral_correction import CausalFeatures, LateralCorrector, WIDTH, apply_offsets
from scripts.train.fit_lateral_correction import fit


def plan(yaw):
    t = np.linspace(0., 3.2, 33)
    return np.column_stack((t*np.cos(yaw), t*np.sin(yaw)))


def test_lateral_features_are_odd_on_reflection_and_reset_without_carryover():
    left = CausalFeatures()
    right = CausalFeatures()
    for i in range(5):
        angle = .05+i*.02
        a = left.observe(plan(angle), [.1*i, i*.01, .03*i], i)
        b = right.observe(plan(-angle), [.1*i, -i*.01, -.03*i], i)
        assert np.allclose(a.vector, -b.vector)
        assert np.allclose(a.prior, -b.prior)
        assert np.array_equal(a.overlap, b.overlap)
    again = left.observe(plan(.1), [.4, .04, .12], 5, interrupted=True)
    assert not again.vector[4:].any() and not again.overlap.any()


def test_fitted_linear_model_recovers_signed_residual_and_has_no_expert_input_at_inference():
    frames = [CausalFeatures().observe(plan(a), [0., 0., 0.], 0) for a in np.linspace(-.3, .3, 11)]
    labels = [SimpleNamespace(features=f, target=f.vector[:4]*.02, valid=np.ones(4, dtype=bool)) for f in frames]
    model = fit(labels, 'shape', .01, 0.)
    f = frames[-1]
    expected = f.vector[:4] @ np.array(model['weights'])
    assert np.allclose(expected, .02*f.vector[:4], atol=.0001)
    out = LateralCorrector(model).apply(f.path, [0., 0., 0.], 0)
    assert np.array_equal(out, apply_offsets(f, expected))
    assert commands(out) == commands(f.path)
    assert np.array_equal(out[[0, -1]], f.path[[0, -1]])
    assert not np.array_equal(out, f.path)


def test_lateral_runtime_bounds_motion_and_rejects_bad_weights():
    frames = CausalFeatures()
    for k, a in enumerate([0., .13, .56, -.3]):
        f = frames.observe(plan(a), [0., 0., 0.], k)
        output = apply_offsets(f, [1., -2., 3., -4.])
        assert np.max(np.linalg.norm(output-f.path, axis=1)) <= .04+1e-9
        assert commands(output) == commands(f.path)
    with pytest.raises(ValueError):
        apply_offsets(f, [np.nan]*4)
    with pytest.raises(ValueError):
        LateralCorrector(dict(features='motion', weights=np.zeros((WIDTH['motion']-1, 4))))
