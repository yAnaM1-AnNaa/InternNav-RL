import numpy as np
import pytest
import torch

from scripts.eval.stepp_factors import same_grid_error, scores


def test_normalize_before_area_pooling_and_auc_ties():
    tokens = torch.ones(50 * 50, 384)
    tokens[:1250] = 4.
    grid = same_grid_error(tokens, torch.zeros_like)
    np.testing.assert_allclose(grid[:8], 1.)
    np.testing.assert_allclose(grid[8:], .1)
    assert scores([0., .6, .2, .8], [1., 1., 1., 1.])['auc'] == pytest.approx(.5)
    assert scores([.1, .6, .2, .8], [0., 2., 1., 4.])['auc'] == pytest.approx(1.)
    assert scores([0., 0.], [1., 2.])['auc'] is None
