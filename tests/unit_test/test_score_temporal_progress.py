from types import SimpleNamespace

import numpy as np
import pytest
import torch

from internnav.model.utils.step_progress import ProgressScorer, StepTracker
from internnav.model.utils.temporal_progress import MODES, TemporalProgress, TemporalTracker
from scripts.eval.score_temporal_progress import (
    LEVELS, METHODS, evaluate_predictions, infer, report,
)


def test_thinning_aligns_targets_to_the_observed_frames():
    route = SimpleNamespace(instruction='go left then forward now', target=torch.tensor([0, 0, 1, 1, 1, 2]),
                            cuts=[0, 1, 3])
    guesses = {'history': np.array([0, 1, 1])}
    scores = {'history': np.array([[1., 0., 0.], [.2, .8, 0.], [.3, .6, .1]])}
    result = evaluate_predictions(route, route.cuts, (guesses, scores), True, np.array([0, 2, 4]))
    assert result['history']['correct'] == 1. and result['history']['jump'] == 0.
    assert result['history']['ce'] == pytest.approx(-np.log(.8*.6)/3)


def test_batched_observations_match_duplicate_aware_stream():
    torch.manual_seed(42)
    lengths = {'move': 2.}
    models = {k: TemporalTracker([TemporalProgress(k)], k, lengths) for k in MODES}
    models['history'] = StepTracker('history', [ProgressScorer('history')], lengths)
    poses = np.array([[0., 0., 0.], [.3, .1, 0.], [.3, .1, 0.], [.6, .1, -.8]])
    audit = {k: dict(frames=0, max_error=0., different_choices=0) for k in MODES}
    labels, probabilities = infer(models, ['Walk forward.', 'Walk to the door.'], poses, audit)
    for p in probabilities.values():
        assert (p[1] == p[2]).all()
    for value in audit.values():
        assert value['frames'] == 4 and value['different_choices'] == 0
    assert set(labels) == set(METHODS)


def test_bootstrap_pairs_routes_before_scenes():
    def record(scene, route, gain):
        return dict(scene=scene, route=route, reference={
            level: {k: dict(correct=(gain if k == 'chain' and level != 'thin' else 0.)) for k in METHODS}
            for level in LEVELS})
    rows = [record('a', '1', 0), record('a', '1', 1), record('a', '2', 1), record('b', '3', 0)]
    result = report(rows, 'reference')
    assert result['routes'] == 3
    assert result['delta']['chain']['correct']['delta'] == .5
    assert result['delta']['chain']['correct']['ci95'] == [0., .75]
    assert result['thinning']['chain']['correct']['delta'] == -.5
