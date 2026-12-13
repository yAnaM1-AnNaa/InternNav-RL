import numpy as np
import pytest

from scripts.eval.predict_previous_cut import compress, decisions, extract
from scripts.eval.score_previous_cut import MODELS, outcomes, summarize


def test_pack_and_score_joint_decisions():
    # The highest-mass path is [1,2], marginal thresholding can instead give [1].
    p = np.array([[.55, .2], [.1, .8]], np.float32)
    np.testing.assert_equal(extract(compress(p), 2), np.tril(p))
    choice = decisions(p, .5, .5)
    assert choice['cuts'] == [1, 2] and choice['independent'] == [1]
    joint, marg = outcomes('Walk. Turn. Wait.', [1, 2], p, choice, .5)
    assert joint['complete'] == 1 and marg['complete'] == 0
    assert joint['nll'] == marg['nll']
    assert joint['joint'] == pytest.approx(-np.log(.55*.8))
    with pytest.raises(ValueError):
        extract(compress(p), 3)


def test_route_vs_instruction_means_and_all_planned_pairs():
    p = np.array([[.55, 0.], [.1, .8]])
    cuts = decisions(p, .5, .5)
    rows = []
    for n, s in enumerate('aaab'):
        ref = [1, 2] if s == 'a' else [1]
        j, m = outcomes('Walk. Turn. Wait.', ref, p, cuts, .5)
        scores = {k: j if k == 'pair' else m for k in MODELS}
        rows.append(dict(uid=str(n), scene=s, route=1, reference=ref, scores=scores))
    summary = summarize(rows)
    assert summary['differences']['pair_minus_pair_marg']['gained'] == 3
    assert summary['differences']['pair_minus_pair_marg']['lost'] == 1
    assert summary['differences']['pair_minus_pair_marg']['delta'] == 0
    assert summary['differences']['pair_minus_context']['delta'] == 0
    assert summary['methods']['pair']['correct'] == 3
