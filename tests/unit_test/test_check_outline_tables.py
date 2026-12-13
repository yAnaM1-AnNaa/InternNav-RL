import numpy as np
import pytest

from scripts.eval.check_outline_tables import NLL, contribution, draws_by_scene, groups, verify_metrics


def record(**changes):
    row = dict(model='reference', uid='abc/4', scene='abc', excluded='', reference_cuts=2, tokens=12,
               separators=2, correct=10, nll=4.1, delimiter_nll=2.0, eos_nll=0.1, outcome='wrong_boundary',
               complete=0., boundary_f1=.5, word_sequence=1., valid=1., relaxed=0.)
    row.update(changes)
    return row


def test_disjoint_partition_conserves_nll_and_effective_token_count():
    v = contribution(record())
    np.testing.assert_allclose(v[0], v[1:4].sum(axis=0))
    np.testing.assert_allclose(v[3], [2., 9])
    np.testing.assert_allclose(v[4], [4.1/12, 1])
    np.testing.assert_allclose(v[5], [10., 12])
    assert v[6].tolist() == [0., 1.]


def test_ineligible_examples_still_count_for_decoding():
    v = contribution(record(excluded='protocol', **dict.fromkeys(NLL, '')))
    assert not v[:6].any()
    assert np.all(v[6:, 1] == 1)


@pytest.mark.parametrize('changes', [dict(excluded='over_six'), dict(tokens=3), dict(nll=1.9),
                                     dict(nll=np.nan), dict(valid=.6), dict(separators=3),
                                     dict(outcome='exact'), dict(correct=13)])
def test_reject_malformed_evidence(changes):
    with pytest.raises(ValueError):
        contribution(record(**changes))


def test_scene_draws_have_fixed_denominator_in_clusters():
    for w in draws_by_scene(3, draws=20):
        assert w.shape == (20, 3)
        assert np.all(w.sum(axis=1) == 3)
        assert (w > 1).any()


def test_readback_rejects_changed_table_and_duplicates():
    verify_metrics([dict(v=1./3)], [dict(v='0.3333333333333')])
    with pytest.raises(ValueError):
        verify_metrics([dict(v=0.)], [dict(v='nan')])
    with pytest.raises(ValueError, match='Repeated'):
        groups([record(), record()])
    with pytest.raises(ValueError, match='Incomplete'):
        groups([record()])
