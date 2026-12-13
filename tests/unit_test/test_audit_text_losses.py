from copy import deepcopy
import math

import pytest

from scripts.eval.audit_text_losses import contrasts, recompute


def test_check_capped_and_stable_tie_break():
    scores = dict(complete=1, unbounded=0, gaps=6, predicted=5, tp=5,
                  nll=6*math.log(2), brier=1.5)
    row = dict(uid='a', reference=[1, 2, 3, 4, 5], scores={'key': scores})
    out = recompute([row], 'key', {'a': [.5]*6}, .5)
    assert out['correct'] == 1 and out['uncapped'] == 0
    assert out['fraction_nll_positive'] == pytest.approx(5/6)
    bad = deepcopy(row)
    bad['scores']['key']['nll'] += .01
    with pytest.raises(ValueError, match='Loss mismatch'):
        recompute([bad], 'key', {'a': [.5]*6}, .5)
    with pytest.raises(ValueError, match='Invalid saved probability'):
        recompute([row], 'key', {'a': [float('nan')]*6}, .5)


def test_discordant_losses_and_denominators():
    rows = [
        dict(scene='a', scores={'a': dict(complete=1, nll=1.3, gaps=10),
                                'b': dict(complete=0, nll=.8, gaps=10)}),
        dict(scene='b', scores={'a': dict(complete=0, nll=1., gaps=20),
                                'b': dict(complete=1, nll=1.2, gaps=20)})]
    report = contrasts(rows, 'a', 'b')
    assert report['improved_loss_but_lost'] == report['higher_loss_but_gained'] == 1
    assert report['complete']['delta'] == 0
    assert report['bce']['delta'] == pytest.approx(-.01)
    assert report['bce']['ci95'] == pytest.approx([-.05, .01])
