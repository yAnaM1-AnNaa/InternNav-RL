import itertools
import math

import numpy as np
import pytest

from scripts.eval.prepare_reranking import nbest, proposals
from scripts.eval.predict_reranking import flatten


def test_dynamic_program_matches_exhaustive_and_breaks_threshold_ties():
    rng = np.random.default_rng(17)
    for n in range(10):
        probs = rng.uniform(.0001, .9999, n)
        def gain(i):
            return math.log(probs[i-1]/(1.-probs[i-1]))-math.log(.4/.6)
        full = [(sum(map(gain, ids)), list(ids)) for m in range(6)
                for ids in itertools.combinations(range(1, n+1), m)]
        expected = sorted(full, key=lambda x: (-x[0], -len(x[1]), x[1]))[:8]
        result = nbest(probs, .4)
        assert [r[1] for r in result] == [r[1] for r in expected]
        assert [r[0] for r in result] == pytest.approx([r[0] for r in expected])
    assert nbest([.4]*7, .4)[0] == (0., [1, 2, 3, 4, 5])
    with pytest.raises(ValueError):
        nbest([np.nan], .3)


def test_no_likelihood_for_rejected_commands_and_no_labels_needed():
    class Tokenizer:
        eos_token_id = 7

        def encode(self, text, add_special_tokens):
            return [1, 4]

    candidates = proposals('Go. Stop.', [.99], .4, Tokenizer())
    assert candidates[0]['reason'] == 'protocol'
    rows = [dict(goal='Go. Stop.', uid='x', prompt=[9], candidates=candidates)]
    assert flatten(rows) == [dict(uid='x', rank=1, goal='Go. Stop.', prompt=[9], target=[1, 4, 7])]


def test_select_uses_development_not_test_and_can_choose_zero():
    from scripts.eval.score_reranking import dev_select, evaluate, select

    opts = [dict(cuts=[1], score=1., rank=0, nll=3.), dict(cuts=[2], score=.5, rank=1, nll=.1)]
    data = [dict(uid='x', scene='s', route='1', options=opts)]
    assert dev_select(data, dict(x=[1]))['chosen']['weight'] == 0.
    weight = dev_select(data, dict(x=[2]))['chosen']['weight']
    assert weight == .25 and select(opts, weight)['rank'] == 1
    assert select([], weight) is None
    refs = [dict(uid='x', scene='s', route='1', reference=[1], scores=dict(context=dict(executable=1)))]
    rows, stats = evaluate(data, refs, weight)
    assert stats['oracle'] == 1 and rows[0]['scores']['mix']['complete'] == 0
    assert stats['counts']['mix']['lost'] == 1
    assert stats['paired']['mix_minus_first']['delta']['complete'] == -1.
