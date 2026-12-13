import itertools
import math

import numpy as np
import pytest
import torch

from internnav.model.utils.context_boundaries import GapTagger, build_vocab, decode, encode, padded
from internnav.model.utils.previous_cut import (
    METHODS, PreviousSegmenter, PreviousTagger, joint_loss, marginals, paths, teacher,
)


def all_cuts(gaps):
    return [indices for count in range(gaps+1) for indices in itertools.combinations(range(1, gaps+1), count)]


@pytest.mark.parametrize('n', range(9))
def test_enumeration(n):
    p = np.random.default_rng(7*n).uniform(.001, .999, size=(n, n))
    options = all_cuts(n)
    prob = {s: math.exp(-joint_loss(p, s)) for s in options}
    assert sum(prob.values()) == pytest.approx(1.)
    assert marginals(p) == pytest.approx([sum(v for s, v in prob.items() if k in s) for k in range(1, n+1)])
    found = paths(p)
    for k in range(n+1):
        best = max((s for s in options if len(s) == k), key=prob.get)
        assert found.boundaries[k] == best
        assert found.scores[k] == pytest.approx(math.log(prob[best]))
    for cap in (0, 1, 3, 5, None):
        for q in (.2, .5, .8):
            predicted = found.choose(q, cap)
            best = max((s for s in options if cap is None or len(s) <= cap),
                       key=lambda s: prob[s]*((1.-q)/q)**len(s))
            assert predicted == list(best)


def test_independent_control_and_deterministic_ties():
    for p in ([.7]*7, [.5, .8, .7, .1, .6, .2, .4, .1, .9, .9], [0., 1., .2]):
        scores = np.repeat(np.asarray(p)[:, None], len(p), axis=1)
        assert marginals(scores) == pytest.approx(p)
        for t in (.4, .5, .7):
            for k in (3, 5, None):
                assert paths(scores).choose(t, k) == decode(p, t, k)
    with pytest.raises(ValueError):
        paths(np.array([[np.nan]]))
    with pytest.raises(ValueError):
        joint_loss(np.ones((2, 2)), [2, 1])


def test_target_only_reveals_previous_labels():
    logits = torch.arange(16).reshape(1, 4, 4)
    ref = torch.tensor([[1., 0., 1., 0.]])
    assert teacher(logits, ref).tolist() == [[0, 5, 9, 15]]
    altered = ref.clone()
    altered[:, 2:] = 0
    assert torch.equal(teacher(logits, ref)[:, :3], teacher(logits, altered)[:, :3])


@pytest.mark.parametrize('method', METHODS)
def test_initial_shared_model_gradients_and_padding(method):
    texts = ['Leave through the door. Wait on the stairs.', 'Turn.']
    vocab = build_vocab(texts)
    x = padded([encode(t, vocab) for t in texts])
    torch.manual_seed(32)
    base = GapTagger(vocab, 'context').eval()
    torch.manual_seed(32)
    net = PreviousTagger(vocab, method).eval()
    scores = net(*x)
    baseline = base(*x)
    assert torch.allclose(scores, baseline.unsqueeze(-1).expand_as(scores))
    teacher(scores, torch.zeros_like(baseline)).sum().backward()
    head = net.tagger.output
    assert head.duration.grad.abs().max() > 0
    if method == 'pair':
        assert head.query.weight.grad.abs().max() > 0
    tagger = PreviousSegmenter(vocab, [net], .4)
    a, b = tagger.conditional(texts)
    assert b.shape == (0, 0)
    assert np.allclose(a, tagger.conditional(texts[:1])[0], atol=1.e-6)
    assert tagger('Turn.')['cuts'] == []
