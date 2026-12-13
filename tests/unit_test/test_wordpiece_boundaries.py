import copy

import pytest
import torch

from internnav.model.utils.wordpiece_boundaries import METHODS, LowRankProjection, Tokens, WordPieceTagger, align
from scripts.train.fit_wordpiece_boundaries import Schedule, cache, evaluate, loss_for, signature, trained


def test_wordpiece_neighbors_use_previous_end_and_next_start():
    text = "Walk and then upstairs."
    item = align(text, [2, 3, 4, 5, 6, 7, 8, 9],
                 [(0, 0), (0, 4), (5, 8), (9, 13), (14, 16), (16, 22), (22, 23), (0, 0)])
    assert item.neighbors.tolist() == [[1, 4]] and item.cues.shape == (1, 5)
    with pytest.raises(ValueError):
        align(text, [1, 2], [(0, 4), (0, 0)])
    with pytest.raises(ValueError):
        align(text, [1]*513, [(0, 1)]*513)


def test_learning_rate_schedule():
    s = Schedule()
    assert s.factor(1, 100) == pytest.approx(.2)
    assert s.factor(5, 100) == pytest.approx(1.)
    assert s.factor(100, 100) == pytest.approx(.1)
    with pytest.raises(ValueError):
        s.factor(101, 100)


def test_qv_lora_has_initial_parity_and_freeze_invariants():
    transformers = pytest.importorskip('transformers')
    cfg = transformers.BertConfig(vocab_size=16, hidden_size=16, intermediate_size=24,
                                  num_attention_heads=2, num_hidden_layers=2)
    encoder = transformers.BertModel(cfg, add_pooling_layer=False)
    x = Tokens(torch.tensor([2, 4, 5, 6, 3]), torch.tensor([[1, 2], [2, 3]]), torch.zeros(2, 5))
    single = Tokens(torch.tensor([2, 5, 3]), torch.empty((0, 2), dtype=torch.long), torch.empty(0, 5))
    data = [(x, torch.tensor([0., 1.])), (single, torch.zeros(0))]
    outputs = {}
    for mode in METHODS:
        torch.manual_seed(42)
        m = WordPieceTagger(copy.deepcopy(encoder), mode)
        s = signature(m, frozen=True)
        initial = trained(m)
        outputs[mode] = evaluate(m, data, 2)
        if mode == 'frozen':
            assert evaluate(m, cache(m, data, 2), 2) == outputs[mode]
        else:
            with pytest.raises(ValueError):
                cache(m, data, 2)
        m.train()
        assert not m.encoder.training and m.head.training
        loss, n, _ = loss_for(m, data)
        loss.backward()
        assert n == 2
        if mode == 'lora':
            projections = [v for v in m.modules() if isinstance(v, LowRankProjection)]
            assert len(projections) == 4
            assert all(p.dropout.training and p.B.grad.abs().sum() > 0 for p in projections)
        torch.optim.SGD(m.trainable().values(), .01).step()
        assert s == signature(m, frozen=True)
        assert any(not torch.equal(initial[k], v) for k, v in m.trainable().items())
        m.restore(initial)
        assert outputs[mode] == evaluate(m, data, 2)
        with pytest.raises(ValueError):
            m.restore({})
    assert outputs['frozen'] == outputs['lora'] == outputs['full']
