import json
from types import SimpleNamespace

import pytest
import torch

from scripts.train.fit_clause_lora import aggregate, delimiter_indices, disjoint, probe_subset, select_epoch
from scripts.train.train_goal_lora import GoalExample, answer_logits, answer_loss


def test_teacher_forcing_only_supervises_answer_and_eos():
    """High-confidence prompt mistakes must not be included in the gradient."""
    x = torch.zeros((1, 6, 7))
    x[0, 0, 2] = 60
    x[0, 2, 5] = x[0, 3, 1] = x[0, 4, 3] = 17
    x.requires_grad_(True)

    def predict(**args):
        assert args['input_ids'].tolist() == [[3, 1, 2, 5, 1, 3]]
        assert args['attention_mask'].tolist() == [[0, 1, 1, 1, 1, 1]]
        assert not args['use_cache']
        return SimpleNamespace(logits=x)

    ids = torch.tensor([[5, 1, 3]])
    batch = dict(input_ids=torch.tensor([[3, 1, 2]]), attention_mask=torch.tensor([[0, 1, 1]]))
    assert torch.equal(answer_logits(predict, batch, ids).argmax(-1), ids)
    loss, first = answer_loss(predict, batch, ids, with_start=True)
    assert loss.item() < 1e-5 and first.argmax(-1).item() == 5
    loss.backward()
    assert not x.grad[:, :2].any() and not x.grad[:, -1].any()
    assert x.grad[:, 2:5].abs().sum(dim=-1).gt(0).all()


def test_token_aggregation_and_checkpoint_choice():
    rows = [dict(nll=3, tokens=1, eos_nll=3, correct=0),
            dict(nll=3, tokens=3, eos_nll=.5, correct=2, separators=1, delimiter_nll=1.3)]
    rows[0]['delimiter_nll'] = 0
    stats = aggregate(rows)
    assert stats['token_ce'] == 1.5 and stats['example_ce'] == 2
    assert stats['token_accuracy'] == .5 and stats['eos_ce'] == 1.75
    assert stats['delimiter_ce'] == 1.3
    assert aggregate([dict(nll=1, tokens=2)])['delimiter_ce'] is None
    assert select_epoch([dict(epoch=i, dev=dict(token_ce=v)) for i, v in [(1, 4), (2, 1), (3, 1)]]) == 2
    with pytest.raises(ValueError):
        aggregate([dict(nll=float('nan'), tokens=1)])
    with pytest.raises(ValueError):
        select_epoch([dict(epoch=1, dev=dict(token_ce=float('inf')))])


def test_separator_positions_allow_escaped_quotes_and_merged_punctuation():
    class Characters:
        eos_token_id = 0

        def __call__(self, text, **kwargs):
            return dict(input_ids=list(map(ord, text)), offset_mapping=[(j, j+1) for j in range(len(text))])

    target = json.dumps(['Pass "the corner"', 'Go left.', 'Wait.'])
    labels = [*map(ord, target), 0]
    idx = delimiter_indices(target, Characters(), labels)
    assert len(idx) == 2
    assert all(target[i:i+4] == '", "' for i in idx)
    with pytest.raises(ValueError, match='mismatch'):
        delimiter_indices(target, Characters(), labels+[0])


def test_split_leakage_and_reproducible_train_probe():
    keys = ('scenes', 'routes', 'texts', 'frames')
    a, b = ({k: {v} for k in keys} for v in (1, 2))
    disjoint(a, b)
    for key in keys:
        with pytest.raises(ValueError, match=key):
            disjoint(a, {**b, key: {1}})
    data = [GoalExample('', [], None, '', i, 0) for i in range(90)]
    names = {i: dict(uid=f'room/{i}') for i in range(90)}
    chosen = probe_subset(data, names)
    assert len(chosen) == 64 and chosen == probe_subset(data[::-1], names)


def test_pairing_resamples_scenes_and_normalizes_by_total_tokens():
    from scripts.eval.score_clause_loss import paired_ce
    rows = [dict(scene=sc, route=str(i), uid=sc+str(i), image=str(i), tokens=length, separators=1,
                 nll=nll, delimiter_nll=.6) for i, (sc, length, nll) in enumerate(
                     [('a', 2, 3.), ('a', 2, 2.), ('b', 8, 3.)])]
    baseline = dict(examples=rows)
    variant = dict(examples=[dict(r, nll=r['nll']-1, delimiter_nll=.3) for r in rows])
    result = paired_ce(baseline, variant)
    assert result['scenes'] == 2 and result['instructions'] == 3
    assert result['token_ce']['delta'] == -.25
    assert result['token_ce']['ci95'] == [-.5, -.125]
    assert result['delimiter_ce']['delta'] == pytest.approx(-.3)
    assert result['token_ce']['lower_scenes'] == 2
    variant['examples'][1]['tokens'] += 1
    with pytest.raises(ValueError, match='Unequal'):
        paired_ce(baseline, variant)
