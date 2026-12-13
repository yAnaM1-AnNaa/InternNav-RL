import pytest
import torch

from internnav.model.utils.context_boundaries import (
    FORMAT, UNK, ContextSegmenter, GapTagger, build_vocab, decode, encode, padded, token_rows,
)
from internnav.model.utils.instruction_spans import words

TEXTS = ['Go right and then turn left.', 'Stop.', 'Wait in the foyer. Go up the stairs and stand there.']


def test_tags_align_with_partition_and_unknowns():
    rows = token_rows(TEXTS[0])
    assert [r[0] for r in rows] == words(TEXTS[0])
    assert rows[2][1] == 'and then'
    tables = build_vocab(TEXTS+TEXTS)
    ids, _ = encode('Go downstairs.', tables)
    assert ids[0, 0] != UNK and ids[1, 0] == UNK
    with pytest.raises(ValueError):
        token_rows('and then...')


@pytest.mark.parametrize('kind', ['context', 'local'])
def test_gap_model_ignores_right_padding_and_handles_singletons(tmp_path, kind):
    torch.manual_seed(314)
    tables = build_vocab(TEXTS*2)
    model = GapTagger(tables, kind).eval()
    single = model(*padded([encode(TEXTS[0], tables)]))
    batch = model(*padded([encode(text, tables) for text in TEXTS]))
    torch.testing.assert_close(single[0], batch[0, :len(words(TEXTS[0]))-1])
    s = ContextSegmenter([model], tables, .5)
    assert s('Stop.')['cuts'] == []
    seq = s.scores(TEXTS)
    assert list(map(len, seq)) == [len(words(t))-1 for t in TEXTS]
    assert ''.join(part['text'] for part in s(TEXTS[0])['spans']) == TEXTS[0]
    state = dict(format=FORMAT, kind=kind, tables=tables, threshold=.5, states=[model.state_dict()])
    torch.save(state, tmp_path/'net.pt')
    assert ContextSegmenter.load(tmp_path/'net.pt').scores(TEXTS) == seq
    with pytest.raises(ValueError):
        ContextSegmenter([], tables, .5)


def test_probabilities_are_ranked_before_capping():
    values = [.5, .5, .9, .2, .6, .8, .95]
    assert decode(values, .5) == [1, 3, 5, 6, 7]
    assert decode(values, .5, None) == [1, 2, 3, 5, 6, 7]
    assert decode([], .5) == []
    for p in (float('nan'), 1.001, -.5):
        with pytest.raises(ValueError):
            decode([p], .5)


def test_masked_loss_is_per_valid_gap():
    from scripts.train.fit_context_boundaries import batch_loss, dataset, targets
    x = [{'goal': text, 'splits': [2] if i == 0 else []} for i, text in enumerate(TEXTS)]
    tables = build_vocab(TEXTS)
    rows = dataset(x, tables)
    model = GapTagger(tables, 'local')
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    loss, gaps, _ = batch_loss(model, rows)
    assert gaps == sum(len(words(t))-1 for t in TEXTS)
    assert (loss/gaps).item() == pytest.approx(0.69314718)
    with pytest.raises(ValueError):
        targets(3, [2, 1])
    with pytest.raises(ValueError):
        targets(3, [3])


def test_threshold_selection_and_per_gap_log_loss():
    import math
    from scripts.train.fit_context_boundaries import calibration, metrics, tune
    labels = [[1], [], []]
    probs = [[.9, .4], [.1], []]
    assert tune(labels, probs)['chosen']['threshold'] == .5
    assert metrics(labels, probs, .4)['correct'] == 2
    results = calibration(labels, probs)
    assert results['gaps'] == 3
    assert results['bce_clipped'] == pytest.approx(-math.log(.9*.6*.9)/3)
    assert results['brier'] == pytest.approx(.06)


def test_small_taggers_select_reload_and_resume(tmp_path):
    from argparse import Namespace
    from scripts.train.fit_context_boundaries import train_models
    args = Namespace(models=['context', 'local'], seeds=[42, 314], epochs=2, batch_size=3, lr=.003,
                     output=tmp_path, resume=True)

    def sample(loc):
        return [dict(key=(loc, str(i), '0'), goal=t, splits=[2] if i == 0 else []) for i, t in enumerate(TEXTS)]

    result = train_models(sample('A'), sample('B'), args)
    for name, item in result['models'].items():
        assert item['development']['chosen']['n'] == 3
        assert all(1 <= r['selected'] <= 2 for r in item['runs'])
        assert ContextSegmenter.load(tmp_path / (name+'.pt'))(TEXTS[1])['cuts'] == []
    assert train_models(sample('A'), sample('B'), args) == result
    with pytest.raises(ValueError):
        train_models(sample('C'), sample('B'), args)


def test_frozen_predictions_reject_wrong_inputs_and_nonfinite_probs():
    from scripts.eval.score_context_boundaries import verify_panel
    rows = [dict(uid='a/1', instruction='Go left and then turn right.')]
    weights = dict(context='frozen')
    record = dict(weights=weights, ids=['a/1'], models=dict(context=dict(threshold=.5, scores=[[.1, .9, .1]])))
    verify_panel(rows, record, weights)
    with pytest.raises(ValueError):
        verify_panel(rows, dict(record, ids=['b/1']), weights)
    with pytest.raises(ValueError):
        verify_panel(rows, record, dict(context='replaced'))
    with pytest.raises(ValueError):
        verify_panel([dict(rows[0], instruction='Stop.')], record, weights)
    record['models']['context']['scores'][0][1] = float('nan')
    with pytest.raises(ValueError):
        verify_panel(rows, record, weights)


def test_context_scoring_keeps_missing_and_over_limit_in_denominator():
    from scripts.eval.score_context_boundaries import boundary_metrics
    text = 'Go right and turn left. Walk past the window. Stop.'
    assert boundary_metrics(text, [2], [2])['complete'] == 1.
    assert boundary_metrics(text, [None, 2], [2])['complete'] == 0.
    labels = [1, 2, 3, 4, 5, 6]
    assert boundary_metrics(text, labels, labels[:5])['complete'] == 0.
    assert boundary_metrics(text, labels, labels)['complete'] == 1.


def test_tagged_outline_deploys_with_goal_task_and_rejects_invalid(monkeypatch):
    from types import SimpleNamespace
    from internnav.model.utils.goal_planner import GoalPlanner, GoalTask
    from internnav.model.utils.route_outline import InvalidOutline
    from internnav.model.utils.tagged_outline import ContextOutline

    calls = []

    def load(path):
        assert path == 'context.pt'

        def run(text):
            calls.append(text)
            return dict(spans=[dict(text=s) for s in text.split('|')])
        return run

    for name in ['GOAL_MODEL', 'GOAL_LORA', 'GOAL_OUTLINE', 'GOAL_BOUNDARIES', 'VERIFY_GOAL_DONE']:
        monkeypatch.delenv('INTERNVL_'+name, raising=False)
    monkeypatch.setattr(ContextSegmenter, 'load', load)
    monkeypatch.setenv('INTERNVL_GOAL_TAGGER', 'context.pt')
    agent = SimpleNamespace(model=object(), processor=None)
    planner = GoalPlanner(agent)
    assert planner.uses_outline and isinstance(planner.outline, ContextOutline)
    task = GoalTask('simulation', dict(goal='Walk  right.|Stop in the next room.', step_time=10), mode='closed_loop')
    task.plan(planner, object(), clock=lambda: 0)
    assert task.active == 'Walk right.'
    assert calls == [task.goal]
    for text in ('<|special|>', 'STOP', 'end\x00', 'a|b|c|d|e|f|g'):
        with pytest.raises(InvalidOutline):
            planner.outline(text, object())
    for name in ['GOAL_MODEL', 'GOAL_LORA', 'GOAL_OUTLINE', 'GOAL_BOUNDARIES', 'VERIFY_GOAL_DONE']:
        with monkeypatch.context() as env:
            env.setenv('INTERNVL_'+name, '1')
            with pytest.raises(ValueError):
                GoalPlanner(agent)


def test_canonical_command_spacing_still_checks_words_and_punctuation():
    from scripts.eval.audit_context_runtime import compare_text
    assert compare_text('Go left.Stop here.', ['Go left.', 'Stop here.'])
    assert not compare_text('Go left.  Stop here.', ['Go left.', 'Stop here.'])
    for changed in (['Go left', 'Stop here.'], ['Goleft.', 'Stop here.'], ['Go right.', 'Stop here.']):
        with pytest.raises(ValueError):
            compare_text('Go left.Stop here.', changed)
