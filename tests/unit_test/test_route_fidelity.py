import pytest

from scripts.eval.route_fidelity import collect_actions, evaluate, sequence_metrics


def test_ignore_decisions_after_completion():
    targets = ['NEXT Walk right.', 'NEXT Turn left.', 'DONE']
    scores = sequence_metrics(targets, [targets[0], 'DONE', targets[1], 'DONE'])
    assert scores['exact_route'] == 0
    assert scores['word_f1'] == scores['direction_match'] == .5
    assert scores['early_done'] == 1
    assert sequence_metrics(targets, ['NEXT walk RIGHT', 'NEXT turn left', 'DONE'])['exact_route'] == 1
    assert collect_actions(['NEXT Walk']*3)[1] == 'repeated_plan'
    assert collect_actions(['STOP'])[1] == 'invalid_plan'
    assert collect_actions(['NEXT Walk'])[1] == 'no_end'
    assert collect_actions(['NEXT Walk', 'NEXT Turn'], limit=1)[1] == 'step_limit'


def test_whole_sequence_bootstrap_and_missing_rows():
    rows = [dict(episode_line=1, goal='Walk right and turn left.', input_goal='Walk right and turn left.',
                 scene_id='a', route_id='u', mode='self_history', expected=t, step_index=i, generated=t)
            for i, t in enumerate(['NEXT Walk right.', 'NEXT Turn left.', 'DONE'])]
    result = evaluate(rows)
    assert result['route_macro']['sentence']['exact_route'] == 0.
    assert result['route_macro']['lora']['exact_route'] == 1.
    assert result['lora_minus_sentence']['exact_route']['delta'] == 1.
    with pytest.raises(ValueError):
        evaluate(rows[1:])
