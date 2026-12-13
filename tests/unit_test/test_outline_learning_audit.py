import json

import pytest

from scripts.eval.audit_outline_learning import assess, pair_generation, parse_for_audit, summarize_method


def test_outcome_types_are_exclusive_and_match_current_parser():
    goal = 'Go left. Stop here.'
    target = [2]
    for category, raw in [('exact', '["Go left.", "Stop here."]'),
                          ('changed_words', '["Go right.", "Stop here."]'),
                          ('wrong_boundary', '["Go left. Stop here."]'),
                          ('invalid_json', '['), ('invalid_command', '["STOP"]')]:
        outcome = assess(goal, raw, target)
        assert outcome['outcome'] == category
        assert bool(outcome['complete']) == (category == 'exact')
    assert assess(goal, '["Go left.","Stop here."]', [None])['complete'] == 0


def test_relaxed_parser_only_drops_count_constraint():
    choices = ['Walk east.'] * 7
    raw = json.dumps(choices)
    assert parse_for_audit(raw) == (choices, 'over_six')
    assert parse_for_audit(json.dumps(choices+['STOP'])) == ([], 'invalid_command')
    assert parse_for_audit(json.dumps(['x'*150]*7)) == ([], 'invalid_command')
    result = assess(' '.join(choices), raw, list(range(2, 14, 2)))
    assert result['complete'] == 0 and result['valid'] == 0
    assert result['relaxed'] == 1 and result['boundary_f1'] == 0.


def test_rank_changes_are_distinct_from_nll_sign_and_missing_labels():
    def output(ok):
        return dict(outcome='exact' if ok else 'wrong_boundary', complete=ok, relaxed=ok, word_sequence=1.,
                    valid=1., boundary_f1=ok)

    loss = dict(nll=2., tokens=5, separators=1, delimiter_nll=.3, eos_nll=.2, correct=2)
    entries = []
    for i, (a, b) in enumerate([(0., 1.), (1., 0.), (0., 0.)]):
        entries.append(dict(scene='x', route='y', uid=str(i), target=[1],
                            excluded='protocol' if i == 2 else None,
                            nll=dict(old=loss, new=dict(loss, nll=1.)),
                            scores=dict(old=output(a), new=output(b))))
    result = pair_generation(entries, 'old', 'new', draws=20)
    assert result['lost'] == result['gained'] == 1
    assert result['eligible_only'] == dict(lower_gained=1, lower_lost=1)
    assert summarize_method(entries, 'new')['means']['complete'] == 1/3
    with pytest.raises(ValueError):
        pair_generation(entries[:2], 'old', 'new')
