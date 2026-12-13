import copy
import math

import pytest

from scripts.eval.predict_text_panels import check
from scripts.eval.score_text_panels import measure, public_labels, report
from scripts.eval.text_panels import public_inputs


def test_split_label_errors_and_separate_model_inputs():
    row = dict(scan='s', path_id=3, instructions=['Go right then wait.'], path=['unused'],
               new_instructions="[[['Go','right'],['wait']]]")
    original = public_inputs([row])
    assert public_labels([row]) == {'s/3/0': ([2], None)}
    assert list(original[0]) == ['uid', 'scene', 'route', 'instruction']
    for bad, reason in [('[]', 'count_or_corrupt'), ('[[]]', 'empty_or_malformed'),
                        ('broken', 'count_or_corrupt')]:
        v = dict(row, new_instructions=bad)
        assert public_inputs([v]) == original
        assert public_labels([v])['s/3/0'] == (None, reason)
    with pytest.raises(ValueError):
        public_inputs([row, row])
    check(original, [[.2, .8]])
    for v in ([], [[.2]], [[1., math.nan]], [[-1., .4]]):
        with pytest.raises(ValueError):
            check(original, v)


def test_gap_likelihood_and_execution_are_separate():
    rejected = measure('Go. Next turn left.', [1], [.9, .1, .1], .5)
    assert rejected['complete'] == 1 and not rejected['valid'] and not rejected['executable']
    assert rejected['nll'] == pytest.approx(-3*math.log(.9))
    long = measure('Go walk turn wait move stand leave', list(range(1, 7)), [.9]*6, .4)
    assert long['unbounded'] == 1 and long['complete'] == 0


def test_report_keeps_route_as_unit_with_variable_phrase_counts():
    right = measure('Go in.', [1], [.99], .4)
    wrong = measure('Go in.', [1], [.2], .4)
    rows = [dict(uid=str(i), scene='a' if i < 4 else 'b', route=str(i//3), reference=[1],
                 scores=dict(a=right if i < 3 else wrong, b=wrong if i < 3 else right))
            for i in range(5)]
    rows[-1]['route'] = 'x'
    result = report(rows, ['a', 'b'], draws=200)
    assert result['n'] == 5 and result['routes'] == 3
    assert result['methods']['a']['accuracy'] == .6
    assert result['methods']['a']['route_macro']['complete'] == pytest.approx(1/3)
    assert result['paired']['b_minus_a']['delta']['complete'] == pytest.approx(1/3)
    assert result['paired']['b_minus_a']['ci95']['complete'] == [0., 1.]
    broken = copy.deepcopy(rows)
    broken[0]['uid'] = '1'
    with pytest.raises(ValueError):
        report(broken, ['a', 'b'])
