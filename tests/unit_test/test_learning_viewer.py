import json

import pytest

from scripts.eval.export_learning_viewer import html_dump, ordinary_row, record, updates, validate


def test_export_distinguishes_initialization_primary_and_selected_checkpoint():
    rows = [record(0, .125), record(1, .4), record(2, .2), record(3, .2)]
    validate(rows, 2)
    validate(rows, 0, allow_zero=True)
    with pytest.raises(ValueError):
        validate(rows, 3)
    with pytest.raises(ValueError):
        validate([rows[0], rows[2]], 2)
    with pytest.raises(ValueError):
        record(1, float('nan'))
    with pytest.raises(ValueError):
        record(1, 0., accuracy=1.1)


def test_optimal_token_trace_preserves_denominator_and_omits_identifiers():
    steps = [dict(uid='first', tokens=1, nll=.1, ce=.1, grad_norm=2., lr=1.e-4),
             dict(uid='second', tokens=4, nll=1.6, ce=.4, grad_norm=.7, lr=1.e-4)]
    clean = updates(steps, .34)
    assert len(clean) == 2 and clean[0] == [1, .1, 2., 1.e-4]
    with pytest.raises(ValueError):
        updates(steps, .25)
    steps[0]['ce'] = .3
    with pytest.raises(ValueError):
        updates(steps, .34)


def test_no_invented_fixed_probe_and_no_html_escape_from_json():
    row = ordinary_row(dict(epoch=2, dev_bce=.04, online_bce=.05, dev_at_half={'complete': .83}), 'text')
    assert row == dict(epoch=2, dev=.04, online=.05, accuracy=.83)
    text = html_dump({'run': '</script>测试'})
    assert '<' not in text and json.loads(text)['run'] == '</script>测试'
