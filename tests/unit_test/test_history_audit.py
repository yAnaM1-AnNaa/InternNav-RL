from copy import deepcopy

import pytest

from internnav.model.utils.visual_history import VisualHistory
from scripts.eval.history_audit import inspect_history


def test_wider_history_is_opt_in_and_counts_the_anchor(monkeypatch):
    monkeypatch.setenv('INTERNVL_VISUAL_HISTORY_MODE', 'bounded')
    for bank, limit in [(VisualHistory(), 5), (VisualHistory(bounded_limit=8), 8)]:
        for i in range(48):
            before = bank.capture(None)
        assert len(bank.select(before, 8)) == limit
        anchor = bank.capture(None, look_down=True)
        bank.set_anchor(anchor)
        for i in range(400):
            current = bank.capture(None)
            chosen = bank.select(current, 8)
            assert chosen[0] is anchor and len(chosen) == min(limit, i+1)
            assert current not in chosen
        assert len(bank._recent)+len(bank._archive) <= 96
    for invalid in (0, True, 33, 6.5):
        with pytest.raises(ValueError):
            VisualHistory(bounded_limit=invalid)


def test_recover_direct_capture_order_and_catch_silent_clipping():
    events = [dict(index=i, info={}) for i in range(9)]
    events[0]['info']['queries'] = [dict(frames=[0], reply='↓', down_replies=['12 12'])]
    events[4]['info']['queries'] = [dict(frames=[1, 2, 3, 4, 5], reply='→→→→')]
    events[8]['info']['queries'] = [dict(frames=list(range(1, 10)), reply='STOP')]
    row = dict(events=events)
    checked = inspect_history(row, 8)
    assert checked[-1]['past'] == list(range(8)) and checked[-1]['anchor'] == 1
    for variant in ([1, 3, 5, 7, 8, 9], [0, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 2, 3], [1, 2, 5, 12]):
        broken = deepcopy(row)
        broken['events'][-1]['info']['queries'][0]['frames'] = variant
        with pytest.raises(ValueError):
            inspect_history(broken, 8)
    # Landmark retrieval can include both the upright and the tilted observation at step zero.
    events[4]['info']['queries'][0]['frames'] = list(range(6))
    events[8]['info']['queries'][0]['frames'] = [0, 1, 2, 3, 8, 9]
    checked = inspect_history(row, 5, bounded=False)
    assert checked[-1]['past'] == [0, 0, 1, 2, 7]
