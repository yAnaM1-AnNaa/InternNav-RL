import json
from types import SimpleNamespace

import numpy as np
import pytest

from internnav.model.utils.command_filter import commands
from internnav.model.utils.stream_correction import FORMAT, StreamCorrection


def loaded(tmp_path):
    coef = np.zeros((21, 4))
    coef[0, :] = .05
    data = dict(format=FORMAT, model=dict(features='motion', weights=coef.tolist()))
    dst = tmp_path/'model.json'
    dst.write_text(json.dumps(data))
    selector = SimpleNamespace(adaptive=SimpleNamespace(max_blend=0.), risk=None, continuity=None)
    with pytest.raises(ValueError, match='center'):
        StreamCorrection.load(dst, None)
    model = StreamCorrection.load(dst, selector)
    selector.risk = 'other'
    with pytest.raises(ValueError, match='center'):
        StreamCorrection.load(dst, selector)
    return model


def test_correction_uses_current_plan_and_resets_on_gaps(tmp_path):
    step = np.linspace(0., 3., 33)
    path = np.column_stack((step, step*.15))
    pose = np.zeros(3)
    mode = loaded(tmp_path)
    for tick, source, restart in ((2, 1, True), (3, 2, False), (5, 2, True)):
        trial, info = mode.apply(path, pose, tick, source)
        assert info['applied'] and info['restarted'] is restart and info['source'] == source
        assert 0. < info['max_m'] <= .04 and commands(trial) == commands(path)
    for pos, src, down in ((None, 5, False), (pose, 7, False), (pose, 5, True), (pose, None, False)):
        trial, info = mode.apply(path, pos, 6, src, look_down=down)
        assert trial is path and info['skipped'] and mode.last_tick is None
    mode.reset()
    assert not mode.control.context.poses


def test_unexpected_edit_is_rejected_even_for_continuous_output(tmp_path):
    mode = loaded(tmp_path)
    path = np.column_stack((np.linspace(0., 3., 33), np.zeros(33)))
    mode.control.apply = lambda *a, **kw: path+.05
    with pytest.raises(ValueError, match='controller mismatch'):
        mode.apply(path, np.zeros(3), 2, 2)
    assert mode.last_tick is None
