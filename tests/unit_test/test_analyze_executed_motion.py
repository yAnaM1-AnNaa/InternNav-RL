from copy import deepcopy

import numpy as np
import pytest

from internnav.model.utils.command_filter import FilterConfig
from scripts.eval.analyze_executed_motion import aggregate, measure


def sample():
    points = np.column_stack((np.linspace(0., 3.2, 33), np.zeros(33))).tolist()
    q = dict(trajectory=points, prefix=points[:9])
    events = []
    for i in range(8):
        info = {'queries': [q]} if i in (0, 4) else {}
        events.append(dict(info=info, pose=(.25*i, 0., 0.), action='move_forward', collided=False))
    return dict(events=events, uid='s/0', task=dict(scene='s', route='r'), part=1, stats=dict(status='timeout'))


def test_executed_blocks_are_checked_but_collisions_reset_the_filter():
    row = sample()
    result = measure(row, FilterConfig())
    assert result['counts']['checked'] == 8
    assert result['means']['prefix50'] == pytest.approx([0., 0.])
    assert aggregate([result])['metrics']['prefix50']['support'] == 1
    row['events'][1]['collided'] = True
    del row['events'][2:4]
    result = measure(row, FilterConfig())
    assert result['counts']['checked'] == 6 and result['counts']['cleared_on_contact'] == 1
    assert not result['support']
    row['events'][4]['action'] = 'turn_right'
    with pytest.raises(ValueError, match='Decoded'):
        measure(row, FilterConfig())


def test_empty_pixel_action_fallback_and_bad_prefix():
    row = sample()
    q = deepcopy(row['events'][0]['info']['queries'][0])
    q.update(trajectory=np.zeros((33, 2)).tolist(), prefix=np.zeros((9, 2)).tolist(), empty_path=True)
    row['events'][0].update(info=dict(queries=[q]), action='turn_left')
    del row['events'][1:4]
    result = measure(row, FilterConfig())
    assert result['counts']['checked'] == 5 and result['counts']['empty'] == 1
    q['prefix'][1][0] = 1.
    with pytest.raises(ValueError, match='trajectory'):
        measure(row, FilterConfig())


def test_replay_all_variants_on_common_support_and_check_endpoint_changes():
    from internnav.model.utils.command_filter import commands
    from internnav.model.utils.lateral_correction import WIDTH
    from scripts.eval.analyze_executed_motion import GROUPS, OPTIONS, check_control

    weights = {name: dict(features=name, weights=np.zeros((WIDTH[name], 4))) for name in GROUPS}
    record = measure(sample(), FilterConfig(), models=weights)
    assert record['counts']['edited_motion'] == 0
    result = aggregate([record], OPTIONS+GROUPS)['metrics']['prefix50']
    assert not result['no_comparison'] and result['support'] == 1
    assert result['paired']['motion_minus_raw']['difference'] == pytest.approx(0.)
    xy = np.array(sample()['events'][0]['info']['queries'][0]['trajectory'])
    changed = xy.copy()
    changed[-1, 0] += 1.e-4
    with pytest.raises(ValueError, match='endpoints'):
        check_control(xy, changed, commands(xy))
    changed = xy.copy()
    changed[-2, 1] += .06
    with pytest.raises(ValueError, match='limit'):
        check_control(xy, changed, commands(xy))
