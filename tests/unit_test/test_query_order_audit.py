import pytest

from scripts.eval.query_order_audit import check_config, fork, sensitivity


def event(answer, *, down=None, action='move_forward'):
    q = dict(instruction='Go.', frames=[0], reply=answer)
    if down:
        q['down_replies'] = [down]
    return dict(index=0, pose=[0., 0., 0.], info=dict(queries=[q]), action=action, rgb='0000.jpg')


def test_shared_prefix_ends_at_first_different_answer_even_when_action_matches():
    a = event('↓', down='80 90')
    b = event('↓', down='80 100')
    d = fork([a, {}], [b, {}], lambda name: name == '0000.jpg')
    assert d['index'] == 0 and d['phase'] == 'down_text' and d['transition'] == 'pixel_to_pixel'
    assert d['initial'] == 'down_to_down' and d['queries'] == d['saved'] == 1
    assert fork([a], [event('→')])['phase'] == 'level_type'
    assert fork([a], [dict(a, action='turn_right')])['phase'] == 'action_only'
    assert fork([a], [a])['phase'] == 'same'
    with pytest.raises(ValueError, match='pose'):
        fork([a], [dict(b, pose=[0., .01, 0.])])
    with pytest.raises(ValueError, match='preview'):
        fork([a], [b], lambda name: False)
    b['info']['queries'][0]['frames'] = [1]
    with pytest.raises(ValueError, match='history'):
        fork([a], [b])


def test_query_comparison_requires_identical_other_conditions():
    x = dict(switches=dict(QUERY_ORDER='prefill', CACHE='1'))
    y = dict(switches=dict(QUERY_ORDER='answer_first', CACHE='1'))
    check_config(x, y)
    with pytest.raises(ValueError, match='Other navigation'):
        check_config(x, dict(y, alternative=True))
    with pytest.raises(ValueError, match='Expected'):
        check_config(y, x)


def test_drop_one_excludes_whole_scenes():
    def arm(*scores):
        keys = ('success', 'spl', 'ne_m', 'strict_1m', 'oracle_success', 's2')
        return dict(by_scene={i: dict.fromkeys(keys, x) for i, x in enumerate(scores)})
    rows = sensitivity(dict(a=arm(0., 0., .5), b=arm(.5, 1., .5)))
    assert rows['success'] == dict(mean=.5, minimum=.25, maximum=.75)
