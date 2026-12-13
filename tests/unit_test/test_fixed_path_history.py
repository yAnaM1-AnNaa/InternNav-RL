from copy import deepcopy

import numpy as np
import pytest

from scripts.eval.fixed_path_history import compare, play, scores, spread, summarize


def record(tilt, arm, *, last=66, anchor=0):
    rows = [dict(index=i, pose=(float(i)*3, 0., 0.), info={}) for i in range(last+1)]
    frames = list(range(anchor+1))
    rows[anchor]['info']['queries'] = [dict(instruction='go', frames=frames,
        reply='↓' if tilt else '12 45', down_replies=['12 45'] if tilt else [])]
    # After the pin, four evenly spaced normal frames following its observation.
    pinned = anchor+int(tilt)
    later = np.linspace(pinned+1, last+int(tilt)-1, 4, dtype=np.intp).tolist()
    selected = [pinned, *later] if arm == 'bounded' else sorted([pinned, *range(last+int(tilt)-4, last+int(tilt))])
    rows[-1]['info']['queries'] = [dict(instruction='go', frames=selected+[last+int(tilt)], reply='↑')]
    return dict(uid='scene/11', seed=42, part=3, arm=arm, events=rows,
                task=dict(instruction='go', scene='scene', route='route'))


def test_pre_anchor_history_is_eligible_for_spread_even_when_it_includes_upright_twin():
    assert spread([], None) == []
    assert spread([0, 2, 3], 1) == [0, 1, 2, 3]
    assert spread([0, 1, 2, 3, 4, 5, 6], 4) == [0, 1, 3, 4, 6]
    assert spread([0, 1, 2, 3, 4, 5], None) == [0, 1, 2, 3, 5]


@pytest.mark.parametrize('tilt', [True, False])
def test_same_request_and_coverage_group(tilt):
    a = record(tilt, 'bounded', anchor=2)
    b = record(tilt, 'coverage_start', anchor=2)
    result = compare(a, b)
    assert result['counts']['verified'] == 2
    report = summarize([result])
    assert report['fixed']['all']['replay']['age64_matched']['difference'] == 0.
    group = report['fixed']['tilted' if tilt else 'other']['span']['age64_upright']
    assert group['requests']['coverage_start'] == 1
    assert group['macro']['coverage_start'] == pytest.approx(0 if tilt else 1/3)
    assert group['difference'] == pytest.approx(-1/3)
    assert report['fixed']['full']['span']['coverage']['episodes'] == 1


def test_age_eligible_support_and_decomposition():
    row = compare(record(False, 'bounded'), record(True, 'coverage_start'))
    short = compare(record(False, 'bounded', last=16), record(True, 'coverage_start', last=16))
    short['uid'] = 'scene/12'
    results = summarize([row, short])
    split = results['decomposition']['age64_upright']
    assert split['observed']['episodes'] == 1 and split['selection']['episodes'] == 1
    # Base retrieves normal 0 and 1. Replay on the tilted path keeps normal 1, live keeps neither.
    assert split['observed']['difference'] == pytest.approx(-2/3)
    assert split['path']['difference'] == split['selection']['difference'] == pytest.approx(-1/3)
    assert results['fixed']['all']['span']['coverage']['episodes'] == 2
    assert summarize([short])['decomposition']['age64_upright'] is None
    with pytest.raises(ValueError, match='unique'):
        summarize([row, row])


def test_replay_must_match_every_bounded_capture(monkeypatch):
    a = record(True, 'bounded')
    corrupt = deepcopy(a)
    corrupt['events'][-1]['info']['queries'][0]['frames'][2] += 1
    with pytest.raises(ValueError, match='replay changed'):
        play(corrupt)
    monkeypatch.setenv('INTERNVL_VISUAL_HISTORY_MODE', 'coverage_start')
    with pytest.raises(ValueError, match='bounded sampling'):
        play(a)


def test_no_synthetic_images_from_the_future():
    with pytest.raises(ValueError, match='future'):
        scores(np.zeros((4, 3)), [33], {33: (4, False)})
