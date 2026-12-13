import json
import math

import pytest

from scripts.eval.export_navigation_viewer import ACTIONS, checked, fragments, reduced_path, relative, render
from scripts.eval.predict_start_outlines import digest


def test_relative_coordinates():
    origin = dict(start=[0, 1, 0], yaw=0.)
    assert relative(origin, [1, 1, -2]) == [1., 2., 0.]
    assert relative(dict(origin, yaw=math.pi/2), [-1, 2, 0]) == pytest.approx([0., 1., 1.])


def test_reduced_trace_preserves_radius_when_rounded():
    r = dict(task=dict(start=[0, 0, 0], yaw=0.), positions=[[0, 0, 0], [0, 0, -.25]],
             distances=[3.2499999, 2.9999999], events=[dict(action='move_forward', pose=(0., 0., 0.),
                   info=dict(queries=[dict(frames=[0], reply='↓', down_replies=['15 20'])]))],
             stats=dict(status='timeout'))
    p, q, imgs = reduced_path(r)
    assert p[1][1] == .25 and p[1][3] == 3. and p[1][-1] == 1
    assert ACTIONS[p[1][5]] == 'timeout'
    assert q == {'0': [[0], ['↓', '15 20']]} and not imgs
    r['events'][0]['pose'] = [.42, .1, 0.]
    with pytest.raises(ValueError):
        reduced_path(r)


def test_spans_and_serialization(tmp_path):
    text = 'Walk through, and then turn left!'
    assert ''.join(fragments(text, [2])) == text
    payload = dict(through=3, tags=['x'], checksums={}, rows=[dict(pair=[], text='</script><script>alert(9)')])
    out = tmp_path/'page.html'
    render(payload, out)
    assert '</script><script>alert' not in out.read_text()
    assert json.loads(out.with_suffix('.json').read_bytes())['sha256'] == digest(out)


def test_checksum_duplicate_and_malformed_data(tmp_path):
    path = tmp_path/'values.json'
    path.write_text('[{"uid":"x"}]')
    info = dict(values_sha256=digest(path))
    assert checked(tmp_path, header=info) == {'x': {'uid': 'x'}}
    path.write_text('[{"uid":"x"},{"uid":"x"}]')
    with pytest.raises(ValueError, match='Checksum'):
        checked(tmp_path, header=info)
    with pytest.raises(ValueError, match='duplicate'):
        checked(tmp_path, header=dict(values_sha256=digest(path)))
