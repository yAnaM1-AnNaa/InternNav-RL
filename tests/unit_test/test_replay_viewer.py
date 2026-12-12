import gzip
import json

import pytest

from scripts.eval.build_replay import build


def test_offline_replay_keeps_stop_and_quotes_free_text(tmp_path):
    frame = dict(i=0, t=0., pose=[0., 0., 0.], a=None, b=None, raw=None, source=0, reply='</script> 不执行',
                 aPrefix=None, bPrefix=None, aExpert=None, bExpert=None)
    trace = dict(routes=[dict(scene='room', route='1', frames=[frame])])
    src, out = tmp_path / 'routes.json.gz', tmp_path / 'replay.html'
    src.write_bytes(gzip.compress(json.dumps(trace).encode('utf8')))
    build(src, out)
    rendered = out.read_text(encoding='utf8')
    assert '</script> 不执行' not in rendered
    assert json.loads(rendered.split('id="trace">', 1)[1].split('</script>', 1)[0]) == trace
    assert '<script src=' not in rendered
    frame['a'] = [[0, 1]]
    src.write_bytes(gzip.compress(json.dumps(trace).encode('utf8')))
    with pytest.raises(ValueError, match='Invalid path'):
        build(src, out)
