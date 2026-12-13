import pytest

from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_guard_experiment import NEW, PILOT, SOURCE, START, SUPPLEMENT, extra_checks, identical


@pytest.mark.parametrize('modes', [PILOT, (NEW[0],), (NEW[1],)])
def test_exact_execution_identity(tmp_path, modes):
    old, extra = tmp_path/'original', tmp_path/'new'
    runtime = dict(source=SOURCE, weights={'model': 'abc'}, versions={'torch': 'abc'})
    source = dict(runtime=runtime, capture=12, policies=['bounded', START], panel='held', seed=42)
    candidate = dict(source, runtime=dict(runtime, source=SUPPLEMENT), policies=list(modes))
    write_record(old/'identity.json', source)
    write_record(extra/'identity.json', candidate)
    flags = {'VISUAL_HISTORY_MODE': START, 'QUERY_ORDER': 'answer_first'}
    cfg = dict(run=fingerprint(old/'identity.json'), switches=flags, budget=120)
    write_record(old/'policies.json', {START: cfg})
    settings = {m: dict(cfg, run=fingerprint(extra/'identity.json'), switches=dict(flags, VISUAL_HISTORY_MODE=m))
                for m in modes}
    write_record(extra/'policies.json', settings)
    assert extra_checks(old, extra, modes) == settings
    settings[modes[0]]['budget'] = 119
    write_record(extra/'policies.json', settings)
    with pytest.raises(ValueError, match='navigator'):
        extra_checks(old, extra, modes)
    candidate['runtime']['weights'] = {'model': 'unknown'}
    write_record(extra/'identity.json', candidate)
    with pytest.raises(ValueError, match='assets'):
        extra_checks(old, extra, modes)


def test_pilot_reference_must_repeat(tmp_path):
    old, extra = tmp_path/'a', tmp_path/'b'
    for directory in (old, extra):
        path = directory/START/'s/1/0000.jpg'
        path.parent.mkdir(parents=True)
        path.write_bytes(b'camera')
    query = dict(instruction='test', frames=[0], reply='STOP')
    event = dict(index=0, pose=(0., 0., 0.), action='done', info=dict(queries=[query]))
    row = dict(uid='s/1', arm=START, events=[event], task=dict(instruction='test'), stats={'success': True},
               distances=[2.], positions=[[0., 0., 0.]])
    assert identical(row, row, old, extra) == 1
    with pytest.raises(ValueError, match='decisions'):
        identical(row, dict(row, distances=[3.]), old, extra)
    path.write_bytes(b'different')
    with pytest.raises(ValueError, match='camera'):
        identical(row, row, old, extra)
