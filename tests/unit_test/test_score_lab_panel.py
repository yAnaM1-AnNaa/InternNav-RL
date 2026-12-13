from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.eval.interactive_vln import score
from scripts.eval.paired_conditions import matched_estimates
from scripts.eval.run_lab_panel import MODES, NATIVE, PIN
from scripts.eval.run_route_panel import FEATURES
from scripts.eval.score_lab_panel import (CUSTOM_SOURCE, FIELDS, NATIVE_CODE, NATIVE_SOURCE,
                                          check_identity, paired_reports, values)


def test_check_native_and_custom_provenance():
    mode = 'extended'
    base = dict(manifest='M', panel='P', model='N')
    primary = dict(source=CUSTOM_SOURCE, weights={'model': 'abc'}, navmeshes={'a': 'b'},
                   scenes={'a': 'c'}, versions=dict(torch='2', transformers='4', gpu='5090'))
    runtime = dict(primary, source=NATIVE_SOURCE, native_code=NATIVE_CODE, versions=dict(torch='2', transformers='4'))
    info = dict(runtime=runtime, native=NATIVE, pin=PIN, mode=mode, settings=MODES[mode],
                manifest='M', panel='P', seed=42)
    params = dict(base, protocol=2, dataset='r2r', seed=42, run='H', keep_near=False, down_limit=3,
                  switches=dict(FEATURES, VISUAL_HISTORY_MODE='bounded'), **MODES[mode])
    check_identity(info, params, mode, primary, base, 'H')
    for k, wrong in {'weights': {}, 'navmeshes': {}, 'scenes': {}, 'versions': {}, 'source': CUSTOM_SOURCE,
                     'native_code': {}}.items():
        with pytest.raises(ValueError):
            check_identity(dict(info, runtime={**runtime, k: wrong}), params, mode, primary, base, 'H')
    for k, wrong in {'budget': 120, 'model': 'Z', 'switches': FEATURES, 'panel': 'X', 'run': 'F'}.items():
        with pytest.raises(ValueError):
            check_identity(info, {**params, k: wrong}, mode, primary, base, 'H')


def test_scene_weighting_paired_route_agreement_and_denominators():
    rows = []
    for i, (scene, x, y) in enumerate([('a', 1, 0), ('a', 1, 0), ('b', 0, 1)]):
        for p in range(1, 4):
            rows.append(dict(uid=f'{i}/{p}', scene=scene, route=i, part=p,
                             scores={'X': {'success': x}, 'Y': {'success': y}}))

    def run(items):
        return matched_estimates(items, 'X', 'Y', ('success',), multiplicity=3, draws=500)

    result = run(rows)
    assert result == run(rows[::-1])
    assert result['arms']['X']['macro']['success'] == .5
    assert result['arms']['X']['micro']['success'] == 2/3
    assert result['arms']['Y']['successes_per_route'] == {'0': 2, '3': 1}
    assert result['paired']['ci95']['success'] == [-1., 1.]
    assert result['paired']['leave_one_out_success'] == {'a': 1., 'b': -1.}
    assert (result['paired']['gained'], result['paired']['lost']) == (3, 6)
    for invalid in [rows[:-1], rows+[rows[0]], rows[:-1]+[dict(rows[-1], part=1)]]:
        with pytest.raises(ValueError):
            run(invalid)
    for invalid in [-1, 2, float('nan'), float('inf')]:
        damaged = deepcopy(rows)
        damaged[1]['scores']['X']['success'] = invalid
        with pytest.raises(ValueError):
            run(damaged)


@pytest.mark.parametrize('n,early,late', [(120, 1, 0), (121, 0, 1)])
def test_camera_tilts_separate_and_late_stop_counted_once(n, early, late):
    events = [dict(info={}) for _ in range(n)]
    stats = dict(score([6., 0.], 6., 'done', 3.), moves=n-1, status='done', blocked_moves=0, forward_moves=24)
    row = dict(elapsed_s=10., events=events, stats=stats)
    reference = SimpleNamespace(score=lambda data: dict(ndtw=1., sdtw=1.))
    direct = values(row, reference)
    assert 'camera' not in direct
    row['native'] = dict(camera=12, steps=n, stopped=True, over=True, distance_to_goal=0., success=1., spl=1.)
    q = values(row, reference)
    assert (q['by120'], q['after120'], q['beyond120']) == (early, late, late)
    assert q['env_steps'] == n+12 and q['decisions'] == n
    assert set(FIELDS) <= q.keys()
    samples = [dict(uid='A', scene='s', route='R', part=1, scores=dict(bounded=direct, matched=q, extended=q))]
    three = paired_reports(samples, ['matched', 'extended'], 1, draws=10)
    assert len(three) == 3
    assert 'camera' not in three['bounded_to_matched']['paired']['difference']
    assert three['matched_to_extended']['paired']['difference']['camera'] == 0.
