import pytest

from scripts.eval.crossed_streams import CASES, CONTRASTS, METRICS, estimate


def synthetic(groups):
    return {k: [dict(scene_id=scene, duration_s=7., reference_duration_s=10.,
                     metrics=dict.fromkeys(METRICS, baseline+effect)) for scene, baseline in groups]
            for k, effect in zip(CASES, [0., 2., 4., 7., 6., 5., 5.], strict=True)}


def test_paired_factor_effects_include_interaction_and_do_not_duplicate_scenes():
    data = {'forward': synthetic([('a', 1.), ('a', 1.), ('b', 3.)]),
            'reverse': synthetic([('a', 2.), ('a', 2.), ('b', 4.)])}
    for key, target in (('memory_main', 2.5), ('preserve_main', 4.5), ('interaction', 1.)):
        y = estimate(data, CONTRASTS[key], draws=100)[METRICS[0]]
        assert y['mean'] == pytest.approx(target)
        assert y['ci95'] == pytest.approx([target, target])
        assert y['scenes'] == 2 and y['episodes'] == 3
    mean = estimate(data, {'answer': 1.}, draws=100)[METRICS[0]]
    assert mean['mean'] == pytest.approx(2.5)
    data['reverse']['motion'][2]['metrics'][METRICS[0]] = None
    diff = estimate(data, CONTRASTS['motion_minus_center'], draws=100)[METRICS[0]]
    assert diff['scenes'] == 1 and diff['episodes'] == 2 and diff['ci95'] is None
    data['forward']['block'][2]['scene_id'] = 'x'
    with pytest.raises(ValueError, match='conflicting scenes'):
        estimate(data, CONTRASTS['preserve_bounded'])
