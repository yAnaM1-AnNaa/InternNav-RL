import pytest

from scripts.eval.collect_vln_reports import interactive, timing


def test_interactive_rejects_denominator_and_pairing_errors():
    def score(successes):
        return dict(successes=successes, statuses=dict(done=2, timeout=1), pairs={}, macro={},
                    policy='direct', config=dict(model='/private/path', seed=42))

    metrics = dict(success=.25, ne_m=1., oracle_success=0., spl=0.)
    other = dict(gained=1, lost=0, difference=metrics, ci95={k: [0, 1] for k in metrics})
    data = dict(episodes=3, scenes=2, scene_sizes=dict(a=1, b=2), reference='first',
                arms=dict(first=score(1), second=score(2)), paired=dict(second=other))
    result = interactive(data)
    assert result['scores']['first']['config'] == dict(seed=42)
    # An unweighted scene mean can differ from the raw gain divided by N.
    assert result['paired']['second']['success']['delta'] == .25
    for changes in (dict(episodes=4), dict(scenes=1), dict(reference='missing'), dict(paired={}),
                    dict(paired=dict(second=dict(other, gained=0))),
                    dict(arms=dict(first=score(2), second=score(3)))):
        with pytest.raises(ValueError):
            interactive({**data, **changes})


def test_extract_timing_from_paired_groups():
    row = dict.fromkeys(('s1_hz', 'distinct_trajectory_rgb_output_hz', 'distinct_s2_source_rgb_output_hz',
                         's2_replacement_hz', 'sensor_plan_age_ms_p95', 'sensor_coverage_750ms',
                         'trajectory_coverage_750ms'), dict(mean=2.))
    series = dict(matched_scene_macro=row)
    comparison = dict(baseline='a', variant='b', metrics={k: dict(delta=0.) for k in row})
    summary = timing(dict(groups=dict(a=series, b=series), paired_comparisons=[comparison],
                          matched_episode_ids=['1', '2'], warmup_per_input=1))
    assert summary['matched'] == 2
    assert summary['groups']['a']['s2_replacement_hz'] == 2.
    assert summary['comparisons']['b_minus_a']['sensor_plan_age_ms_p95'] == dict(delta=0.)
