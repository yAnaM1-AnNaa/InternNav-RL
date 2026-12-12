import hashlib
import json

import pytest

from scripts.eval.build_review_index import DOCS, build, compact, comparisons, offline_checks
from scripts.eval.collect_vln_reports import interactive
from scripts.eval.export_rollouts import serialize


def navigation():
    def values(x):
        return dict(success=x, oracle_success=x, spl=x, ne_m=4.-x)

    def arm(successes, b):
        return dict(config=dict(model='/private/net', dataset='r2r'), policy='direct', statuses=dict(done=3),
                    successes=successes, pairs={}, macro=values((1+b)/2), by_scene=dict(a=values(1), b=values(b)))

    diff = dict(success=.25, oracle_success=.25, spl=.25, ne_m=-.25)
    return dict(reference='direct', scenes=2, scene_sizes=dict(a=1, b=2), episodes=3,
                bootstrap=dict(draws=1000), arms=dict(direct=arm(1, 0.), answer=arm(2, .5)),
                paired=dict(answer=dict(gained=1, lost=0, difference=diff, ci95={m: [-.5, .5] for m in diff})))


def test_index_rejects_unequal_scene_estimates_and_changed_deltas():
    source = navigation()
    report = interactive(source)
    row = compact(report, source)
    assert '/private' not in json.dumps(row)
    assert row['arms']['answer']['macro']['success'] == .75
    source['arms']['answer']['by_scene']['a']['success'] = 0.
    with pytest.raises(ValueError, match='macro average'):
        compact(report, source)
    report['paired']['answer']['success']['delta'] = 1/3
    with pytest.raises(ValueError, match='Incorrect paired'):
        compact(report)


def test_index_requires_matching_rollout_hash(tmp_path):
    d = navigation()
    spec = dict(reference='direct', arms=dict(direct='a', answer='b'), scenes=2, episodes=3)
    dest = tmp_path/'rescored/trial.json'
    dest.parent.mkdir()
    dest.write_text(json.dumps(d), encoding='utf8')
    plan = dict(rollouts=dict(trial=spec))
    scores = dict(interactive=dict(trial=interactive(d)), source_sha256={
        'round3/rescored/trial.json': hashlib.sha256(dest.read_bytes()).hexdigest()})
    groups = comparisons(plan, scores, tmp_path)
    assert groups['trial']['ref'] == 'direct'
    dest.write_bytes(b'{}')
    with pytest.raises(ValueError, match='Checksum mismatch'):
        comparisons(plan, scores, tmp_path)


def test_compact_review_works_without_private_assets(tmp_path):
    report = DOCS/'recorded_results.json'
    build(tmp_path, DOCS/'report_sources.json', report, summary_only=True)
    html = (tmp_path/'index.html').read_text(encoding='utf8')
    assert '__REVIEW_DATA__' not in html and 'ce_order' in html
    assert '/root/autodl-' not in html
    data = offline_checks(json.loads(report.read_bytes()))
    assert sum(r['frames'] for r in data['motion']) == 9757
    assert sum(r['edits'] for r in data['motion']) == 9426
    assert sum(r['n'] for r in data['tasks']) == 640


def test_review_marks_only_the_first_recovery_step():
    detail = dict(moved_m=4., skipped=1, instruction='Turn right.', direction='turn_left')
    infos = [dict(recovery=detail, recovery_turn=True), dict(recovery_turn=True), {}]
    record = dict(stats={}, positions=[], distances=[], task=dict(yaw=0),
                  events=[dict(action='turn_left', info=v, pose=[0, 0, 0]) for v in infos])
    events = serialize(record, None, images=False)['events']
    assert events[0]['recovery'] == detail and not events[0]['invalid_outline']
    assert events[1]['turn'] and 'recovery' not in events[1] and 'turn' not in events[2]


def test_reuse_images_only_for_unchanged_control_records():
    from scripts.eval.export_rollouts import _share_unchanged_frames
    base = dict(arm='direct', task={'key': '1'}, positions=[[0, 0, 0]], events=[dict(index=0, rgb='0000.jpg')])
    fork = dict(base, arm='restart', config={'derived_from': 'direct'}, intervened=False, events=[dict(index=0)])
    previews = [{}, {}, {}]
    _share_unchanged_frames([fork, base, dict(fork, intervened=True)], previews)
    assert previews == [dict(shared_frames=1), {}, {}]
    with pytest.raises(ValueError, match='Cannot reuse'):
        _share_unchanged_frames([dict(fork, events=[]), base], [{}, {}])
