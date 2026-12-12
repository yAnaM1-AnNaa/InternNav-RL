import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from internnav.model.utils import direct_stepp
from internnav.model.utils.risk_calibration import CALIBRATION_ARMS, fusion_score, load_risk_calibration
from scripts.eval import iros_depth_audit
from scripts.eval.iros_depth_audit import (
    BEHIND_GROUND,
    INVALID,
    NEAR_GROUND,
    OCCLUDED,
    OUTSIDE,
    AuditTotals,
    DepthRoute,
    Evidence,
    MODES,
    _calibrate,
    _paired_scene_auc,
    depth_classes,
    evaluate,
    footprint_evidence,
    footprint_points,
    score_separation,
)
from scripts.eval.iros_risk_transfer import CameraStates, ego_ground_to_world, world_to_patch


def test_depth_classes_use_signed_residual_and_keep_invalid_and_outside_distinct():
    residual = np.array([np.nan, np.nan, -0.35, -0.2, 0, 0.2, 0.35])
    inside = np.array([False, True, True, True, True, True, True])
    np.testing.assert_equal(
        depth_classes(inside, residual, 0.2),
        [OUTSIDE, INVALID, OCCLUDED, NEAR_GROUND, NEAR_GROUND, NEAR_GROUND, BEHIND_GROUND],
    )
    assert (depth_classes(inside, residual, 0.35) == NEAR_GROUND).sum() == 5


def test_projection_keeps_current_invalid_depth_and_uses_newest_earlier_source_for_holes():
    timestamps = np.array([-2.1, -2.0, -1.0, 0.0, 1.0])
    centers = [[-4.0, 0, 1.65], [-3.0, 0, 1.65], [-2.0, 0, 1.65], [0.0, 0, 1.65], [-4.5, 0, 1.65]]
    projections = np.stack([world_to_patch(np.array(center), [1, 0, 0, 0]) for center in centers])
    plane = ego_ground_to_world(np.zeros(3), 0)
    states = CameraStates(timestamps, projections, np.repeat(plane[None], len(timestamps), axis=0))
    indices = np.arange(0, 10, 2)
    depth = np.zeros((10, 256, 256), dtype=np.float32)
    depth[2] = 0.1
    depth[4] = 0.2
    depth[6] = 1.0  # In-image but censored, so an older value cannot replace it.
    depth[8] = 0.45
    points = np.array([[0.0, 0], [2.5, 0], [-4.5, 0]])
    evidence = footprint_evidence(points, states, 3, depth, indices, seconds=2, scale=10, clip=1)
    np.testing.assert_equal(evidence.source, [2, 3, -1])
    assert evidence.residual_m[0] == pytest.approx(0.0, abs=1e-6)
    assert np.isnan(evidence.residual_m[1:]).all()
    expired = footprint_evidence(points, states, 3, depth, indices, seconds=0.99, scale=10, clip=1)
    np.testing.assert_equal(expired.source, [-1, 3, -1])


def test_footprint_point_and_teacher_patch_duplicates_are_removed():
    spec = SimpleNamespace(horizon_m=1.5, step_m=0.05, offsets=np.array([[0, 0], [0.05, 0]]))
    points, near, full, raw_count = footprint_points(np.array([[0, 0], [1.5, 0]]), spec)
    assert full and raw_count == 62 and len(points) == 32
    assert near[11]  # Also sampled by the footprint at the 0.5 m station.

    totals = AuditTotals([0.2])
    flags = np.zeros((1, 3, 2, 256), dtype=np.uint8)
    samples = Evidence(np.array([0, 0, 0, 0, 0]), np.array([1, 1, 2, 3, 3]), np.array([0.0, 0.0, -0.5, 0.0, -0.5]))
    for _ in range(2):
        totals.add_frame(flags, samples, 1, np.zeros(5, dtype=bool), True, 5, 0.75)
    teacher = np.zeros((2, 256))
    teacher[0, [1, 2, 3]] = [0.2, 0.8, 0.95]
    totals.add_route_patches(flags, teacher, np.ones_like(teacher, dtype=bool))
    table = totals.report(0.5)['tolerance_sensitivity_m']['0.2']
    assert table['current']['all_footprint']['class_counts']['outside_view'] == 10
    scores = table['current_plus_history']['stepp_separation']
    assert scores['ground_patches'] == scores['earlier_surface_patches'] == scores['mixed_patches_excluded'] == 1
    assert scores['earlier_surface_roc_auc'] == 1.0
    assert scores['earlier_surface_minus_ground_mean_stepp_cost'] == pytest.approx(0.6)
    assert score_separation(np.array([0.4]), np.array([0.4]), mixed=0, cutoff=0.5)['earlier_surface_roc_auc'] == 0.5


@pytest.fixture
def audit_sample(tmp_path):
    args = SimpleNamespace(
        routes=tmp_path / 'r3',
        shards=tmp_path / 'stepp',
        recordings=tmp_path / 'prefill',
        robot_root_height_m=0.97,
        history_seconds=2.0,
        radius_m=0.2,
        step_m=0.05,
        depth_scale=10.0,
        depth_clip=1.0,
        qualifying_fraction=0.75,
        high_cost_threshold=0.5,
        tolerances_m=[0.1, 0.35],
    )
    folder = args.routes / 'Room' / '12'
    folder.mkdir(parents=True)
    (args.shards / 'Room').mkdir(parents=True)
    args.recordings.mkdir()
    identity = dict(scene_id='Room', route_id='12', episode_id='42', archive_sha256='a' * 64)
    manifest = dict(identity, frames=4, eligible=True, capture_episode_id='42')
    (folder.parent / 'manifest.jsonl').write_text(json.dumps(manifest) + '\n', encoding='utf8')
    poses = np.zeros((4, 3))
    poses[[0, 3], 0] = [-2.2, -3]
    camera = np.column_stack((poses[:, :2], np.full(4, 1.65)))
    robot = np.column_stack((poses[:, :2], np.full(4, 0.97)))
    np.savez(
        folder / 'state.npz',
        poses=poses,
        camera_position=camera,
        camera_orientation=np.repeat([[1, 0, 0, 0]], 4, axis=0),
        robot_position=robot,
        timestamps=np.array([0, 0.5, 1.0, 1.5]),
    )
    depth = np.full((4, 256, 256), 0.25, dtype=np.float16)
    depth[2:] = 1.0
    np.save(folder / 'depth.npy', depth, allow_pickle=False)
    scores = np.broadcast_to(np.linspace(0, 1, 16)[None, :, None], (3, 16, 16))
    # Depth audit reads paired costs and frame provenance without reading student tokens.
    np.savez(
        args.shards / 'Room/12.npz',
        indices=[0, 2, 3],
        costs=scores,
        valid=np.ones_like(scores, dtype=bool),
        scenes=['Room'] * 3,
        provenance=json.dumps(dict(identity, route_frames=4)),
    )
    deltas = np.zeros((3, 32, 32, 3))
    deltas[..., 0] = 0.25
    np.savez(
        args.recordings / 'Room_12.npz',
        scene_id='Room',
        route_id='12',
        poses=poses[:3],
        expert_poses=poses,
        deltas=deltas,
        indices=[0, 1, 2],
        replies=['STOP.', '22 32', '22 32'],
    )
    (args.recordings / 'Room_12.json').write_text(json.dumps(dict(identity, frames=4, recorded=3)), encoding='utf8')
    return args, folder, manifest


def test_end_to_end_rgbd_join_and_threshold_report(audit_sample):
    args, folder, manifest = audit_sample

    report = evaluate(args)
    assert 'paired_scene_auc' not in report
    assert 'calibrated_risk' not in report
    assert report['join']['matched_frames'] == 1
    assert report['join']['by_route'][0]['stop_frames_in_intersection'] == 1
    assert report['overall'] == report['scenes']['Room']
    strict, loose = (report['overall']['tolerance_sensitivity_m'][key] for key in ('0.1', '0.35'))
    assert strict['current']['all_footprint']['geometric_in_image_fraction'] < 0.1
    assert strict['current_plus_history']['all_footprint']['geometric_in_image_fraction'] == 1
    assert strict['new_history_only']['all_footprint']['class_counts']['earlier_surface'] > 0
    assert strict['new_history_only']['all_footprint']['class_counts']['farther_surface'] > 0
    assert strict['new_history_only']['all_footprint']['depth_ground_support_fraction'] < (
        loose['new_history_only']['all_footprint']['depth_ground_support_fraction']
    )
    scores = strict['new_history_only']['stepp_separation']
    assert scores['earlier_surface_patches'] > 0 and scores['mixed_patches_excluded'] > 0
    assert scores['ground_patches'] == 0 and scores['earlier_surface_roc_auc'] is None
    json.dumps(report, allow_nan=False)

    manifest['archive_sha256'] = 'b' * 64
    (folder.parent / 'manifest.jsonl').write_text(json.dumps(manifest) + '\n', encoding='utf8')
    with pytest.raises(ValueError, match='manifest and DiT/STEPP identity mismatch'):
        evaluate(args)


def test_models_share_unambiguous_patch_counts_and_use_their_own_thresholds():
    totals = AuditTotals([0.2], {'student': 0.75, 'direct_stepp': 0.25})
    flags = np.array([[[[1, 2, 3, 1, 2]]] * len(MODES)], dtype=np.uint8)
    teacher = np.array([[0.1, 0.6, 0.95, 0.55, np.nan]])
    student = np.array([[0.7, 0.8, 0.99, 0.6, np.nan]])
    direct = np.array([[0.4, 0.2, 0.1, 0.3, np.nan]])
    totals.add_route_patches(flags, teacher, np.isfinite(teacher), {'student': student, 'direct_stepp': direct})
    report = totals.report(0.8)['tolerance_sensitivity_m']['0.2']['current']
    models = report['risk_model_separation']
    assert report['stepp_separation']['earlier_surface_fraction_at_or_above_high_cost'] == 0.0
    for name, cutoff, auc, ground_rate, occluded_rate, ground_mean, occluded_mean in (
        ('teacher', 0.5, 1.0, 0.5, 1.0, 0.325, 0.6),
        ('student', 0.75, 1.0, 0.0, 1.0, 0.65, 0.8),
        ('direct_stepp', 0.25, 0.0, 1.0, 0.0, 0.35, 0.2),
    ):
        row = models[name]
        assert row['ground_patches'] == 2
        assert row['earlier_surface_patches'] == row['mixed_patches_excluded'] == 1
        assert row['high_cost_threshold'] == cutoff
        assert row['earlier_surface_roc_auc'] == auc
        assert row['ground_fraction_at_or_above_high_cost'] == ground_rate
        assert row['earlier_surface_fraction_at_or_above_high_cost'] == occluded_rate
        assert row['ground_mean_stepp_cost'] == pytest.approx(ground_mean)
        assert row['earlier_surface_mean_stepp_cost'] == pytest.approx(occluded_mean)


def test_paired_auc_uses_scene_estimates_and_preserves_missing_support():
    names = ('teacher', 'student', 'direct_stepp')

    def scene_report(aucs):
        risks = {name: {'earlier_surface_roc_auc': auc} for name, auc in zip(names, aucs, strict=True)}
        return {'tolerance_sensitivity_m': {'0.2': {mode: {'risk_model_separation': risks} for mode in MODES}}}

    scenes = {
        'A': scene_report([0.8, 0.9, 0.75]),
        'B': scene_report([0.4, 0.2, 0.3]),
        'C': scene_report([None, None, None]),
    }
    table = _paired_scene_auc(scenes, [0.2], names)['tolerance_sensitivity_m']['0.2']['current']
    assert table['earlier_surface_auc_by_scene']['C'] == dict.fromkeys(names)
    pair = table['comparisons']['student_minus_teacher']
    assert pair['paired_scenes'] == 2
    assert pair['baseline_macro_auc'] == pytest.approx(0.6)
    assert pair['variant_macro_auc'] == pytest.approx(0.55)
    assert pair['mean_paired_auc_difference'] == pytest.approx(-0.05)
    assert pair['paired_auc_difference_by_scene'] == pytest.approx({'A': 0.1, 'B': -0.2})
    assert pair['ci95'] == pytest.approx([-0.2, 0.1])
    assert table['comparisons']['direct_stepp_minus_student']['paired_scenes'] == 2


def test_model_join_projects_once_and_scores_unique_historical_source(audit_sample, monkeypatch):
    args, _, _ = audit_sample
    args.head = args.shards / 'student.pt'
    args.direct_stepp = args.shards / 'all_data.pth'
    args.direct_threshold = 0.65
    shard_path = args.shards / 'Room/12.npz'
    with np.load(shard_path, allow_pickle=False) as archive:
        shard = dict(archive)
    tokens = np.zeros((3, 16, 16, 384), dtype=np.float32)
    tokens[..., 0] = shard['costs']
    tokens[..., 1] = np.arange(3)[:, None, None]
    np.savez(shard_path, tokens=tokens, **shard)

    projected = []
    project = iros_depth_audit.footprint_evidence

    def counted_project(points, states, current, *args, **kwargs):
        projected.append(current)
        return project(points, states, current, *args, **kwargs)

    def scorer(name, inverted=False):
        def predict(features):
            assert features.shape[1:] == (256, 384)
            assert torch.is_inference_mode_enabled()
            scored[name].extend(features[:, 0, 1].tolist())
            return 1 - features[..., :1] if inverted else features[..., :1]

        return predict

    def load_head(path, device):
        assert (path, device) == (args.head, 'cpu')
        return scorer('student'), 0.6

    def load_direct(path, device):
        assert (path, device) == (args.direct_stepp, 'cpu')
        return scorer('direct_stepp', inverted=True)

    scored = {'student': [], 'direct_stepp': []}
    monkeypatch.setattr(iros_depth_audit, 'footprint_evidence', counted_project)
    monkeypatch.setattr(iros_depth_audit, '_load_patch_head', load_head)
    monkeypatch.setattr(direct_stepp, 'load_direct_stepp', load_direct)
    report = evaluate(args)
    assert projected == [1]
    assert scored == {'student': [0.0], 'direct_stepp': [0.0]}
    assert report['settings']['risk_model_thresholds'] == {'teacher': 0.5, 'student': 0.6, 'direct_stepp': 0.65}
    table = report['scenes']['Room']['tolerance_sensitivity_m']['0.1']['new_history_only']
    models = table['risk_model_separation']
    assert models['teacher']['earlier_surface_mean_stepp_cost'] == pytest.approx(
        models['student']['earlier_surface_mean_stepp_cost']
    )
    assert models['direct_stepp']['earlier_surface_mean_stepp_cost'] == pytest.approx(
        1 - models['teacher']['earlier_surface_mean_stepp_cost']
    )
    assert all(model['ground_patches'] == 0 for model in models.values())
    json.dumps(report, allow_nan=False)


def test_calibration_uses_inclusive_tail_ranks_and_strict_tie_safe_cutoffs():
    scores = fusion_score([0.2, 0.3, 1], [0.3, 0.2, 1], [0.1, 0.2, 0.2, 0.9], [0.1, 0.3, 0.6, 0.9])
    np.testing.assert_allclose(scores, 1 - np.sqrt(np.array([0.8 * 0.8, 0.4 * 0.8, 0.2 * 0.2])))

    teacher = np.linspace(0, 1, 100)
    student = np.r_[teacher[:90], np.ones(10)]
    direct = np.r_[teacher[:90], np.full(10, 0.9)]
    rows = np.column_stack((teacher, student, direct))
    artifact = _calibrate(rows, {'Dev'}, {'student': 'a' * 64, 'direct_stepp': 'b' * 64})
    assert artifact['decision_operator'] == '>'
    assert artifact['thresholds']['teacher'] == teacher[94]
    assert artifact['thresholds']['student'] == 1.0
    assert artifact['development_ground_false_block_rate']['teacher'] == 0.05
    assert artifact['development_ground_false_block_rate']['student'] == 0.0
    assert artifact['development_ground_false_block_rate']['direct_stepp'] == 0.0
    assert max(artifact['development_ground_false_block_rate'].values()) <= 0.05
    assert not any(_calibrate(rows[:19], {'Dev'}, {})['development_ground_false_block_rate'].values())


def test_frozen_calibration_applies_to_unseen_scenes_and_rejects_leakage(tmp_path, monkeypatch):
    head, direct = (tmp_path / name for name in ('head.pt', 'all_data.pth'))
    head.write_bytes(b'frozen student')
    direct.write_bytes(b'frozen direct')
    args = SimpleNamespace(
        routes=tmp_path, shards=tmp_path / 'dev', recordings=tmp_path, head=head, direct_stepp=direct,
        write_calibration=tmp_path / 'calibration.json', calibration=None, tolerances_m=[0.1],
        robot_root_height_m=0.97, history_seconds=2.0, radius_m=0.2, step_m=0.05, depth_scale=10.0, depth_clip=1.0,
        qualifying_fraction=0.75, high_cost_threshold=0.5,
    )

    def inputs(root, scene, ground):
        path = root / scene / '12.npz'
        path.parent.mkdir(parents=True)
        costs = np.r_[ground, np.full(10, 0.98), np.zeros(206)].astype(np.float32)
        tokens = np.zeros((3, 256, 384), dtype=np.float32)
        tokens[0, :, 0] = costs
        tokens[0, :, 1] = costs * 0.9
        np.savez(path, tokens=tokens, costs=np.tile(costs, (3, 1)))

    def read_route(path, args, manifests):
        with np.load(path, allow_pickle=False) as shard:
            costs = shard['costs']
        scene = path.parent.name
        record = dict(scene_id=scene, route_id='12', status='matched', matched_frames=2)
        route = DepthRoute(None, costs, np.ones_like(costs, dtype=bool), np.arange(3), None,
                           np.array([1, 2]), np.zeros((2, 1, 1, 3)))
        return record, route

    def evidence(*args, **kwargs):
        return Evidence(np.zeros(50, dtype=int), np.arange(50), np.r_[np.zeros(40), np.full(10, -0.5)])

    loaded = []

    def models(args):
        loaded.append(args.shards)
        return {'student': (lambda tokens: tokens[..., :1], 0.6),
                'direct_stepp': (lambda tokens: tokens[..., 1:2], 0.7)}

    monkeypatch.setattr(iros_depth_audit, '_route_input', read_route)
    monkeypatch.setattr(iros_depth_audit, 'footprint_points',
                        lambda *args: (np.zeros((50, 2)), np.zeros(50, dtype=bool), True, 50))
    monkeypatch.setattr(iros_depth_audit, 'footprint_evidence', evidence)
    monkeypatch.setattr(iros_depth_audit, '_load_risk_models', models)
    dev_root = args.shards
    inputs(dev_root, 'Development', np.linspace(0.10, 0.55, 40))
    dev_report = evaluate(args)['calibrated_risk']
    artifact_path = args.write_calibration
    artifact = load_risk_calibration(artifact_path)
    artifact_bytes = artifact_path.read_bytes()
    assert args.tolerances_m == [0.1]
    assert artifact['stratum'] == {'mode': 'current_plus_history', 'tolerance_m': 0.2}
    assert artifact['development_scenes'] == ['Development']
    # Both queries use the same source view. It contributes 40 ground patches, not 80.
    assert artifact['development_ground_patches'] == dev_report['overall']['ground_patches'] == 40
    assert all(value <= 0.05 for value in artifact['development_ground_false_block_rate'].values())

    args.shards = tmp_path / 'test'
    inputs(args.shards, 'IndependentA', np.full(40, 0.90))
    inputs(args.shards, 'IndependentB', np.linspace(0.20, 0.95, 40))
    args.write_calibration = None
    args.calibration = artifact_path
    report = evaluate(args)['calibrated_risk']
    assert report['mode'] == 'apply_frozen'
    assert set(report['scenes']) == {'IndependentA', 'IndependentB'}
    assert artifact_path.read_bytes() == artifact_bytes
    assert report['overall']['ground_patches'] == 80
    for name in CALIBRATION_ARMS:
        row = report['overall']['risk_models'][name]
        assert row['threshold'] == artifact['thresholds'][name]
        assert row['ground_false_block_rate'] > 0.05
        assert row['earlier_surface_detection_rate'] == 1.0
        assert row['roc_curve']['false_positive_rate'][0] == 0.0
        assert row['roc_curve']['true_positive_rate'][-1] == 1.0
    comparisons = report['paired_scene_differences']['earlier_surface_roc_auc']
    assert comparisons['fused_minus_student']['paired_scenes'] == 2
    json.dumps(report, allow_nan=False)

    test_root = args.shards
    args.shards = dev_root
    with pytest.raises(ValueError, match='scenes overlap'):
        evaluate(args)
    assert loaded == [dev_root, test_root]
    args.shards = test_root
    head.write_bytes(b'changed student')
    with pytest.raises(ValueError, match='SHA-256 mismatch for student'):
        evaluate(args)
    assert loaded == [dev_root, test_root]

    args.calibration = None
    args.write_calibration = artifact_path
    args.shards = tmp_path / 'misplaced'
    inputs(args.shards, 'cV4RVeZvu5T', np.zeros(40))
    with pytest.raises(ValueError, match='Only development scenes'):
        evaluate(args)
