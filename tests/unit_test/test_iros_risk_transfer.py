import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from internnav.model.utils.trajectory_selection import PatchHead, TrajectorySelector, _Risk
from scripts.eval.iros_risk_transfer import (
    CAMERAS,
    COMPENSATED,
    MEASURED,
    Camera,
    CameraStates,
    Projection,
    _frame,
    ego_ground_to_world,
    evaluate,
    ground_to_patch,
    paired_costs,
    world_to_patch,
)


def _pixel(matrix, x, y):
    u, v, depth = matrix @ np.array([x, y, 1.0])
    assert depth > 0
    return np.array([u, v]) / depth


def test_projection_axes_and_camera_offset():
    camera = Camera(90, 20, 1)
    pose = np.array([2.0, 4.0, np.pi / 2])
    xyz = np.array([2.0, 4.25, 9.0])
    matrix = ground_to_patch(pose, xyz, np.pi / 2, camera)
    optical_axis = 0.25 + 1 / np.tan(np.deg2rad(20))
    assert _pixel(matrix, optical_axis, 0) == pytest.approx([8, 8])
    assert _pixel(matrix, optical_axis, 0.1)[0] < 8
    assert _pixel(matrix, optical_axis, -0.1)[0] > 8
    assert _pixel(matrix, 1.0, 0)[1] > 8
    assert matrix == pytest.approx(ground_to_patch(pose, xyz + [0, 0, 100], np.pi / 2, camera))


def test_measured_quaternion_projection_matches_yaw_and_pitch_and_uses_roll():
    pose = np.array([2.0, 4.0, np.pi / 3])
    camera = np.array([2.1, 4.25, 3.0])
    yaw, pitch = np.pi / 2, np.deg2rad(20)
    cy, sy, cp, sp = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(pitch / 2), np.sin(pitch / 2)
    quat = np.array([cy * cp, -sy * sp, cy * sp, sy * cp])
    matrix = world_to_patch(camera, quat) @ ego_ground_to_world(pose, 1.35)
    assert matrix == pytest.approx(ground_to_patch(pose, camera, yaw, Camera(90, 20)))
    assert world_to_patch(camera, quat) == pytest.approx(world_to_patch(camera, -quat))
    half = np.sqrt(0.5)
    rolled = world_to_patch(np.zeros(3), [half, half, 0, 0]) @ ego_ground_to_world(np.zeros(3), 0)
    assert _pixel(rolled, 2.0, 0.5) == pytest.approx([8, 10])


def test_history_respects_time_window_prefers_current_and_uses_latest_visible_source():
    timestamps = np.array([0.0, 2.8, 3.5, 4.0, 5.0])
    centers = np.array([[-3.0, 0, 1.65], [-2.2, 0, 1.65], [-2.0, 0, 1.65], [0.0, 0, 1.65], [-3.5, 0, 1.65]])
    projections = np.stack([world_to_patch(camera, [1, 0, 0, 0]) for camera in centers])
    ground = ego_ground_to_world(np.zeros(3), 0)
    states = CameraStates(timestamps, projections, np.repeat(ground[None], len(timestamps), axis=0))
    student = np.stack([np.full((16, 16), value) for value in np.linspace(0.1, 0.9, 5)])
    teacher = student.copy()
    valid = np.ones_like(teacher, dtype=bool)
    valid[2] = False
    path = np.column_stack((np.linspace(0.0, 2.0, 21), np.zeros(21)))
    for lookback, source_near in ((0.0, -1), (0.49, -1), (0.5, 0), (2.0, 1)):
        window = states.window(3, lookback, student, teacher, valid)
        risk = _Risk(window.projection[-1], 0.7, np.zeros((1, 2)), 2.0, 0.05, 0.25, 2.0, 1.0)
        view = window.project(path[None], risk)[0]
        assert view.source[0, 0] == source_near
        assert window.student[-1, 0, 0] == pytest.approx(0.7)
        assert view.source[-1, 0] == len(window.student) - 1
        if source_near >= 0:
            # Invalid teacher telemetry cannot force the student to use a different view.
            assert not window.valid[view.source[0, 0], view.rows[0, 0], view.columns[0, 0]]
            assert view.from_history[0, 0]


def test_zero_coverage_rejects_both_policies():
    selector = TrajectorySelector()
    xyz = np.array([0.0, 0.0, 1.65])
    risk = _Risk(
        ground_to_patch(np.zeros(3), xyz, 0, CAMERAS['center']),
        0.7,
        np.array([[0.0, 0.0], [0.2, 0.0]]),
        1.5,
        0.05,
        0.25,
        2.0,
        1.0,
    )
    path = np.column_stack((np.linspace(0.0, -1.6, 17), np.zeros(17)))
    grid = np.zeros((16, 16))
    result = _frame(selector, risk, path[None], grid, grid, np.ones_like(grid, dtype=bool), 0.2, 0.2)
    assert result['default_mean']['coverage']['visible'] == 0
    assert result['default_mean']['coverage']['near_fully_blind']
    assert result['candidates'][0]['reaches_full_horizon']
    assert not result['candidates'][0]['whole_horizon_qualified']
    for method in ('selector_gate', 'visible_rerank'):
        assert result[method]['rejection'] == 'insufficient_projection_coverage'
        assert result[method]['pair'] is None


def test_partial_visibility_can_support_reranking_without_qualifying_for_gate():
    selector = TrajectorySelector()
    xyz = np.array([0.0, 0.0, 1.65])
    risk = _Risk(
        ground_to_patch(np.zeros(3), xyz, 0, CAMERAS['center']),
        0.7,
        np.array([[0.0, 0.0], [0.2, 0.0]]),
        1.5,
        0.05,
        0.25,
        2.0,
        1.0,
    )
    path = np.column_stack((np.linspace(0.0, 1.6, 17), np.zeros(17)))
    grid = np.full((16, 16), 0.3)
    result = _frame(selector, risk, path[None], grid, grid, np.ones_like(grid, dtype=bool), 0.2, 0.2)
    assert result['selector_gate']['rejection'] == 'insufficient_projection_coverage'
    assert result['visible_rerank']['rejection'] is None
    assert result['visible_rerank']['pair']['reason'] is None
    assert result['visible_rerank']['pair']['selected_mean'] == result['visible_rerank']['pair']['default_mean']


def test_common_teacher_coverage_and_cost_delta():
    baseline = Projection(
        rows=np.array([[3, 3], [4, 4]]),
        columns=np.array([[3, 3], [4, 4]]),
        visible=np.array([[False, True], [True, True]]),
        active=np.ones(2),
        near=np.zeros((2, 1), dtype=bool),
        full_length=True,
    )
    selected = replace(baseline, columns=np.array([[5, 5], [5, 6]]), visible=np.array([[True, True], [True, True]]))
    teacher = np.zeros((16, 16))
    teacher[3, 3], teacher[4, 4], teacher[3, 5], teacher[4, 5], teacher[4, 6] = 0.9, 0.8, 0.7, 0.3, 0.5
    valid = np.ones_like(teacher, dtype=bool)
    valid[4, 6] = False
    costs = paired_costs(baseline, selected, teacher, valid, 0.5)
    assert costs['shared_fraction'] == 0.5
    assert costs['selected_mean'] - costs['default_mean'] == pytest.approx(-0.35)
    assert costs['selected_peak'] - costs['default_peak'] == pytest.approx(-0.2)
    assert paired_costs(baseline, selected, teacher, valid, 0.51)['reason'] == 'insufficient_common_teacher_coverage'
    assert paired_costs(baseline, replace(selected, full_length=False), teacher, valid, 0.2)['reason'] == (
        'path_shorter_than_horizon'
    )


def test_end_to_end_join_uses_only_matching_nonstop_frame(tmp_path):
    args = SimpleNamespace(
        routes=tmp_path / 'data',
        shards=tmp_path / 'test',
        recordings=tmp_path / 'prefill',
        head=tmp_path / 'head.pt',
        device='cpu',
        radius_m=0.2,
        step_m=0.05,
        max_unknown_fraction=0.25,
        rank_min_coverage=0.2,
        pair_min_coverage=0.2,
    )
    route_folder = args.routes / 'Room' / '25'
    route_folder.mkdir(parents=True)
    args.recordings.mkdir()
    (args.shards / 'Room').mkdir(parents=True)
    scene_route = dict(scene_id='Room', route_id='25', episode_id='50', archive_sha256='a' * 64)
    n = 7
    poses = np.zeros((n, 3))
    camera_position = np.repeat([[0.0, 0.0, 1.65]], n, axis=0)
    np.savez(route_folder / 'state.npz', poses=poses, camera_position=camera_position, camera_yaw=np.zeros(n))
    np.savez(
        args.shards / 'Room' / '25.npz',
        tokens=np.zeros((2, 256, 384), dtype=np.float32),
        costs=np.full((2, 16, 16), 0.2),
        scenes=['Room', 'Room'],
        indices=[0, 5],
        provenance=json.dumps(dict(scene_route, route_frames=n)),
    )
    delta = np.zeros((3, 32, 32, 3))
    delta[..., 0] = -0.25
    np.savez(
        args.recordings / 'Room_25.npz',
        scene_id='Room',
        route_id='25',
        deltas=delta,
        poses=poses[[0, 1, 5]],
        expert_poses=poses,
        indices=[0, 1, 5],
        replies=['STOP.', '22 33', '22 33'],
    )
    sidecar = args.recordings / 'Room_25.json'
    sidecar.write_text(json.dumps(dict(scene_route, frames=n, recorded=3)), encoding='utf8')
    head = PatchHead(2)
    torch.save(
        dict(
            model='PatchHead', grid=(16, 16), token_dim=384, hidden_dim=2, threshold=0.6, state_dict=head.state_dict()
        ),
        args.head,
    )

    report = evaluate(args)
    assert report['join']['matched_frames'] == 1
    assert report['join']['by_route'][0]['stop_frames_in_intersection'] == 1
    assert set(report['hypotheses']) == set(CAMERAS)
    for hypothesis in report['hypotheses'].values():
        gate = hypothesis['overall']['selector_gate']
        assert gate['rejection_rate'] == 1
        assert gate['paired_teacher_frames'] == 0
        assert gate['teacher_mean_paired']['selected_minus_default'] is None
        assert hypothesis['scenes']['Room']['candidates']['whole_horizon_qualified_frame_rate'] == 0

    sidecar.write_text(
        json.dumps(dict(scene_route, frames=n, recorded=3) | {'archive_sha256': 'b' * 64}), encoding='utf8'
    )
    with pytest.raises(ValueError, match='identity mismatch'):
        evaluate(args)

    args.measured_camera = True
    args.robot_root_height_m = 0.97
    args.history_seconds = 2.0
    poses[[0, 6], 0] = [-2, -3]
    camera_position[:, 0] = poses[:, 0]
    robot_position = np.column_stack((poses[:, :2], np.full(n, 0.97)))
    state_path = route_folder / 'state.npz'
    state = dict(
        poses=poses,
        camera_position=camera_position,
        camera_yaw=np.zeros(n),
        timestamps=np.arange(n) / 4.0,
        robot_position=robot_position,
        camera_orientation=np.repeat([[1, 0, 0, 0]], n, axis=0),
    )
    np.savez(state_path, **state)
    np.savez(
        args.shards / 'Room' / '25.npz',
        tokens=np.zeros((3, 256, 384), dtype=np.float32),
        costs=np.stack([np.full((16, 16), c) for c in (0.2, 0.4, 0.95)]),
        scenes=['Room'] * 3,
        indices=[0, 5, 6],
        provenance=json.dumps(dict(scene_route, route_frames=n)),
    )
    delta[..., 0] = 0.25
    np.savez(
        args.recordings / 'Room_25.npz',
        scene_id='Room',
        route_id='25',
        deltas=delta,
        poses=poses[[0, 1, 5]],
        expert_poses=poses,
        indices=[0, 1, 5],
        replies=['STOP.', '22 33', '22 33'],
    )
    sidecar.write_text(json.dumps(dict(scene_route, frames=n, recorded=3)), encoding='utf8')
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.zero_()
    torch.save(
        dict(
            model='PatchHead', grid=(16, 16), token_dim=384, hidden_dim=2, threshold=0.6, state_dict=head.state_dict()
        ),
        args.head,
    )
    measured = evaluate(args)
    current = measured['hypotheses'][MEASURED]['overall']
    compensated = measured['hypotheses'][COMPENSATED]['overall']
    assert measured['join']['matched_frames'] == 1
    assert current['default_mean']['visible_fraction'] < 0.1
    assert current['selector_gate']['rejection_rate'] == 1
    assert compensated['default_mean']['visible_fraction'] == 1
    assert compensated['selector_gate']['return_rate'] == 1
    assert compensated['default_mean']['student_vs_teacher']['recovered']['mae'] == pytest.approx(0.3)
    assert measured['history_compensation']['overall']['newly_qualified_candidate_paths'] == 32
    assert measured['history_compensation']['overall']['selector_newly_returns'] == 1
    json.dumps(measured, allow_nan=False)

    state['timestamps'][5] = state['timestamps'][4]
    np.savez(state_path, **state)
    with pytest.raises(ValueError, match='Invalid measured IROS timestamps'):
        evaluate(args)
