"""Compare STEPP costs under IROS camera hypotheses and optional causal view compensation."""

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.trajectory_selection import TrajectorySelector, _rotation, _XY_SCALE
from scripts.dataset_converters.iros_routes import file_digest
from scripts.eval.moving_replay import _read_recording
from scripts.eval.record_irostraj import reply_kind
from scripts.train.train_stepp_head import _read_shard, _write_atomic


GRID = 16
HORIZON_M = 1.5
NEAR_M = 0.5
MEASURED_ASSUMED_HFOV_DEG = 90.0
MEASURED = 'measured_camera'
COMPENSATED = 'measured_camera_history'
METHODS = ('default_mean', 'visible_rerank', 'selector_gate')


@dataclass(frozen=True)
class Camera:
    hfov_deg: float
    pitch_down_deg: float
    height_m: float = 1.65


CAMERAS = {
    'center': Camera(90, 20),
    'hfov79': Camera(79, 20),
    'hfov100': Camera(100, 20),
    'pitch15': Camera(90, 15),
    'pitch25': Camera(90, 25),
}


def ground_to_patch(pose, camera_xyz, camera_yaw, camera):
    """Map ego forward/left metres to homogeneous patch column, row and optical depth."""
    heading = _rotation(camera_yaw).T
    xy = np.column_stack((heading @ _rotation(pose[2]), heading @ (pose[:2] - camera_xyz[:2])))
    forward, left = xy
    # A per-frame horizontal plane lies height_m below the recorded camera center.
    down = np.array([0.0, 0.0, camera.height_m])
    angle = np.deg2rad(camera.pitch_down_deg)
    z = np.cos(angle) * forward + np.sin(angle) * down
    vertical = np.cos(angle) * down - np.sin(angle) * forward
    center = GRID / 2
    focal = center / np.tan(np.deg2rad(camera.hfov_deg) / 2)
    return np.stack((center * z - focal * left, center * z + focal * vertical, z))


def world_to_patch(camera_xyz, orientation_wxyz):
    """Map world XYZ to a patch using local +X forward, -Y right, and -Z down."""
    q = np.asarray(orientation_wxyz, dtype=np.float64)
    norm = np.linalg.norm(q)
    if q.shape != (4,) or not np.isfinite(norm) or norm < 1e-12:
        raise ValueError('Expected a finite, nonzero scalar-first camera quaternion')
    w, x, y, z = q / norm
    world_from_camera = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    camera_from_world = world_from_camera.T
    forward, left, up = np.column_stack((camera_from_world, -camera_from_world @ camera_xyz))
    center = GRID / 2
    focal = center / np.tan(np.deg2rad(MEASURED_ASSUMED_HFOV_DEG) / 2)
    return np.stack((center * forward - focal * left, center * forward - focal * up, forward))


def ego_ground_to_world(pose, ground_z):
    """Lift ego XY footprint points onto the current robot's local horizontal ground plane."""
    return np.vstack((np.column_stack((_rotation(pose[2]), pose[:2])), [0, 0, ground_z], [0, 0, 1]))


@dataclass(frozen=True)
class Projection:
    rows: np.ndarray
    columns: np.ndarray
    visible: np.ndarray
    active: np.ndarray
    near: np.ndarray
    full_length: bool
    source: np.ndarray | None = None
    from_history: np.ndarray | None = None

    def coverage(self, min_coverage):
        visible, near = int(self.visible.sum()), int((self.visible & self.near).sum())
        samples = int(self.active.sum()) * self.visible.shape[-1]
        near_samples = int(self.near.sum()) * self.visible.shape[-1]
        return {
            'visible': visible,
            'history_visible': int(self.from_history.sum()) if self.from_history is not None else 0,
            'samples': samples,
            'near_visible': near,
            'near_history_visible': int((self.from_history & self.near).sum()) if self.from_history is not None else 0,
            'near_samples': near_samples,
            'near_fully_blind': near == 0,
            'reaches_full_horizon': self.full_length,
            'entire_horizon_visible': self.full_length and visible == samples,
            'whole_horizon_qualified': self.full_length and visible / samples >= min_coverage - 1e-12,
        }


def _sample_footprint(path, risk):
    arc = np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    horizon = min(float(arc[-1]), risk.horizon_m)
    stations = np.arange(int(np.ceil(risk.horizon_m / risk.step_m)) + 1) * risk.step_m
    distance = np.minimum(stations, horizon)
    active = np.r_[True, stations[:-1] < horizon]
    centers = np.column_stack([np.interp(distance, arc, coord) for coord in path.T])
    near = (active & (distance <= NEAR_M + 1e-12))[:, None]
    reaches_end = bool(arc[-1] >= risk.horizon_m - 1e-9)
    return centers[:, None, :] + risk.offsets, active, near, reaches_end


def _image_pixels(ground, projection):
    uvw = ground @ projection[:, :2].T + projection[:, 2]
    positive = uvw[..., 2] > 1e-8
    uv = uvw[..., :2] / np.where(positive, uvw[..., 2], 1.0)[..., None]
    visible = positive & ((uv >= 0) & (uv < GRID)).all(axis=-1)
    columns, rows = np.moveaxis(uv.clip(0, GRID - 1).astype(int), -1, 0)
    return rows, columns, visible


def project_path(path, risk):
    """Use the selector's station spacing and footprint with the endpoint sampled once."""
    ground, active, near, full_length = _sample_footprint(path, risk)
    rows, columns, visible = _image_pixels(ground, risk.projection)
    return Projection(rows, columns, visible & active[:, None], active, near, full_length)


@dataclass(frozen=True)
class ObservationWindow:
    """One route's time-ordered camera views, projected onto the current ego ground plane."""

    projection: np.ndarray
    student: np.ndarray
    teacher: np.ndarray
    valid: np.ndarray

    def project(self, paths, risk):
        if not len(paths):
            return []
        ground, active, near, full_length = zip(*[_sample_footprint(path, risk) for path in paths], strict=True)
        ground = np.stack(ground)
        shape = ground.shape[:-1]
        flat_ground = ground.reshape(-1, 2)
        pending = np.flatnonzero(np.broadcast_to(np.asarray(active)[..., None], shape))
        rows = np.zeros(flat_ground.shape[0], dtype=np.intp)
        columns = np.zeros_like(rows)
        source = np.full_like(rows, -1)
        current = len(self.projection) - 1
        for view in range(current, -1, -1):
            if not len(pending):
                break
            image_rows, image_columns, inside = _image_pixels(flat_ground[pending], self.projection[view])
            points = pending[inside]
            rows[points], columns[points], source[points] = image_rows[inside], image_columns[inside], view
            pending = pending[~inside]
        restored = source.reshape(shape)
        return [
            Projection(r, c, s >= 0, a, n, f, s, (s >= 0) & (s != current))
            for r, c, s, a, n, f in zip(
                rows.reshape(shape), columns.reshape(shape), restored, active, near, full_length, strict=True
            )
        ]


def _view_costs(view, grid, valid=None):
    pixels = (view.rows, view.columns)
    if view.source is not None:
        pixels = (view.source.clip(min=0), *pixels)
    return grid[pixels], view.visible if valid is None else view.visible & valid[pixels]


class ReplaySelector(TrajectorySelector):
    """Use the deployment selector with an optional route-local historical risk sampler."""

    observations = None

    def _risk_metrics(self, paths, grid, valid_patches=None):
        if self.observations is None:
            return super()._risk_metrics(paths, grid, valid_patches)
        metrics = []
        for view in self.observations.project(paths, self.risk):
            scores, visible = _view_costs(view, self.observations.student, valid_patches)
            values = scores[visible]
            unknown = 1 - len(values) / (view.active.sum() * visible.shape[-1])
            metrics.append((values.max(), values.mean(), unknown) if len(values) else (0.0, 0.0, unknown))
        return np.asarray(metrics).T


def paired_costs(default, selected, teacher, valid, min_coverage):
    """Compare teacher costs at the same sampled arc lengths and footprint offsets."""
    first, first_valid = _view_costs(default, teacher, valid)
    second, second_valid = _view_costs(selected, teacher, valid)
    shared = first_valid & second_valid
    fraction = float(shared.mean())
    if not (default.full_length and selected.full_length):
        return {'shared_fraction': fraction, 'reason': 'path_shorter_than_horizon'}
    if fraction < min_coverage:
        return {'shared_fraction': fraction, 'reason': 'insufficient_common_teacher_coverage'}
    a, b = first[shared], second[shared]
    return {
        'shared_fraction': fraction,
        'reason': None,
        'default_mean': float(a.mean()),
        'selected_mean': float(b.mean()),
        'default_peak': float(a.max()),
        'selected_peak': float(b.max()),
    }


def _effective_rejection(selector):
    reason = selector.stats['reason']
    if reason != 'no_risk_admissible_candidate':
        return reason
    if selector.stats['insufficient_coverage'] == selector.stats['valid']:
        return 'insufficient_projection_coverage'
    return 'student_threshold'


def _path_imitation(view, observations):
    student, _ = _view_costs(view, observations.student)
    teacher, valid = _view_costs(view, observations.teacher, observations.valid)
    error = np.abs(student - teacher)
    return {
        name: (int(mask.sum()), float(error[mask].sum(dtype=np.float64)))
        for name, mask in (('current', valid & ~view.from_history), ('recovered', valid & view.from_history))
    }


def _frame(selector, risk, paths, student, teacher, teacher_valid, rank_coverage, pair_coverage, observations=None):
    default = paths.mean(axis=0)
    lengths = np.linalg.norm(np.diff(paths, axis=1), axis=-1)
    kinematic = (
        np.isfinite(paths).all(axis=(1, 2))
        & (lengths.max(axis=1) <= selector.max_step_m)
        & (lengths.sum(axis=1) >= selector.min_length_m)
    )
    full = lengths.sum(axis=1) >= risk.horizon_m - 1e-9
    strict_coverage = 1 - risk.max_unknown_fraction

    def project(items):
        if observations is not None:
            return observations.project(items, risk)
        return [project_path(path, risk) for path in items]

    projected = project(paths[kinematic])
    default_projection = project(default[None])[0] if np.isfinite(default).all() else None

    selector.observations = observations
    selector.risk = risk
    gated = selector.choose(paths, grid=student)
    gate_reason = _effective_rejection(selector)

    rank = None
    rank_reason = 'no_full_horizon_candidate'
    if (kinematic & full).any():
        selector.risk = replace(risk, threshold=np.inf, max_unknown_fraction=1 - rank_coverage)
        rank = selector.choose(paths[kinematic & full], grid=student)
        rank_reason = _effective_rejection(selector)

    result = {
        'candidates': [view.coverage(strict_coverage) for view in projected],
        'default_mean': {'rejection': 'nonfinite_default_mean', 'coverage': None},
    }
    if default_projection is not None:
        result['default_mean'] = {'rejection': None, 'coverage': default_projection.coverage(strict_coverage)}
        if observations is not None:
            result['default_mean']['teacher_imitation'] = _path_imitation(default_projection, observations)
    for name, choice, reason in (('visible_rerank', rank, rank_reason), ('selector_gate', gated, gate_reason)):
        entry = result[name] = {'rejection': reason, 'coverage': None, 'pair': None}
        if choice is not None:
            view = project(choice[None])[0]
            entry['coverage'] = view.coverage(strict_coverage)
            if observations is not None:
                entry['teacher_imitation'] = _path_imitation(view, observations)
            if default_projection is not None:
                entry['pair'] = paired_costs(default_projection, view, teacher, teacher_valid, pair_coverage)
    return result


def _average(values):
    return float(np.mean(values)) if values else None


def _fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def _coverage_summary(rows):
    samples, visible = (sum(row[key] for row in rows) for key in ('samples', 'visible'))
    near_samples, near_visible = (sum(row[key] for row in rows) for key in ('near_samples', 'near_visible'))
    recovered, near_recovered = (sum(row[key] for row in rows) for key in ('history_visible', 'near_history_visible'))
    full, complete, qualified, blind = (
        sum(row[key] for row in rows)
        for key in ('reaches_full_horizon', 'entire_horizon_visible', 'whole_horizon_qualified', 'near_fully_blind')
    )
    return {
        'paths': len(rows),
        'footprint_samples': samples,
        'visible_fraction': _fraction(visible, samples),
        'history_recovered_samples': recovered,
        'history_recovered_fraction': _fraction(recovered, samples),
        'near_footprint_samples': near_samples,
        'first_0_5m_history_recovered_samples': near_recovered,
        'first_0_5m_unseen_fraction': _fraction(near_samples - near_visible, near_samples),
        'first_0_5m_fully_blind_paths': blind,
        'first_0_5m_fully_blind_fraction': _fraction(blind, len(rows)),
        'full_length_paths': full,
        'entire_horizon_visible_paths': complete,
        'entire_horizon_visible_path_rate': _fraction(complete, len(rows)),
        'whole_horizon_qualified_paths': qualified,
        'whole_horizon_qualified_path_rate': _fraction(qualified, len(rows)),
    }


def summarize(frames):
    candidates = [path for frame in frames for path in frame['candidates']]
    qualified = sum(any(path['whole_horizon_qualified'] for path in frame['candidates']) for frame in frames)
    totals = {'matched_frames': len(frames), 'candidates': _coverage_summary(candidates)}
    totals['candidates']['whole_horizon_qualified_frame_rate'] = _fraction(qualified, len(frames))
    for method in METHODS:
        rows = [frame[method] for frame in frames]
        coverage = [row['coverage'] for row in rows if row['coverage'] is not None]
        rejected = Counter(row['rejection'] for row in rows if row['rejection'] is not None)
        stats = totals[method] = _coverage_summary(coverage)
        stats.update(
            {
                'returned_frames': len(coverage),
                'return_rate': _fraction(len(coverage), len(frames)),
                'rejected_frames': sum(rejected.values()),
                'rejection_rate': _fraction(sum(rejected.values()), len(frames)),
                'rejections': dict(rejected),
                'whole_horizon_qualified_frame_rate': _fraction(stats['whole_horizon_qualified_paths'], len(frames)),
            }
        )
        imitation = [row['teacher_imitation'] for row in rows if 'teacher_imitation' in row]
        if imitation:
            stats['student_vs_teacher'] = {}
            for source in ('current', 'recovered'):
                count = sum(row[source][0] for row in imitation)
                total_error = sum(row[source][1] for row in imitation)
                stats['student_vs_teacher'][source] = {'samples': count, 'mae': _fraction(total_error, count)}
        if method == 'default_mean':
            continue
        pairs = [row['pair'] for row in rows if row['pair'] is not None]
        sufficient = [row for row in pairs if row['reason'] is None]
        stats.update(
            {
                'paired_teacher_frames': len(sufficient),
                'paired_teacher_frame_rate': _fraction(len(sufficient), len(frames)),
                'pair_unscored': dict(Counter(row['reason'] for row in pairs if row['reason'] is not None)),
                'shared_teacher_coverage_mean_on_paired_returns': _average([row['shared_fraction'] for row in pairs]),
            }
        )
        for metric in ('mean', 'peak'):
            before = [row[f'default_{metric}'] for row in sufficient]
            after = [row[f'selected_{metric}'] for row in sufficient]
            differences = [b - a for a, b in zip(before, after, strict=True)]
            stats[f'teacher_{metric}_paired'] = {
                'default': _average(before),
                'selected': _average(after),
                'selected_minus_default': _average(differences),
                'fraction_lower': _fraction(sum(change < 0 for change in differences), len(differences)),
            }
    return totals


def summarize_history(current, compensated):
    counts = Counter(
        {
            key: 0
            for key in (
                'newly_qualified_candidate_paths',
                'frames_gaining_qualified_candidate',
                'default_paths_newly_qualified',
                'default_paths_no_longer_fully_blind_first_0_5m',
                'selector_newly_returns',
                'selector_no_longer_returns',
            )
        }
    )
    for before, after in zip(current, compensated, strict=True):
        before_paths, after_paths = before['candidates'], after['candidates']
        before_pass = [path['whole_horizon_qualified'] for path in before_paths]
        after_pass = [path['whole_horizon_qualified'] for path in after_paths]
        counts['newly_qualified_candidate_paths'] += sum(
            not a and b for a, b in zip(before_pass, after_pass, strict=True)
        )
        counts['frames_gaining_qualified_candidate'] += int(not any(before_pass) and any(after_pass))
        a, b = before['default_mean']['coverage'], after['default_mean']['coverage']
        if a is not None:
            counts['default_paths_newly_qualified'] += int(
                not a['whole_horizon_qualified'] and b['whole_horizon_qualified']
            )
            counts['default_paths_no_longer_fully_blind_first_0_5m'] += int(
                a['near_fully_blind'] and not b['near_fully_blind']
            )
        before_returned = before['selector_gate']['coverage'] is not None
        after_returned = after['selector_gate']['coverage'] is not None
        counts['selector_newly_returns'] += int(not before_returned and after_returned)
        counts['selector_no_longer_returns'] += int(before_returned and not after_returned)
    return {'matched_frames': len(current), **counts}


def _teacher_frames(path):
    shard = _read_shard(path)
    with np.load(path, allow_pickle=False) as data:
        indices, provenance = data['indices'], json.loads(data['provenance'].item())
    scene, route = path.parent.name, path.stem
    if (
        not re.fullmatch(r'[A-Za-z0-9_]+', scene)
        or not route.isdecimal()
        or provenance['scene_id'] != scene
        or provenance['route_id'] != route
        or not (shard.scenes == scene).all()
        or indices.shape != shard.scenes.shape
        or indices.dtype.kind not in 'iu'
        or indices[0] < 0
        or np.any(indices[1:] <= indices[:-1])
        or indices[-1] >= provenance['route_frames']
    ):
        raise ValueError(f'Invalid IROS frame identities at {path}')
    return shard, indices.astype(np.int64), provenance


@dataclass(frozen=True)
class CameraStates:
    timestamps: np.ndarray
    world_projection: np.ndarray
    ego_to_world: np.ndarray

    def window(self, current, seconds, student, teacher, valid):
        # Full route timestamps were checked to be strictly increasing. The current
        # image is sampled first and only earlier views in this route can fill holes.
        first = np.searchsorted(self.timestamps, self.timestamps[current] - seconds, side='left')
        window = slice(first, current + 1)
        return ObservationWindow(
            self.world_projection[window] @ self.ego_to_world[current], student[window], teacher[window], valid[window]
        )


@dataclass(frozen=True)
class RoutePlanes:
    deltas: np.ndarray
    poses: np.ndarray
    camera_xyz: np.ndarray
    camera_yaw: np.ndarray
    matched: np.ndarray
    tokens: np.ndarray
    costs: np.ndarray
    valid: np.ndarray
    camera_states: CameraStates | None


def _read_camera_states(state, indices, poses, camera_xyz, robot_root_height_m):
    try:
        timestamps, orientation, robot_xyz = (
            state[key] for key in ('timestamps', 'camera_orientation', 'robot_position')
        )
    except KeyError as error:
        raise ValueError(
            'Measured camera mode requires timestamps, camera_orientation and robot_position in state.npz'
        ) from error
    n = len(poses)
    if (
        timestamps.shape != (n,)
        or not np.isfinite(timestamps).all()
        or np.any(np.diff(timestamps) <= 0)
        or orientation.shape != (n, 4)
        or not np.isfinite(orientation).all()
        or robot_xyz.shape != (n, 3)
        or not np.isfinite(robot_xyz).all()
        or not np.allclose(robot_xyz[:, :2], poses[:, :2], atol=1e-6, rtol=0)
    ):
        raise ValueError('Invalid measured IROS timestamps, camera quaternions, or robot positions')
    return CameraStates(
        timestamps[indices],
        np.stack(
            [world_to_patch(xyz, quat) for xyz, quat in zip(camera_xyz[indices], orientation[indices], strict=True)]
        ),
        np.stack(
            [
                ego_ground_to_world(pose, z - robot_root_height_m)
                for pose, z in zip(poses[indices], robot_xyz[indices, 2], strict=True)
            ]
        ),
    )


def _route_frames(teacher_path, recordings, routes, robot_root_height_m=None):
    shard, indices, labels = _teacher_frames(teacher_path)
    scene, route = labels['scene_id'], labels['route_id']
    stem = recordings / f'{scene}_{route}'
    sidecar = stem.with_suffix('.json')
    audit = {
        'scene_id': scene,
        'route_id': route,
        'teacher_frames': len(indices),
        'recorded_frames': 0,
        'matched_frames': 0,
        'stop_frames_in_intersection': 0,
    }
    if not sidecar.is_file():
        if stem.with_suffix('.npz').is_file():
            raise ValueError(f'Missing recording metadata {sidecar}')
        return dict(audit, status='no_recording'), None

    metadata = json.loads(sidecar.read_text(encoding='utf8'))
    if (
        any(metadata[key] != labels[key] for key in ('scene_id', 'route_id', 'episode_id', 'archive_sha256'))
        or metadata['frames'] != labels['route_frames']
    ):
        raise ValueError(f'Recording and teacher identity mismatch at {stem}')
    audit['recorded_frames'] = metadata['recorded']
    audit['sensor_stride'] = metadata.get('sensor_stride')
    audit['recording_order'] = metadata.get('order')
    if not metadata['recorded']:
        return dict(audit, status='no_recorded_proposals'), None

    recording = _read_recording(stem.with_suffix('.npz'))
    with np.load(routes / scene / route / 'state.npz', allow_pickle=False) as state:
        poses, camera_xyz, camera_yaw = (state[key] for key in ('poses', 'camera_position', 'camera_yaw'))
        camera_states = (
            _read_camera_states(state, indices, poses, camera_xyz, robot_root_height_m)
            if robot_root_height_m is not None
            else None
        )
    n = metadata['frames']
    if (
        (recording.scene_id, recording.route_id) != (scene, route)
        or len(recording.indices) != audit['recorded_frames']
        or recording.replies is None
        or poses.shape != (n, 3)
        or camera_xyz.shape != (n, 3)
        or camera_yaw.shape not in ((n,), (n, 1))
        or not np.isfinite(camera_xyz).all()
        or not np.isfinite(camera_yaw).all()
        or recording.expert_poses.shape != poses.shape
        or not np.allclose(recording.expert_poses, poses, atol=1e-6, rtol=0)
        or not np.allclose(recording.poses, poses[recording.indices], atol=1e-6, rtol=0)
    ):
        raise ValueError(f'Invalid or mismatched IROS camera/recording states at {stem}')

    common, teacher_idx, proposal_idx = np.intersect1d(
        indices, recording.indices.astype(np.int64), assume_unique=True, return_indices=True
    )
    moving = np.array([reply_kind(answer) != 'stop' for answer in recording.replies[proposal_idx]], dtype=bool)
    audit['stop_frames_in_intersection'] = int((~moving).sum())
    common, teacher_idx, proposal_idx = common[moving], teacher_idx[moving], proposal_idx[moving]
    audit['matched_frames'] = len(common)
    if not len(common):
        return dict(audit, status='no_matching_nonstop_frames'), None
    available = slice(None) if camera_states is not None else teacher_idx
    matched = teacher_idx if camera_states is not None else np.arange(len(common))
    costs, valid = (field[available].reshape(-1, GRID, GRID) for field in (shard.costs, shard.valid))
    return dict(audit, status='matched'), RoutePlanes(
        recording.deltas[proposal_idx],
        poses[common],
        camera_xyz[common],
        camera_yaw.reshape(-1)[common],
        matched,
        shard.tokens[available],
        costs,
        valid,
        camera_states,
    )


@torch.inference_mode()
def evaluate(args):
    if not args.recordings.is_dir() or not args.routes.is_dir():
        raise ValueError('Expected existing --recordings and --routes directories')
    teacher_shards = sorted(args.shards.glob('*/*.npz'))
    if not teacher_shards:
        raise ValueError('Expected STEPP scene/route.npz shards in --shards')
    selector = ReplaySelector.from_settings(
        {
            'risk': {
                'head': str(args.head.resolve(strict=True)),
                'head_type': getattr(args, 'head_type', 'patch'),
                **({'direct_head': str(args.direct_head.resolve())} if getattr(args, 'direct_head', None) else {}),
                **({'calibration': str(args.calibration.resolve())} if getattr(args, 'calibration', None) else {}),
                **({'threshold': args.threshold} if getattr(args, 'threshold', None) is not None else {}),
                'ground_to_patch': np.eye(3).tolist(),
                'radius_m': args.radius_m,
                'horizon_m': HORIZON_M,
                'step_m': args.step_m,
                'max_unknown_fraction': args.max_unknown_fraction,
            }
        },
        args.device,
    )
    base_risk = selector.risk
    cameras = {name: asdict(camera) for name, camera in CAMERAS.items()}
    measured = getattr(args, 'measured_camera', False)
    root_height = args.robot_root_height_m if measured else None
    if measured:
        description = {
            'orientation': 'Recorded scalar-first wxyz, local +X forward, -Y right, -Z down',
            'hfov_deg': MEASURED_ASSUMED_HFOV_DEG,
            'ground': 'Horizontal plane at current recorded robot root z minus the assumed root height',
            'robot_root_height_m': root_height,
        }
        cameras[MEASURED] = description
        cameras[COMPENSATED] = dict(description, history_seconds=args.history_seconds)
    per_camera = {name: defaultdict(list) for name in cameras}
    audits = []
    for path in teacher_shards:
        audit, route = _route_frames(path, args.recordings, args.routes, root_height)
        audits.append(audit)
        if route is None:
            continue
        scene = audit['scene_id']
        grid = selector.head(torch.as_tensor(route.tokens, device=args.device)).reshape(-1, GRID, GRID).cpu().numpy()
        paths = np.pad(
            (route.deltas[..., :2].astype(np.float64) / _XY_SCALE).cumsum(axis=2), ((0, 0), (0, 0), (1, 0), (0, 0))
        )
        paths[~np.isfinite(route.deltas).all(axis=(2, 3))] = np.nan
        for p, pose, xyz, yaw, frame in zip(
            paths, route.poses, route.camera_xyz, route.camera_yaw, route.matched, strict=True
        ):
            for name, camera in CAMERAS.items():
                risk = replace(base_risk, projection=ground_to_patch(pose, xyz, yaw, camera))
                per_camera[name][scene].append(
                    _frame(
                        selector,
                        risk,
                        p,
                        grid[frame],
                        route.costs[frame],
                        route.valid[frame],
                        args.rank_min_coverage,
                        args.pair_min_coverage,
                    )
                )
            if route.camera_states is not None:
                for name, lookback in ((MEASURED, 0.0), (COMPENSATED, args.history_seconds)):
                    window = route.camera_states.window(frame, lookback, grid, route.costs, route.valid)
                    risk = replace(base_risk, projection=window.projection[-1])
                    per_camera[name][scene].append(
                        _frame(
                            selector,
                            risk,
                            p,
                            grid[frame],
                            window.teacher,
                            window.valid,
                            args.rank_min_coverage,
                            args.pair_min_coverage,
                            window,
                        )
                    )

    all_scenes = sorted({audit['scene_id'] for audit in audits})
    overall = {
        name: [frame for scene in all_scenes for frame in results[scene]] for name, results in per_camera.items()
    }
    report = {
        'analysis': 'Offline transfer of STEPP model scores under camera projections.',
        'coordinate_assumptions': 'Recorded robot XY/yaw and camera XY/yaw share a metre/radian world frame. '
        'The five camera hypotheses use a centered square pinhole with zero roll and a horizontal plane '
        'at recorded camera z minus the assumed camera height.',
        'teacher_comparison': 'Selected minus default STEPP scores on the same arc stations and footprint offsets '
        'where both projections land on teacher-valid patches through the full horizon.',
        'coverage_definition': 'Visible fractions pool projected footprint samples. Whole-horizon qualification '
        'requires reaching 1.5 m and meeting the selector coverage gate. Entire-horizon '
        'visibility requires every footprint sample to lie inside the projected image.',
        'settings': {
            'horizon_m': HORIZON_M,
            'near_horizon_m': NEAR_M,
            'step_m': args.step_m,
            'radius_m': args.radius_m,
            'selector_max_unknown_fraction': args.max_unknown_fraction,
            'selector_threshold': base_risk.threshold,
            'rank_min_visible_fraction': args.rank_min_coverage,
            'pair_min_teacher_fraction': args.pair_min_coverage,
            'head_sha256': file_digest(args.head),
            'direct_head_sha256': file_digest(args.direct_head) if getattr(args, 'direct_head', None) else None,
            'calibration_sha256': file_digest(args.calibration) if getattr(args, 'calibration', None) else None,
            'head_type': getattr(args, 'head_type', 'patch'),
        },
        'join': {
            'routes': len(audits),
            'statuses': dict(Counter(audit['status'] for audit in audits)),
            'matched_frames': sum(audit['matched_frames'] for audit in audits),
            'by_route': audits,
        },
        'hypotheses': {
            name: {
                'camera': camera,
                'overall': summarize(overall[name]),
                'scenes': {scene: summarize(per_camera[name][scene]) for scene in all_scenes},
            }
            for name, camera in cameras.items()
        },
    }
    if measured:
        report['history_compensation'] = {
            'assumptions': 'Static world and centered square pinhole. Visibility means positive camera depth '
            'and in-image footprint projection. The replay does not test depth occlusion. For a sample outside '
            'the current image, the newest strictly earlier STEPP observation in the same route and time window '
            'supplies both student and teacher scores at the same patch.',
            'overall': summarize_history(overall[MEASURED], overall[COMPENSATED]),
            'scenes': {
                scene: summarize_history(per_camera[MEASURED][scene], per_camera[COMPENSATED][scene])
                for scene in all_scenes
            },
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes', type=Path, required=True, help='IROS converter output with scene/route/state.npz')
    parser.add_argument('--shards', type=Path, required=True, help='STEPP output split containing scene/route.npz')
    parser.add_argument(
        '--recordings', type=Path, required=True, help='One DiT recording order folder containing NPZ/JSON pairs'
    )
    parser.add_argument('--head', type=Path, required=True)
    parser.add_argument('--head-type', choices=('patch', 'stepp_reconstruction', 'calibrated_fusion'), default='patch')
    parser.add_argument('--direct-head', type=Path)
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--threshold', type=float, help='Explicit normalized cost threshold for the selected head')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--radius-m', type=float, default=0.2)
    parser.add_argument('--step-m', type=float, default=0.05)
    parser.add_argument('--max-unknown-fraction', type=float, default=0.25)
    parser.add_argument('--rank-min-coverage', type=float, default=0.20)
    parser.add_argument('--pair-min-coverage', type=float, default=0.20)
    parser.add_argument(
        '--measured-camera', action='store_true', help='Add recorded quaternion projection and causal history'
    )
    parser.add_argument(
        '--robot-root-height-m', type=float, default=0.97, help='Assumed root height above local ground'
    )
    parser.add_argument('--history-seconds', type=float, default=2.0, help='Maximum age of earlier cached STEPP views')
    args = parser.parse_args()
    if args.threads < 1 or not (0 < args.rank_min_coverage <= 1 and 0 < args.pair_min_coverage <= 1):
        parser.error('Expected positive threads and coverage fractions in (0, 1]')
    if not (
        np.isfinite(args.robot_root_height_m)
        and np.isfinite(args.history_seconds)
        and min(args.robot_root_height_m, args.history_seconds) > 0
    ):
        parser.error('Expected finite positive robot root height and history window')
    torch.set_num_threads(args.threads)
    report = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(
        args.output, lambda path: path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')
    )
    print(f"Matched {report['join']['matched_frames']} non-STOP frames. Wrote {args.output}", flush=True)


if __name__ == '__main__':
    main()
