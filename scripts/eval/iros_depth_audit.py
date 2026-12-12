"""Audit current and causal-history IROS footprint projections against recorded axial depth."""

import argparse
import json
import re
from collections import Counter, defaultdict
from copy import copy
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import rankdata

from internnav.model.utils.risk_calibration import (
    CALIBRATION_ARMS,
    CALIBRATION_MODE,
    CALIBRATION_TOLERANCE_M,
    CHECKPOINT_ARMS,
    FUSION_METHOD,
    TARGET_GROUND_FALSE_BLOCK_RATE,
    fusion_score,
    load_risk_calibration,
)
from internnav.model.utils.trajectory_selection import _TOKEN_DIM, _XY_SCALE, _load_patch_head
from scripts.dataset_converters.iros_routes import file_digest
from scripts.eval.aggregate_navigation import bootstrap
from scripts.eval.camera_consistency import sample_depth
from scripts.eval.iros_risk_transfer import (
    GRID,
    HORIZON_M,
    MEASURED_ASSUMED_HFOV_DEG,
    NEAR_M,
    CameraStates,
    _read_camera_states,
    _sample_footprint,
)
from scripts.eval.moving_replay import _read_recording
from scripts.eval.record_irostraj import reply_kind
from scripts.train.train_stepp_head import _write_atomic


MODES = ('current', 'current_plus_history', 'new_history_only')
OUTSIDE, INVALID, OCCLUDED, NEAR_GROUND, BEHIND_GROUND = range(5)
CLASS_NAMES = ('outside_view', 'invalid_depth', 'earlier_surface', 'near_projected_ground', 'farther_surface')
PATCH_COUNT = GRID * GRID
TEACHER_THRESHOLD = 0.5
SCORE_BATCH_SIZE = 32
SCENE_BOOTSTRAP_RESAMPLES = 2000
FROZEN_SCENE_SPLIT = Path(__file__).with_name('configs') / 'iros_scene_split.json'


def footprint_points(path, sample_spec):
    ground, active, near, full_length = _sample_footprint(path, sample_spec)
    points = ground[active].reshape(-1, 2)
    near_points = np.broadcast_to(near[active], ground[active].shape[:-1]).ravel()
    _, first, group = np.unique(np.round(points, decimals=6), axis=0, return_index=True, return_inverse=True)
    unique_near = np.zeros(len(first), dtype=bool)
    np.logical_or.at(unique_near, group, near_points)
    return points[first], unique_near, full_length, len(points)


@dataclass(frozen=True)
class Evidence:
    source: np.ndarray
    patch: np.ndarray
    residual_m: np.ndarray


def footprint_evidence(points, camera_states, current, depth, frame_indices, *, seconds, scale, clip):
    """Fill current image holes with the newest earlier in-image source, then look up its depth."""
    stamps = camera_states.timestamps
    first = np.searchsorted(stamps, stamps[current] - seconds, side='left')
    world_plane = camera_states.ego_to_world[current]
    source = np.full(len(points), -1, dtype=np.intp)
    patch = np.full_like(source, -1)
    residual_m = np.full(len(points), np.nan)
    pending = np.arange(len(points))
    height, width = depth.shape[1:]

    for view in range(current, first - 1, -1):
        if not len(pending):
            break
        projection = camera_states.world_projection[view] @ world_plane
        homogeneous = points[pending] @ projection[:, :2].T + projection[:, 2]
        axial_depth = homogeneous[:, 2]
        in_front = axial_depth > 1e-8
        uv = homogeneous[:, :2] / np.where(in_front, axial_depth, 1)[:, None]
        inside = in_front & ((uv >= 0) & (uv < GRID)).all(axis=1)
        if not inside.any():
            continue
        confirmed = pending[inside]
        source[confirmed] = view
        col, row = uv[inside].astype(np.intp).T
        patch[confirmed] = row * GRID + col
        # The patch projection uses image-edge coordinates. camera_consistency samples
        # native pixel centers, with the center at (size - 1) / 2.
        pixels = uv[inside] * (np.array([width, height]) / GRID) - 0.5
        stored, valid = sample_depth(depth[frame_indices[view]], pixels, clip)
        residual_m[confirmed[valid]] = stored[valid] * scale - axial_depth[inside][valid]
        pending = pending[~inside]
    return Evidence(source, patch, residual_m)


def depth_classes(in_image, residual_m, tolerance):
    """Classify signed observed minus projected axial depth in meters."""
    classes = np.full(len(residual_m), OUTSIDE, dtype=np.intp)
    classes[in_image] = INVALID
    supported = in_image & np.isfinite(residual_m)
    classes[supported] = NEAR_GROUND
    classes[supported & (residual_m < -tolerance)] = OCCLUDED
    classes[supported & (residual_m > tolerance)] = BEHIND_GROUND
    return classes


def _mark_patches(flags, evidence, classes, included):
    scoreable = included & ((classes == NEAR_GROUND) | (classes == OCCLUDED))
    source, patch = evidence.source[scoreable], evidence.patch[scoreable]
    bits = np.where(classes[scoreable] == OCCLUDED, 2, 1).astype(np.uint8)
    np.bitwise_or.at(flags, (source, patch), bits)


def _fraction(count, total):
    return float(count / total) if total else None


def _high_cost_fractions(ground, occluded, cutoff):
    return {
        'ground_fraction_at_or_above_high_cost': _fraction(np.count_nonzero(ground >= cutoff), len(ground)),
        'earlier_surface_fraction_at_or_above_high_cost': _fraction(np.count_nonzero(occluded >= cutoff), len(occluded)),
    }


def _roc_auc(ground, occluded):
    negative, positive = len(ground), len(occluded)
    if not (negative and positive):
        return None
    ranks = rankdata(np.concatenate((ground, occluded)), method='average')
    return float((ranks[negative:].sum() - positive * (positive + 1) / 2) / (positive * negative))


def score_separation(ground, occluded, *, mixed, cutoff):
    negative, positive = len(ground), len(occluded)
    mean_ground = float(ground.mean(dtype=np.float64)) if negative else None
    mean_occluded = float(occluded.mean(dtype=np.float64)) if positive else None
    return {
        'ground_patches': negative,
        'earlier_surface_patches': positive,
        'mixed_patches_excluded': int(mixed),
        'ground_mean_stepp_cost': mean_ground,
        'earlier_surface_mean_stepp_cost': mean_occluded,
        'earlier_surface_minus_ground_mean_stepp_cost': mean_occluded - mean_ground if negative and positive else None,
        'earlier_surface_roc_auc': _roc_auc(ground, occluded),
        **_high_cost_fractions(ground, occluded, cutoff),
    }


def _point_summary(counts):
    n = int(counts.sum())
    return {
        'points': n,
        'class_counts': dict(zip(CLASS_NAMES, counts.tolist(), strict=True)),
        'class_fractions': {key: _fraction(value, n) for key, value in zip(CLASS_NAMES, counts, strict=True)},
        'geometric_in_image_fraction': _fraction(n - counts[OUTSIDE], n),
        'valid_depth_fraction': _fraction(n - counts[OUTSIDE] - counts[INVALID], n),
        'depth_ground_support_fraction': _fraction(counts[NEAR_GROUND], n),
    }


class AuditTotals:
    """Aggregate footprint counts and independent route/source-frame/patch score observations."""

    def __init__(self, tolerances, model_thresholds=None):
        self.tolerances = tolerances
        self.model_thresholds = model_thresholds or {}
        self.counts = np.zeros((len(tolerances), len(MODES), 2, len(CLASS_NAMES)), dtype=np.int64)
        self.qualified = np.zeros((len(tolerances), 2, 2), dtype=np.int64)
        self.scores = [[([], [], 0) for _ in MODES] for _ in tolerances]
        self.frames = Counter()

    def add_frame(self, flags, evidence, current, near, full_length, pre_dedup, required_fraction):
        now = evidence.source == current
        in_window = evidence.source >= 0
        recovered = in_window & ~now
        self.frames.update(
            scored_frames=1,
            full_length_frames=int(full_length),
            input_footprint_samples=pre_dedup,
            unique_footprint_points=len(near),
            frames_using_history=int(recovered.any()),
        )
        for index, tolerance in enumerate(self.tolerances):
            combined = depth_classes(in_window, evidence.residual_m, tolerance)
            classes_by_mode = (np.where(now, combined, OUTSIDE), combined, combined)
            for mode, (classes, included) in enumerate(
                zip(classes_by_mode, (slice(None), slice(None), recovered), strict=True)
            ):
                counts = np.bincount(classes[included], minlength=len(CLASS_NAMES))
                self.counts[index, mode, 0] += counts
                near_included = near if mode < 2 else near & recovered
                self.counts[index, mode, 1] += np.bincount(classes[near_included], minlength=len(CLASS_NAMES))
                _mark_patches(flags[index, mode], evidence, classes, in_window if mode < 2 else recovered)
                if mode < 2 and full_length:
                    self.qualified[index, mode] += (
                        len(near) - counts[OUTSIDE] >= required_fraction * len(near),
                        counts[NEAR_GROUND] >= required_fraction * len(near),
                    )

    def add_route_patches(self, flags, teacher, valid, predictions=None):
        costs = (np.stack([teacher, *(predictions[name] for name in self.model_thresholds)], axis=-1)
                 if self.model_thresholds else teacher[..., None])
        for index, row in enumerate(flags):
            for mode, flag in enumerate(row):
                ground, occluded, mixed = self.scores[index][mode]
                ground.append(costs[valid & (flag == 1)])
                occluded.append(costs[valid & (flag == 2)])
                self.scores[index][mode] = ground, occluded, mixed + int((valid & (flag == 3)).sum())

    def merge(self, other):
        self.counts += other.counts
        self.qualified += other.qualified
        self.frames.update(other.frames)
        for index, row in enumerate(other.scores):
            for mode, (ground, occluded, mixed) in enumerate(row):
                total_ground, total_occluded, total_mixed = self.scores[index][mode]
                total_ground.extend(ground)
                total_occluded.extend(occluded)
                self.scores[index][mode] = total_ground, total_occluded, total_mixed + mixed

    def patch_scores(self, index, mode):
        ground, occluded, mixed = self.scores[index][mode]
        empty = np.empty((0, 1 + len(self.model_thresholds)))
        return np.concatenate(ground) if ground else empty, np.concatenate(occluded) if occluded else empty, mixed

    def report(self, cutoff):
        sensitivity = {}
        for index, tolerance in enumerate(self.tolerances):
            modes = sensitivity[str(tolerance)] = {}
            for mode, name in enumerate(MODES):
                ground, occluded, mixed = self.patch_scores(index, mode)
                teacher = score_separation(ground[:, 0], occluded[:, 0], mixed=mixed, cutoff=cutoff)
                stats = modes[name] = {
                    'all_footprint': _point_summary(self.counts[index, mode, 0]),
                    'first_0_5m': _point_summary(self.counts[index, mode, 1]),
                    'stepp_separation': teacher,
                }
                if self.model_thresholds:
                    models = stats['risk_model_separation'] = {
                        'teacher': dict(teacher, high_cost_threshold=TEACHER_THRESHOLD),
                    }
                    if cutoff != TEACHER_THRESHOLD:
                        models['teacher'].update(_high_cost_fractions(ground[:, 0], occluded[:, 0], TEACHER_THRESHOLD))
                    for column, (model, threshold) in enumerate(self.model_thresholds.items(), start=1):
                        models[model] = dict(
                            score_separation(ground[:, column], occluded[:, column], mixed=mixed, cutoff=threshold),
                            high_cost_threshold=threshold,
                        )
                if mode < 2:
                    geo, verified = self.qualified[index, mode]
                    stats['whole_horizon_geometric_qualified_frames'] = int(geo)
                    stats['whole_horizon_depth_ground_qualified_frames'] = int(verified)
                    stats['whole_horizon_geometric_qualified_frame_rate'] = _fraction(geo, self.frames['scored_frames'])
                    stats['whole_horizon_depth_ground_qualified_frame_rate'] = _fraction(
                        verified, self.frames['scored_frames']
                    )
        return {'frames': dict(self.frames), 'tolerance_sensitivity_m': sensitivity}


@dataclass(frozen=True)
class DepthRoute:
    depth: np.ndarray
    teacher: np.ndarray
    valid: np.ndarray
    frame_indices: np.ndarray
    camera_states: CameraStates
    query_indices: np.ndarray
    deltas: np.ndarray


def _route_input(path, args, manifests):
    scene, route = path.parent.name, path.stem
    if not re.fullmatch(r'[A-Za-z0-9_]+', scene) or not route.isdecimal():
        raise ValueError(f'Invalid IROS scene or route name at {path}')
    with np.load(path, allow_pickle=False) as shard:
        indices, teacher, valid, scenes = (shard[key] for key in ('indices', 'costs', 'valid', 'scenes'))
        labels = json.loads(shard['provenance'].item())
    n = labels['route_frames']
    shape = (indices.size, GRID, GRID)
    if (
        indices.ndim != 1
        or not len(indices)
        or indices.dtype.kind not in 'iu'
        or indices[0] < 0
        or indices[-1] >= n
        or np.any(indices[1:] <= indices[:-1])
        or scenes.shape != indices.shape
        or not (scenes == scene).all()
        or (labels['scene_id'], labels['route_id']) != (scene, route)
        or teacher.shape != shape
        or valid.shape != shape
        or valid.dtype.kind != 'b'
        or teacher.dtype.kind != 'f'
        or not np.isfinite(teacher[valid]).all()
        or ((teacher[valid] < 0) | (teacher[valid] > 1)).any()
    ):
        raise ValueError(f'Invalid IROS STEPP shard at {path}')
    indices = indices.astype(np.int64)
    audit = dict(
        scene_id=scene,
        route_id=route,
        teacher_frames=len(indices),
        recorded_frames=0,
        matched_frames=0,
        stop_frames_in_intersection=0,
    )
    stem = args.recordings / f'{scene}_{route}'
    metadata_path = stem.with_suffix('.json')
    if not metadata_path.is_file():
        if stem.with_suffix('.npz').is_file():
            raise ValueError(f'Missing DiT recording metadata at {metadata_path}')
        return dict(audit, status='no_recording'), None
    metadata = json.loads(metadata_path.read_text(encoding='utf8'))
    if (
        any(metadata[key] != labels[key] for key in ('scene_id', 'route_id', 'episode_id', 'archive_sha256'))
        or metadata['frames'] != n
    ):
        raise ValueError(f'Recording and STEPP identity mismatch at {stem}')
    audit['recorded_frames'] = metadata['recorded']
    if not metadata['recorded']:
        return dict(audit, status='no_recorded_proposals'), None
    if scene not in manifests:
        manifest = (args.routes / scene / 'manifest.jsonl').read_text(encoding='utf8').splitlines()
        manifests[scene] = {row['route_id']: row for row in map(json.loads, manifest)}
    manifest_row = manifests[scene].get(route)
    if (
        not manifest_row
        or not manifest_row['eligible']
        or manifest_row['archive_sha256'] != labels['archive_sha256']
        or manifest_row['frames'] != n
        or str(manifest_row['capture_episode_id']) != str(labels['episode_id'])
    ):
        raise ValueError(f'RGB-D manifest and DiT/STEPP identity mismatch for {scene}/{route}')
    recording = _read_recording(stem.with_suffix('.npz'))
    if (
        (recording.scene_id, recording.route_id) != (scene, route)
        or len(recording.indices) != audit['recorded_frames']
        or recording.replies is None
    ):
        raise ValueError(f'Invalid DiT recording at {stem}')
    _, query_indices, recording_indices = np.intersect1d(
        indices, recording.indices.astype(np.int64), assume_unique=True, return_indices=True
    )
    nonstop = np.array([reply_kind(answer) != 'stop' for answer in recording.replies[recording_indices]], dtype=bool)
    audit['stop_frames_in_intersection'] = int((~nonstop).sum())
    audit['matched_frames'] = int(nonstop.sum())
    if not nonstop.any():
        return dict(audit, status='no_matching_nonstop_frames'), None

    folder = args.routes / scene / route
    depth = np.load(folder / 'depth.npy', mmap_mode='r', allow_pickle=False)
    if depth.shape != (n, 256, 256) or depth.dtype.kind != 'f':
        raise ValueError(f'Expected aligned floating point IROS depth [frame,256,256] at {folder}')
    with np.load(folder / 'state.npz', allow_pickle=False) as state:
        poses, positions = state['poses'], state['camera_position']
        if (
            poses.shape != (n, 3)
            or positions.shape != (n, 3)
            or not np.isfinite(positions).all()
            or recording.expert_poses.shape != poses.shape
            or not np.allclose(recording.expert_poses, poses, atol=1e-6, rtol=0)
            or not np.allclose(recording.poses, poses[recording.indices], atol=1e-6, rtol=0)
        ):
            raise ValueError(f'RGB-D and DiT states mismatch at {folder}')
        camera = _read_camera_states(state, indices, poses, positions, args.robot_root_height_m)
    return dict(audit, status='matched'), DepthRoute(
        depth,
        teacher.reshape(-1, PATCH_COUNT),
        valid.reshape(-1, PATCH_COUNT),
        indices,
        camera,
        query_indices[nonstop],
        recording.deltas[recording_indices[nonstop]],
    )


def _validated_threshold(value, model):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
            or not 0 <= value <= 1):
        raise ValueError(f'Expected a finite threshold in [0, 1] for {model}, got {value!r}')
    return float(value)


def _load_risk_models(args):
    models = {}
    if (path := getattr(args, 'head', None)) is not None:
        head, threshold = _load_patch_head(path, 'cpu')
        models['student'] = head, _validated_threshold(threshold, 'PatchHead checkpoint')
    if (path := getattr(args, 'direct_stepp', None)) is not None:
        from internnav.model.utils.direct_stepp import load_direct_stepp

        threshold = _validated_threshold(getattr(args, 'direct_threshold', 0.5), 'direct STEPP')
        models['direct_stepp'] = load_direct_stepp(path, 'cpu'), threshold
    return models


@torch.inference_mode()
def _predict_route_scores(path, models, flags, valid):
    """Predict each used source frame once per model on the shared eligibility mask."""
    eligible = valid & np.any((flags == 1) | (flags == 2), axis=(0, 1))
    frames = np.flatnonzero(eligible.any(axis=1))
    scores = {name: np.zeros(valid.shape, dtype=np.float32) for name in models}
    if not len(frames):
        return scores

    with np.load(path, allow_pickle=False) as shard:
        if 'tokens' not in shard:
            raise ValueError(f'Missing RGB tokens needed for risk-model comparisons at {path}')
        tokens = shard['tokens']
    expected_shapes = ((*valid.shape, _TOKEN_DIM), (len(valid), GRID, GRID, _TOKEN_DIM))
    if tokens.shape not in expected_shapes or tokens.dtype.kind != 'f':
        raise ValueError(f'Expected floating point RGB tokens of shape [frame, 256, 384] at {path}')
    tokens = tokens.reshape(len(valid), PATCH_COUNT, _TOKEN_DIM)
    for start in range(0, len(frames), SCORE_BATCH_SIZE):
        batch = frames[start : start + SCORE_BATCH_SIZE]
        features = torch.as_tensor(tokens[batch], dtype=torch.float32, device='cpu')
        if not torch.isfinite(features).all():
            raise ValueError(f'Nonfinite RGB tokens in scored source frames at {path}')
        for name, (model, _) in models.items():
            predicted = model(features)
            if predicted.shape != (len(batch), PATCH_COUNT, 1):
                raise ValueError(f'{name} must return one risk score per source-frame patch at {path}')
            values = predicted.squeeze(-1).cpu().numpy()
            compared = values[eligible[batch]]
            if not np.isfinite(compared).all() or ((compared < 0) | (compared > 1)).any():
                raise ValueError(f'{name} returned invalid risk scores on compared patches at {path}')
            scores[name][batch] = values
    return scores


def _evaluate_route(route, args, models=None, token_path=None):
    models = models or {}
    totals = AuditTotals(args.tolerances_m, {name: threshold for name, (_, threshold) in models.items()})
    offsets = np.arange(16) * (2 * np.pi / 16)
    directions = np.column_stack((np.cos(offsets), np.sin(offsets)))
    footprint = np.vstack((np.zeros((1, 2)), 0.5 * args.radius_m * directions[::2], args.radius_m * directions))
    sample_spec = SimpleNamespace(offsets=footprint, horizon_m=HORIZON_M, step_m=args.step_m)
    flags = np.zeros((len(args.tolerances_m), len(MODES), len(route.frame_indices), PATCH_COUNT), dtype=np.uint8)
    for current, deltas in zip(route.query_indices, route.deltas, strict=True):
        totals.frames['matched_frames'] += 1
        if not np.isfinite(deltas).all():
            totals.frames['nonfinite_default_frames'] += 1
            continue
        candidates = (deltas[..., :2].astype(np.float64) / _XY_SCALE).cumsum(axis=1)
        default = np.vstack((np.zeros((1, 2)), candidates.mean(axis=0)))
        points, near, full_length, pre_dedup = footprint_points(default, sample_spec)
        evidence = footprint_evidence(
            points,
            route.camera_states,
            current,
            route.depth,
            route.frame_indices,
            seconds=args.history_seconds,
            scale=args.depth_scale,
            clip=args.depth_clip,
        )
        totals.add_frame(flags, evidence, current, near, full_length, pre_dedup, args.qualifying_fraction)
    predictions = _predict_route_scores(token_path, models, flags, route.valid) if models else None
    totals.add_route_patches(flags, route.teacher, route.valid, predictions)
    return totals


def _paired_scene_scores(values, model_names, metric):
    comparisons = {}
    for baseline, variant in combinations(model_names, 2):
        paired = {scene: (scores[baseline], scores[variant]) for scene, scores in values.items()
                  if scores[baseline] is not None and scores[variant] is not None}
        differences = {scene: right - left for scene, (left, right) in paired.items()}
        comparisons[f'{variant}_minus_{baseline}'] = {
            'paired_scenes': len(paired),
            f'baseline_macro_{metric}': fmean(left for left, _ in paired.values()) if paired else None,
            f'variant_macro_{metric}': fmean(right for _, right in paired.values()) if paired else None,
            f'mean_paired_{metric}_difference': fmean(differences.values()) if differences else None,
            'ci95': bootstrap({scene: [value] for scene, value in differences.items()}, SCENE_BOOTSTRAP_RESAMPLES, 0),
            f'paired_{metric}_difference_by_scene': differences,
        }
    return comparisons


def _paired_scene_auc(scenes, tolerances, model_names):
    sensitivity = {}
    for tolerance in map(str, tolerances):
        modes = sensitivity[tolerance] = {}
        for mode in MODES:
            areas = {}
            for scene, report in scenes.items():
                models = report['tolerance_sensitivity_m'][tolerance][mode]['risk_model_separation']
                areas[scene] = {name: models[name]['earlier_surface_roc_auc'] for name in model_names}
            modes[mode] = {
                'earlier_surface_auc_by_scene': areas,
                'comparisons': _paired_scene_scores(areas, model_names, 'auc'),
            }
    return {'bootstrap_resamples': SCENE_BOOTSTRAP_RESAMPLES, 'seed': 0, 'tolerance_sensitivity_m': sensitivity}


def _calibration_inputs(args, scenes):
    write_path = getattr(args, 'write_calibration', None)
    read_path = getattr(args, 'calibration', None)
    if write_path is None and read_path is None:
        return None, None, {}
    if write_path is not None and read_path is not None:
        raise ValueError('--write-calibration and --calibration are mutually exclusive')
    path = Path(write_path if write_path is not None else read_path)
    output = getattr(args, 'output', None)
    if output is not None and path.resolve() == Path(output).resolve():
        raise ValueError('The audit report and risk calibration require distinct paths')
    checkpoints = {'student': getattr(args, 'head', None), 'direct_stepp': getattr(args, 'direct_stepp', None)}
    if any(value is None for value in checkpoints.values()):
        raise ValueError('Risk calibration requires both --head and --direct-stepp')

    calibration = None
    if read_path is not None:
        calibration = load_risk_calibration(path)
        overlap = sorted(scenes.intersection(calibration['development_scenes']))
        if overlap:
            raise ValueError(f'Test and calibration development scenes overlap: {", ".join(overlap)}')
    else:
        frozen_splits = json.loads(FROZEN_SCENE_SPLIT.read_text(encoding='utf-8'))
        non_development = {scene for split, values in frozen_splits.items() if split != 'dev' for scene in values}
        misplaced = sorted(scenes & non_development)
        if misplaced:
            raise ValueError(f'Only development scenes can fit a risk calibration: {", ".join(misplaced)}')
    hashes = {name: file_digest(Path(checkpoint)) for name, checkpoint in checkpoints.items()}
    if calibration is not None:
        for name, actual in hashes.items():
            if actual != calibration['checkpoint_sha256'][name]:
                raise ValueError(f'Checkpoint SHA-256 mismatch for {name}')
    return (path if write_path is not None else None), calibration, hashes


def _calibration_patches(totals):
    return totals.patch_scores(tuple(totals.tolerances).index(CALIBRATION_TOLERANCE_M), MODES.index(CALIBRATION_MODE))


def _calibrate(ground, scenes, hashes):
    n = len(ground)
    if not n:
        raise ValueError('No unambiguous development ground patches at 0.2 m in current_plus_history')
    scores = {name: ground[:, column] for column, name in enumerate(CALIBRATION_ARMS[:-1])}
    references = {f'{name}_ground_sorted': np.sort(scores[name]).tolist() for name in CHECKPOINT_ARMS}
    scores['fused'] = fusion_score(scores['student'], scores['direct_stepp'],
                                   references['student_ground_sorted'], references['direct_stepp_ground_sorted'])
    # A score equal to the boundary is allowed. With ties this can block fewer than floor(0.05 * n) patches.
    boundary = n - n // 20 - 1
    thresholds = {name: float(np.partition(values, boundary)[boundary]) for name, values in scores.items()}
    return {
        'schema_version': 1,
        'stratum': {'mode': CALIBRATION_MODE, 'tolerance_m': CALIBRATION_TOLERANCE_M},
        'decision_operator': '>',
        'development_scenes': sorted(scenes),
        'checkpoint_sha256': hashes,
        'development_ground_patches': n,
        'target_ground_false_block_rate': TARGET_GROUND_FALSE_BLOCK_RATE,
        'thresholds': thresholds,
        'development_ground_false_block_rate': {
            name: _fraction(np.count_nonzero(values > thresholds[name]), n) for name, values in scores.items()
        },
        'fusion': {'method': FUSION_METHOD, **references},
    }


def _roc_curve(ground, occluded):
    if not len(ground) or not len(occluded):
        return None
    scores = np.concatenate((ground, occluded))
    order = np.argsort(scores, kind='stable')[::-1]
    ordered = scores[order]
    ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
    true_positives = np.cumsum(order >= len(ground))[ends]
    return {
        'decision_operator': '>=',
        'thresholds': [None, *ordered[ends].tolist()],  # The initial point blocks no scores.
        'false_positive_rate': [0.0, *((ends + 1 - true_positives) / len(ground)).tolist()],
        'true_positive_rate': [0.0, *(true_positives / len(occluded)).tolist()],
    }


def _calibrated_summary(totals, calibration, *, include_roc=False):
    ground, occluded, mixed = _calibration_patches(totals)
    reference = calibration['fusion']
    ground_fused, occluded_fused = (
        fusion_score(values[:, 1], values[:, 2], reference['student_ground_sorted'], reference['direct_stepp_ground_sorted'])
        for values in (ground, occluded)
    )
    ground_scores = (*ground.T, ground_fused)
    occluded_scores = (*occluded.T, occluded_fused)
    models = {}
    for name, negative, positive in zip(CALIBRATION_ARMS, ground_scores, occluded_scores, strict=True):
        threshold = calibration['thresholds'][name]
        metrics = models[name] = {
            'threshold': threshold,
            'earlier_surface_roc_auc': _roc_auc(negative, positive),
            'ground_false_block_rate': _fraction(np.count_nonzero(negative > threshold), len(negative)),
            'earlier_surface_detection_rate': _fraction(np.count_nonzero(positive > threshold), len(positive)),
        }
        if include_roc:
            metrics['roc_curve'] = _roc_curve(negative, positive)
    return {
        'ground_patches': len(ground), 'earlier_surface_patches': len(occluded),
        'mixed_patches_excluded': int(mixed), 'risk_models': models,
    }


def _calibrated_report(overall, per_scene, calibration, fitting):
    scenes = {scene: _calibrated_summary(totals, calibration) for scene, totals in sorted(per_scene.items())}
    paired = {}
    for field in ('earlier_surface_roc_auc', 'ground_false_block_rate', 'earlier_surface_detection_rate'):
        values = {scene: {name: metrics[field] for name, metrics in summary['risk_models'].items()}
                  for scene, summary in scenes.items()}
        paired[field] = _paired_scene_scores(values, CALIBRATION_ARMS, 'auc' if field == 'earlier_surface_roc_auc' else field)
    return {
        'mode': 'fit_development' if fitting else 'apply_frozen',
        'stratum': calibration['stratum'],
        'decision_operator': calibration['decision_operator'],
        'development_scenes': calibration['development_scenes'],
        'target_ground_false_block_rate': calibration['target_ground_false_block_rate'],
        'overall': _calibrated_summary(overall, calibration, include_roc=True),
        'scenes': scenes,
        'paired_scene_differences': paired,
        'bootstrap_resamples': SCENE_BOOTSTRAP_RESAMPLES,
    }


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(path, lambda temporary: temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf8'
    ))


def evaluate(args):
    shards = sorted(args.shards.glob('*/*.npz'))
    if not shards or not args.routes.is_dir() or not args.recordings.is_dir():
        raise ValueError('Expected an IROS RGB-D root, a DiT order directory, and STEPP scene/route.npz shards')
    scene_ids = {path.parent.name for path in shards}
    write_calibration, calibration, hashes = _calibration_inputs(args, scene_ids)
    if hashes and CALIBRATION_TOLERANCE_M not in args.tolerances_m:
        args = copy(args)
        args.tolerances_m = [*args.tolerances_m, CALIBRATION_TOLERANCE_M]
    models = _load_risk_models(args)
    thresholds = {name: threshold for name, (_, threshold) in models.items()}
    per_scene = defaultdict(lambda: AuditTotals(args.tolerances_m, thresholds))
    overall = AuditTotals(args.tolerances_m, thresholds)
    audits, manifests = [], {}
    for path in shards:
        audit, route = _route_input(path, args, manifests)
        audits.append(audit)
        summary = per_scene[audit['scene_id']]
        if route is not None:
            result = _evaluate_route(route, args, models, path)
            overall.merge(result)
            summary.merge(result)
    scenes = {scene: summary.report(args.high_cost_threshold) for scene, summary in sorted(per_scene.items())}
    report = {
        'analysis': 'Offline depth consistency of projected default-trajectory footprint points.',
        'settings': {
            'hfov_deg': MEASURED_ASSUMED_HFOV_DEG,
            'depth_m_per_stored_unit': args.depth_scale,
            'depth_clip_stored_units': args.depth_clip,
            'history_seconds': args.history_seconds,
            'horizon_m': HORIZON_M,
            'near_horizon_m': NEAR_M,
            'robot_root_height_m': args.robot_root_height_m,
            'radius_m': args.radius_m,
            'step_m': args.step_m,
            'qualifying_fraction': args.qualifying_fraction,
            'high_cost_threshold': args.high_cost_threshold,
        },
        'definitions': {
            'projection': 'Recorded scalar-first camera quaternion, centered 90-degree square pinhole, and a '
            'local horizontal plane at current robot root z minus the assumed height.',
            'history': 'For current image holes, use the newest strictly earlier in-image STEPP source '
            'within the same route and time window. Current in-image points keep their current source even if '
            'the depth is invalid or shows an earlier surface.',
            'depth': 'Sample the selected view using the camera consistency audit’s continuous, unclipped '
            'bilinear depth. Multiply stored depth by the scale before subtracting projected axial depth. '
            'Residual below minus tolerance is an earlier observed surface, absolute residual at most tolerance '
            'supports the plane, and residual above tolerance indicates a farther surface or plane mismatch.',
            'points': 'Overlapping footprint coordinates within a query frame are merged to 1 micrometre. '
            'Whole-horizon qualification requires reaching 1.5 m and passing the requested point coverage fraction.',
            'stepp': 'One score per route, source frame and STEPP patch in each analysis stratum. Patches with '
            'both near-ground and earlier-surface evidence are counted as mixed and omitted from score separation. '
            'Earlier surfaces can indicate occlusion under the assumed geometry. The score association uses depth '
            'consistency as a proxy for that geometry.',
        },
        'join': {
            'routes': len(audits),
            'statuses': dict(Counter(row['status'] for row in audits)),
            'matched_frames': sum(row['matched_frames'] for row in audits),
            'by_route': audits,
        },
        'overall': overall.report(args.high_cost_threshold),
        'scenes': scenes,
    }
    if models:
        report['settings']['risk_model_thresholds'] = {'teacher': TEACHER_THRESHOLD, **thresholds}
        report['definitions']['risk_model_comparison'] = (
            'Models score the same teacher-valid, unambiguous source-frame patches. Within each scene, '
            'compute an occlusion AUC by pooling its patches. Average the AUC differences on paired scenes '
            'with equal scene weights and bootstrap those scene differences.'
        )
        report['paired_scene_auc'] = _paired_scene_auc(scenes, args.tolerances_m, ('teacher', *models))
    if write_calibration is not None:
        ground, _, _ = _calibration_patches(overall)
        calibration = _calibrate(ground, scene_ids, hashes)
    if calibration is not None:
        report['calibrated_risk'] = _calibrated_report(overall, per_scene, calibration, write_calibration is not None)
    if write_calibration is not None:
        _write_json(write_calibration, calibration)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes', required=True, type=Path, help='IROS r3 converter output including depth.npy')
    parser.add_argument('--shards', required=True, type=Path, help='STEPP output split with scene/route.npz shards')
    parser.add_argument('--recordings', required=True, type=Path, help='One DiT recording order folder')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--depth-scale', type=float, default=10.0)
    parser.add_argument('--depth-clip', type=float, default=1.0, help='Censoring depth in stored units')
    parser.add_argument('--tolerances-m', nargs='+', type=float, default=[0.10, 0.20, 0.35])
    parser.add_argument('--history-seconds', type=float, default=2.0)
    parser.add_argument('--robot-root-height-m', type=float, default=0.97)
    parser.add_argument('--radius-m', type=float, default=0.2)
    parser.add_argument('--step-m', type=float, default=0.05)
    parser.add_argument('--qualifying-fraction', type=float, default=0.75)
    parser.add_argument('--high-cost-threshold', type=float, default=0.5)
    parser.add_argument('--head', type=Path, help='PatchHead checkpoint for the student risk scores')
    parser.add_argument('--direct-stepp', type=Path, help='STEPP all_data.pth checkpoint for reconstruction risk scores')
    parser.add_argument('--direct-threshold', type=float, default=0.5, help='High-risk cutoff for direct STEPP scores')
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument('--write-calibration', type=Path, help='Fit and write frozen thresholds on development scenes')
    calibration.add_argument('--calibration', type=Path, help='Apply frozen thresholds on disjoint evaluation scenes')
    args = parser.parse_args()
    positive = [
        args.depth_scale,
        args.depth_clip,
        args.history_seconds,
        args.robot_root_height_m,
        args.radius_m,
        *args.tolerances_m,
    ]
    if (
        any(not np.isfinite(value) or value <= 0 for value in positive)
        or not 0.01 <= args.step_m <= 0.1
        or not 0 < args.qualifying_fraction <= 1
        or not 0 <= args.high_cost_threshold <= 1
        or not 0 <= args.direct_threshold <= 1
        or len(args.tolerances_m) != len(set(args.tolerances_m))
    ):
        parser.error(
            'Expected finite positive scales and unique tolerances, valid coverage and cutoff, and 0.01–0.1 m steps'
        )
    try:
        report = evaluate(args)
        _write_json(args.output, report)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Audited {report['join']['matched_frames']} matching non-STOP frames. Wrote {args.output}", flush=True)


if __name__ == '__main__':
    main()
