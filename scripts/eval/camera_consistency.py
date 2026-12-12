"""Estimate camera intrinsics and depth scale from tracked pixels and recorded poses."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


# These rotations map OpenCV optical coordinates to the axes stored in the pose.
CAMERA_AXES = {
    'isaac_world': np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]),
    'usd': np.diag([1, -1, -1]),
    'opencv': np.eye(3),
}
MIN_TRACKS = 12
DEPTH_RESIDUAL_WEIGHT = 40.0


@dataclass(frozen=True)
class Tracks:
    pixels_from: np.ndarray
    pixels_to: np.ndarray
    depth_from: np.ndarray
    depth_to: np.ndarray
    frame_from: int
    frame_to: int


def sample_depth(depth, pixels, clip):
    """Interpolate interior pixels with continuous, positive, unclipped depth."""
    height, width = depth.shape
    origin = np.floor(pixels).astype(int)
    u, v = origin.T
    inside = (u >= 0) & (u < width - 1) & (v >= 0) & (v < height - 1)
    u = np.clip(u, 0, width - 2)
    v = np.clip(v, 0, height - 2)
    corners = np.column_stack((depth[v, u], depth[v, u + 1], depth[v + 1, u], depth[v + 1, u + 1])).astype(float)
    finite = np.isfinite(corners).all(axis=1)
    corner_min = corners.min(axis=1)
    corner_max = corners.max(axis=1)
    valid = inside & finite & (corner_min > 0) & (corner_max < clip)
    valid &= corner_max - corner_min <= 0.08 * corner_min
    du, dv = (pixels - origin).T
    weights = np.column_stack(((1 - du) * (1 - dv), du * (1 - dv), (1 - du) * dv, du * dv))
    values = np.einsum('ij,ij->i', np.where(valid[:, None], corners, 0.0), weights)
    return values, valid


def track_pair(gray_from, gray_to, depth_from, depth_to, index, clip):
    points = cv2.goodFeaturesToTrack(gray_from, maxCorners=600, qualityLevel=0.01, minDistance=5, blockSize=5)
    if points is None:
        return None
    lk_options = dict(winSize=(21, 21), maxLevel=3)
    forward, status, _ = cv2.calcOpticalFlowPyrLK(gray_from, gray_to, points, None, **lk_options)
    if forward is None:
        return None
    backward, reverse_status, _ = cv2.calcOpticalFlowPyrLK(gray_to, gray_from, forward, None, **lk_options)
    if backward is None:
        return None
    roundtrip = np.linalg.norm((backward - points)[:, 0], axis=1)
    good = status.ravel().astype(bool) & reverse_status.ravel().astype(bool) & (roundtrip < 0.8)
    first = points[:, 0][good].astype(float)
    second = forward[:, 0][good].astype(float)
    za, valid_a = sample_depth(depth_from, first, clip)
    zb, valid_b = sample_depth(depth_to, second, clip)
    valid = valid_a & valid_b
    if np.count_nonzero(valid) < MIN_TRACKS:
        return None
    return Tracks(first[valid], second[valid], za[valid], zb[valid], index, index + 1)


def matching_tracks(rgb, depth, positions, orientations, clip):
    tracks = []
    previous_gray = cv2.cvtColor(rgb[0], cv2.COLOR_RGB2GRAY)
    for index in range(len(rgb) - 1):
        gray = cv2.cvtColor(rgb[index + 1], cv2.COLOR_RGB2GRAY)
        translation = np.linalg.norm(positions[index + 1] - positions[index])
        angle = (orientations[index].inv() * orientations[index + 1]).magnitude()
        if translation > 0.005 or angle > math.radians(0.5):
            pair = track_pair(previous_gray, gray, depth[index], depth[index + 1], index, clip)
            if pair is not None:
                tracks.append(pair)
        previous_gray = gray
    return tracks


@dataclass(frozen=True)
class ProjectionBatch:
    pixels_from: np.ndarray
    pixels_to: np.ndarray
    depth_from: np.ndarray
    depth_to: np.ndarray
    rotations: np.ndarray
    translations: np.ndarray

    @classmethod
    def from_tracks(cls, tracks, positions, world_from_pose, axes):
        optical = world_from_pose @ axes
        first = np.array([pair.frame_from for pair in tracks])
        second = np.array([pair.frame_to for pair in tracks])
        to_optical = optical[second].transpose(0, 2, 1)
        rotations = to_optical @ optical[first]
        translations = np.einsum('nij,nj->ni', to_optical, positions[first] - positions[second])
        counts = [len(pair.depth_from) for pair in tracks]
        observations = [np.concatenate([getattr(pair, field) for pair in tracks])
                        for field in ('pixels_from', 'pixels_to', 'depth_from', 'depth_to')]
        return cls(*observations, np.repeat(rotations, counts, axis=0), np.repeat(translations, counts, axis=0))

    def errors(self, parameters, center):
        fx, fy, scale = parameters
        focal = np.array([fx, fy])
        xy = (self.pixels_from - center) / focal
        source = np.column_stack((xy, np.ones(len(xy)))) * (self.depth_from * scale)[:, None]
        target = np.einsum('nij,nj->ni', self.rotations, source) + self.translations
        z = target[:, 2]
        safe_z = np.maximum(z, 1e-6)
        projected = target[:, :2] / safe_z[:, None] * focal + center
        observed_z = self.depth_to * scale
        return projected - self.pixels_to, z - observed_z, np.log(safe_z / observed_z), z > 0


def _fit(batch, width, height, center, initial_scale):
    def objective(log_parameters):
        pixels, _, log_depth, valid = batch.errors(np.exp(log_parameters), center)
        pixels = np.clip(pixels, -2 * width, 2 * width)
        pixels[~valid] = 2 * width
        residuals = np.column_stack((pixels, log_depth * DEPTH_RESIDUAL_WEIGHT))
        # Soft-L1 with a two-pixel transition, written to preserve small residuals.
        return np.sum(np.square(residuals) / (np.hypot(1, residuals / 2) + 1))

    lower = np.log([width / 8, height / 8, 0.01])
    upper = np.log([width * 5, height * 5, 100.0])
    initial = np.log([width / 2, height / 2, initial_scale])
    fit = minimize(objective, initial, method='Powell', bounds=list(zip(lower, upper)),
                   options={'xtol': 1e-7, 'ftol': 1e-8, 'maxiter': 80})
    return np.exp(fit.x), fit.fun / len(batch.depth_from), fit.success


def _percentiles(values):
    if not len(values):
        return {'p50': None, 'p90': None, 'p95': None}
    return dict(zip(('p50', 'p90', 'p95'), np.quantile(values, [0.5, 0.9, 0.95]).tolist()))


def _evaluate(batch, parameters, center):
    pixels, depth, log_depth, valid = batch.errors(parameters, center)
    return {
        'tracks': len(valid),
        'in_front_rate': float(valid.mean()),
        'pixel_error_px': _percentiles(np.linalg.norm(pixels[valid], axis=1)),
        'abs_depth_error_m': _percentiles(np.abs(depth[valid])),
        'abs_log_depth_error': _percentiles(np.abs(log_depth[valid])),
    }


def _height_summary(positions):
    return dict(zip(('min', 'median', 'max'), np.quantile(positions, [0, 0.5, 1]).tolist()))


def calibrate(rgb, depth, positions, quaternions, *, depth_clip=1.0, robot_positions=None, camera_yaw=None):
    """Fit candidates on early frames and evaluate adjacent pairs in a disjoint time block."""
    if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or depth.shape != rgb.shape[:3]:
        raise ValueError('Expected uint8 RGB [frames,height,width,3] and matching depth [frames,height,width]')
    count, height, width = depth.shape
    if (count < 8 or min(height, width) < 16 or positions.shape != (count, 3) or quaternions.shape != (count, 4)
            or not np.isfinite(positions).all() or not np.isfinite(quaternions).all()
            or not np.allclose(np.linalg.norm(quaternions, axis=1), 1, atol=0.01, rtol=0)):
        raise ValueError('Expected at least eight aligned frames with finite positions and unit wxyz quaternions')
    if not math.isfinite(depth_clip) or depth_clip <= 0:
        raise ValueError('Depth clip must be finite and positive')
    if camera_yaw is not None and (camera_yaw.shape != (count,) or not np.isfinite(camera_yaw).all()):
        raise ValueError('Camera yaw must contain one finite angle per frame')
    if robot_positions is not None:
        if robot_positions.shape != positions.shape or not np.isfinite(robot_positions).all():
            raise ValueError('Robot positions must align with the camera positions')
    orientations = Rotation.from_quat(quaternions[:, [1, 2, 3, 0]])
    world_from_pose = orientations.as_matrix()
    pairs = matching_tracks(rgb, depth, positions, orientations, depth_clip)
    split = 3 * count // 4
    training = [pair for pair in pairs if pair.frame_to < split]
    validation = [pair for pair in pairs if pair.frame_from >= split]
    if len(training) < 2 or len(validation) < 2:
        raise ValueError('The early and held-out frame blocks each need at least two pairs with reliable tracking')
    translation = [np.linalg.norm(positions[pair.frame_to] - positions[pair.frame_from]) for pair in training]
    if max(translation) < 0.02:
        raise ValueError('Insufficient training translation to estimate metric depth scale')

    center = np.array([(width - 1) / 2, (height - 1) / 2])
    models = {}
    for name, axes in CAMERA_AXES.items():
        train = ProjectionBatch.from_tracks(training, positions, world_from_pose, axes)
        test = ProjectionBatch.from_tracks(validation, positions, world_from_pose, axes)
        fits = [_fit(train, width, height, center, scale) for scale in (1.0, 10.0)]
        parameters, cost, converged = min(fits, key=lambda fit: fit[1])
        fx, fy, scale = parameters
        forward = world_from_pose @ axes[:, 2]
        optical_heading = np.arctan2(forward[:, 1], forward[:, 0])
        optical_pitch = np.arctan2(forward[:, 2], np.linalg.norm(forward[:, :2], axis=1))
        models[name] = {
            'optical_to_pose_rotation': axes.tolist(),
            'fx_px': float(fx), 'fy_px': float(fy), 'depth_m_per_unit': float(scale),
            'horizontal_fov_deg': math.degrees(2 * math.atan(width / (2 * fx))),
            'vertical_fov_deg': math.degrees(2 * math.atan(height / (2 * fy))),
            'training_objective_per_track': float(cost), 'converged': bool(converged),
            'training': _evaluate(train, parameters, center),
            'held_out': _evaluate(test, parameters, center),
            'optical_pitch_deg': _height_summary(np.degrees(optical_pitch)),
        }
        if camera_yaw is not None:
            delta = optical_heading - camera_yaw
            models[name]['camera_yaw_abs_difference_deg'] = _percentiles(
                np.degrees(np.abs(np.arctan2(np.sin(delta), np.cos(delta))))
            )

    report = {
        'frames': count, 'image_size_wh': [width, height], 'principal_point_xy_px': center.tolist(),
        'depth_clip_in_stored_units': depth_clip,
        'camera_world_z_m': _height_summary(positions[:, 2]),
        'training_pairs': [[pair.frame_from, pair.frame_to] for pair in training],
        'held_out_pairs': [[pair.frame_from, pair.frame_to] for pair in validation],
        'best_training_axes': min(models, key=lambda name: models[name]['training_objective_per_track']),
        'models': models,
        'definitions': {
            'pose': 'World position in meters and unit camera-to-world quaternion in wxyz order.',
            'fit': 'Centered pinhole projection with independent fx and fy, and metric axial depth equal to stored depth times a fitted scale.',
            'objective': 'Soft-L1 loss on both pixel coordinates and 40 times the log ratio of predicted to observed axial depth.',
            'tracks': 'Forward-backward RGB pixel tracks on adjacent images with smooth, positive, unclipped depth in both frames.',
            'validation': 'The final quarter of image frames is held out and shares no frames with the fit.',
        },
    }
    if robot_positions is not None:
        report['robot_world_z_m'] = _height_summary(robot_positions[:, 2])
        report['camera_minus_robot_world_z_m'] = _height_summary(positions[:, 2] - robot_positions[:, 2])
    return report


def analyze(directory, *, depth_clip=1.0):
    directory = Path(directory)
    rgb = np.load(directory / 'rgb.npy', mmap_mode='r', allow_pickle=False)
    depth = np.load(directory / 'depth.npy', mmap_mode='r', allow_pickle=False)
    with np.load(directory / 'state.npz', allow_pickle=False) as state:
        positions = state['camera_position']
        yaw = state.get('camera_yaw')
        quaternions = state.get('camera_orientation')
        robot_positions = state.get('robot_position')
    orientation_path = directory / 'orientation.npz'
    if (quaternions is None or robot_positions is None) and orientation_path.is_file():
        with np.load(orientation_path, allow_pickle=False) as orientation:
            if quaternions is None:
                quaternions = orientation.get('camera_orientation')
            if robot_positions is None:
                robot_positions = orientation.get('robot_position')
    if quaternions is None:
        raise ValueError('Expected camera_orientation in state.npz or orientation.npz')
    return calibrate(rgb, depth, positions, quaternions, depth_clip=depth_clip,
                     robot_positions=robot_positions, camera_yaw=yaw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Directory containing rgb.npy, depth.npy and state.npz')
    parser.add_argument('--output', type=Path, required=True, help='Path for the JSON report')
    parser.add_argument('--depth-clip', type=float, default=1.0, help='Stored depth value that marks censoring')
    args = parser.parse_args()
    try:
        result = analyze(args.input, depth_clip=args.depth_clip)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
