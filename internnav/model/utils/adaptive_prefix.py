"""Fuse the mean DiT path with its previous prefix using measured ego motion."""

from dataclasses import dataclass, fields

import numpy as np

from internnav.model.utils.trajectory_selection import _prior_in_ego, _rotation


_BEARING_STATION_M = 0.5
_BEARING_ATTEMPTS = 8


@dataclass(frozen=True)
class AdaptivePrefixConfig:
    horizon_m: float = 0.9
    max_cross_track_m: float = 0.22
    max_blend: float = 0.78
    motion_scale_m: float = 0.26
    turn_scale_deg: float = 24.0
    disagreement_floor_m: float = 0.075
    spread_scale: float = 1.5
    cross_track_restore: float = 0.25
    bearing_limit_deg: float | None = None
    bearing_mode: str = 'scale'
    preserve_initial_turn: bool = False
    preserve_actions: int = 0
    reuse_gain: float = 1.0

    def __post_init__(self):
        for field in fields(self):
            name = field.name
            value = getattr(self, name)
            if name == 'preserve_actions':
                if type(value) is not int or not 0 <= value <= 4:
                    raise ValueError('preserve_actions must be an integer between 0 and 4')
                continue
            if name == 'preserve_initial_turn':
                if type(value) is not bool:
                    raise ValueError('preserve_initial_turn must be boolean')
                continue
            if name == 'bearing_mode':
                if value not in ('scale', 'rotate') or (value == 'rotate' and self.bearing_limit_deg is None):
                    raise ValueError('bearing_mode must be scale or rotate (with a bearing limit)')
                continue
            if name == "bearing_limit_deg" and value is None:
                continue
            if type(value) not in (float, int) or not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name in ("max_blend", "cross_track_restore", "reuse_gain"):
                if not 0 <= value <= 1:
                    raise ValueError(f"{name} must be between 0 and 1")
            elif name == "bearing_limit_deg":
                if not 0 <= value <= 180:
                    raise ValueError(f"{name} must be between 0 and 180")
            elif value <= 0:
                raise ValueError(f"{name} must be positive")


def _arc(path):
    return np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]


def _sample(path, arc, stations):
    return np.column_stack([np.interp(stations, arc, coordinate) for coordinate in path.T])


def _spread(candidates, stations):
    """Sample all proposals at matching arc lengths, clamping short ones to their endpoint."""
    finite = np.isfinite(candidates).all(axis=(1, 2)) & (candidates[:, 0] == 0).all(axis=1)
    paths = candidates[finite]
    if len(paths) < 2:
        return np.zeros(len(stations))
    lengths = np.linalg.norm(np.diff(paths, axis=1), axis=2)
    arcs = np.pad(lengths.cumsum(axis=1), ((0, 0), (1, 0))).astype(np.float64, copy=False)
    # Batched searchsorted(..., side='right') over the short (33-point) proposal axis.
    x = np.asarray(stations, dtype=np.float64)[None, :]
    hi = (arcs[:, :, None] <= x).sum(axis=1)
    lo = np.maximum(hi - 1, 0)
    hi = np.minimum(hi, paths.shape[1] - 1)
    rows = np.arange(len(paths))[:, None]
    start = arcs[rows, lo]
    delta = (arcs[rows, hi] - start)[..., None]
    left = paths[rows, lo].astype(np.float64, copy=False)
    slopes = np.divide(paths[rows, hi] - left, delta, out=np.zeros_like(left), where=delta > 0.)
    samples = left + slopes * (x - start)[..., None]
    center = np.median(samples, axis=0)
    return np.median(np.linalg.norm(samples - center, axis=-1), axis=0)


def _station_bearing(path, arc):
    if not np.isfinite(arc[-1]) or arc[-1] < _BEARING_STATION_M:
        return None
    chord = _sample(path, arc, [_BEARING_STATION_M])[0] - path[0]
    if not np.isfinite(chord).all() or np.linalg.norm(chord) <= 1e-6:
        return None
    return np.arctan2(chord[1], chord[0])


def _bearing_difference(path, bearing):
    candidate = _station_bearing(path, _arc(path))
    if candidate is None:
        return None
    return abs(np.rad2deg((candidate - bearing + np.pi) % (2 * np.pi) - np.pi))


def _limit_bearing(mean, distance, correction, blend, limit):
    bearing = _station_bearing(mean, distance)
    if bearing is None:
        return mean
    difference = _bearing_difference(blend, bearing)
    if difference is None:
        return mean
    if difference <= limit:
        return blend
    if limit == 0:
        return mean

    # Re-sample every trial: a different gain also moves its arc-length station.
    scale = limit / difference
    for _ in range(_BEARING_ATTEMPTS):
        candidate = mean + scale * correction
        difference = _bearing_difference(candidate, bearing)
        if difference is None:
            return mean
        if difference <= limit:
            return candidate
        scale *= 0.8
    return mean


def _rotate_prefix(mean, distance, blend, horizon, limit):
    """Lock the current command's bearing without attenuating the entire prefix.

    Rigidly rotate through the first vertex at or beyond the station. This keeps
    all preceding segment lengths, so the interpolated point rotates exactly.
    Fade the rotation out before the end of the correction horizon.
    """
    target = _station_bearing(mean, distance)
    arc = _arc(blend)
    proposed = _station_bearing(blend, arc)
    if target is None or proposed is None:
        return mean
    delta = (target - proposed + np.pi) % (2*np.pi) - np.pi
    excess = abs(delta) - np.deg2rad(limit)
    if excess <= 0:
        return blend
    end = np.searchsorted(arc, _BEARING_STATION_M)
    start = distance[end]
    if start >= horizon - 1e-6 or excess > np.pi/6:
        return mean
    t = np.clip((distance - start) / (horizon - start), 0., 1.)
    angle = np.copysign(excess, delta) * (1 - t*t*(3 - 2*t))
    c, s = np.cos(angle), np.sin(angle)
    x, y = blend.T
    result = np.column_stack((c*x - s*y, s*x + c*y))
    change = _bearing_difference(result, target)
    return result if change is not None and change <= limit + 1e-8 else mean


def initial_turn_ticks(path):
    """Count the 15-degree rotations at the first lookahead in traj_to_actions."""
    if path is None or np.linalg.norm(path[-1]-path[0]) <= .2:
        return None
    offset = path[min(4, len(path)-1)] - path[0]
    if np.linalg.norm(offset) < 1e-6:
        return None
    yaw = (np.arctan2(offset[1], offset[0])+np.pi) % (2*np.pi) - np.pi
    return int(round(yaw/np.deg2rad(15)))


def _keep_initial_turn(mean, distance, blend, limit):
    """Keep only a correction that preserves the quantized turn and any bearing cap."""
    target = initial_turn_ticks(mean)
    if target is None:
        return mean
    if initial_turn_ticks(blend) == target:
        return blend
    low, high = 0., 1.
    accepted = mean
    bearing = _station_bearing(mean, distance) if limit is not None else None
    for _ in range(_BEARING_ATTEMPTS):
        gain = (low + high)/2
        trial = mean + gain*(blend-mean)
        if initial_turn_ticks(trial) != target:
            high = gain
            continue
        if limit is not None:
            change = _bearing_difference(trial, bearing) if bearing is not None else None
            if change is None or change > limit + 1e-8:
                high = gain
                continue
        low, accepted = gain, trial
    return accepted


def command_block(path, count):
    """Preview the actual float32 delta export and discrete controller for a single mean path."""
    from .vln_utils import trajectory_to_discrete_actions_close_to_goal
    if type(count) is not int or not 1 <= count <= 4:
        raise ValueError('Expected a one-to-four-command block')
    # TrajectorySelector exports XY deltas at scale 4 as float32. traj_to_actions divides
    # by 4, cumulatively sums in float32, then stores positions in a float64 array.
    increments = (np.diff(path, axis=0) * 4.).astype(np.float32) / 4.
    emitted = np.zeros(path.shape, dtype=np.float64)
    emitted[1:] = increments.cumsum(axis=0)
    return trajectory_to_discrete_actions_close_to_goal(emitted, max_actions=count)


def _keep_block(mean, distance, blend, config):
    if np.array_equal(mean, blend):
        return mean
    count, limit = config.preserve_actions, config.bearing_limit_deg
    target = command_block(mean, count)
    if command_block(blend, count) == target:
        return blend
    bearing = _station_bearing(mean, distance) if limit is not None else None
    first = initial_turn_ticks(mean) if config.preserve_initial_turn else None
    # A quantized controller can be discontinuous. Only accept gains explicitly checked.
    low, high, accepted = 0., 1., mean
    for _ in range(_BEARING_ATTEMPTS):
        gain = (low + high)/2
        trial = mean + gain*(blend-mean)
        valid = command_block(trial, count) == target
        if valid and config.preserve_initial_turn:
            valid = initial_turn_ticks(trial) == first
        if valid and limit is not None:
            change = _bearing_difference(trial, bearing) if bearing is not None else None
            valid = change is not None and change <= limit + 1e-8
        if valid:
            low, accepted = gain, trial
        else:
            high = gain
    return accepted


def _gain_for_source(config, source, previous):
    """Use the full gain on a confirmed change of S2 plan, never on missing metadata."""
    if config.reuse_gain == 1.:
        return 1.
    if not isinstance(source, (int, np.integer)) or isinstance(source, bool) or source < 0:
        raise ValueError('reuse_gain requires a nonnegative integer S2 plan source')
    return config.reuse_gain if previous is None or source == previous else 1.


def blend_prefix(mean, candidates, pose, previous_world, previous_pose, config, *, min_length_m, max_step_m,
                 source_gain=1.):
    """Return an ego-frame mean path with a causal prefix correction.

    Paths contain forward/left metre coordinates and start at the origin. Poses
    contain world x/y in metres and yaw in radians. The caller supplies history
    from the immediately preceding observation, or resets it after a gap.
    """
    if previous_world is None or previous_pose is None or not config.max_blend or not source_gain:
        return mean
    prior = _prior_in_ego(previous_world, pose, config.max_cross_track_m)
    if prior is None:
        return mean
    old_path, old_arc, cursor = prior
    distance = _arc(mean)
    horizon = min(config.horizon_m, distance[-1], old_arc[-1] - cursor)
    if horizon <= 1e-6:
        return mean

    # Transport the prior to the measured origin so small tracking offsets
    # do not propagate into every subsequent plan.
    stations = horizon * np.array([0.15, 0.35, 0.60, 0.90])
    origin = _sample(old_path, old_arc, [cursor])[0]
    relative_distances = np.minimum(distance, horizon)
    lookahead = np.r_[stations, relative_distances]
    reference = _sample(old_path, old_arc, cursor + lookahead)
    restore = config.cross_track_restore * (1.0 - np.exp(-3.0 * lookahead / horizon))
    reference -= (1.0 - restore[:, None]) * origin

    disagreement = np.linalg.norm(reference[:len(stations)] - _sample(mean, distance, stations), axis=1)
    spread = _spread(candidates, stations)
    tolerance = config.disagreement_floor_m + config.spread_scale * spread
    # Agreement on the immediate trajectory matters more than agreement
    # beyond it, where the new plan may already respond to a turn.
    normalized = disagreement / tolerance
    near_disagreement = float(np.average(normalized, weights=[4, 3, 2, 1]))
    local_disagreement = np.interp(relative_distances, np.r_[0.0, stations], np.r_[0.0, normalized])
    prior_support = 1.0 / (1.0 + (0.6 * near_disagreement + 0.4 * local_disagreement) ** 2)

    travel = np.linalg.norm(pose[:2] - previous_pose[:2])
    yaw_delta = (pose[2] - previous_pose[2] + np.pi) % (2 * np.pi) - np.pi
    motion_support = np.exp(-0.5 * ((travel / config.motion_scale_m) ** 2
                                   + (np.rad2deg(yaw_delta) / config.turn_scale_deg) ** 2))
    track_support = 1.0 - (np.linalg.norm(origin) / config.max_cross_track_m) ** 2
    fade = np.clip((1.0 - distance / horizon) / 0.75, 0.0, 1.0)
    taper = fade**2 * (3.0 - 2.0 * fade)
    gain = config.max_blend * source_gain * motion_support * max(0.0, track_support) * prior_support * taper
    correction = gain[:, None] * (reference[len(stations):] - mean)
    blend = mean + correction
    if config.bearing_mode == 'rotate':
        blend = _rotate_prefix(mean, distance, blend, horizon, config.bearing_limit_deg)
    elif config.bearing_limit_deg is not None:
        blend = _limit_bearing(mean, distance, correction, blend, config.bearing_limit_deg)
    if config.preserve_initial_turn:
        blend = _keep_initial_turn(mean, distance, blend, config.bearing_limit_deg)
    if config.preserve_actions:
        blend = _keep_block(mean, distance, blend, config)
    steps = np.linalg.norm(np.diff(blend, axis=0), axis=1)
    if steps.max() <= max_step_m and steps.sum() >= min_length_m:
        return blend
    return mean


class AdaptivePrefix:
    """Keep the last emitted path for the next RGB observation within a route."""

    def __init__(self, config=None, *, min_length_m=0.05, max_step_m=0.5):
        self.config = config if config is not None else AdaptivePrefixConfig()
        self.min_length_m = min_length_m
        self.max_step_m = max_step_m
        self.reset()

    def reset(self):
        self.previous_world = None
        self.previous_pose = None
        self.previous_source = None

    def choose(self, candidates, pose, *, mean=None, plan_source=None):
        """Accept metre-valued candidates and optionally their precomputed mean."""
        candidates = np.asarray(candidates, dtype=np.float64)
        if candidates.ndim != 3 or candidates.shape[0] < 1 or candidates.shape[1] < 2 or candidates.shape[2] != 2:
            raise ValueError("Expected [candidate, waypoint, 2] paths anchored at the origin")
        pose = np.asarray(pose, dtype=np.float64)
        if pose.shape != (3,) or not np.isfinite(pose).all():
            self.reset()
            return None
        if mean is None:
            with np.errstate(invalid="ignore", over="ignore"):
                mean = candidates.mean(axis=0)
        else:
            mean = np.asarray(mean, dtype=np.float64)
        if mean.shape != candidates.shape[1:]:
            raise ValueError("The mean must have the same waypoint shape as the candidates")
        if not np.isfinite(mean).all() or (mean[0] != 0).any():
            self.reset()
            return None

        gain = _gain_for_source(self.config, plan_source, self.previous_source)
        chosen = blend_prefix(mean, candidates, pose, self.previous_world, self.previous_pose, self.config,
                              min_length_m=self.min_length_m, max_step_m=self.max_step_m, source_gain=gain)
        length = _arc(chosen)[-1]
        if np.isfinite(length) and length >= self.min_length_m:
            self.previous_world = chosen @ _rotation(pose[2]).T + pose[:2]
            self.previous_pose = pose.copy()
            self.previous_source = plan_source
        else:
            self.reset()
        return chosen
