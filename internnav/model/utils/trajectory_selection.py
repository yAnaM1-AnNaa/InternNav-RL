"""Episode-local candidate selection for NextDiT, using metre-valued forward/left paths."""

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


_PATCH_GRID = (16, 16)
_TOKEN_DIM = 384
_XY_SCALE = 4.0


class PatchHead(nn.Sequential):
    """Predict one normalized STEPP cost for each DualVLN RGB token."""

    def __init__(self, hidden_dim):
        super().__init__(nn.Linear(_TOKEN_DIM, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1), nn.Sigmoid())


def _rotation(yaw):
    cos, sin = np.cos(yaw), np.sin(yaw)
    return np.array([[cos, -sin], [sin, cos]])


def _number(settings, name, default, *, minimum, maximum, open_minimum=False):
    value = settings.get(name, default)
    if (type(value) not in (int, float) or not np.isfinite(value)
            or value < minimum or value > maximum or (open_minimum and value == minimum)):
        raise ValueError(f"Invalid trajectory configuration value for {name}: {value!r}")
    return float(value)


def _positive_int(settings, name, maximum):
    value = settings.get(name)
    if value is not None and (type(value) is not int or not 1 <= value <= maximum):
        raise ValueError(f"{name} must be an integer between 1 and {maximum}")
    return value


@dataclass(frozen=True)
class _Continuity:
    horizon_m: float
    max_cross_track_m: float
    weight: float
    blend: float


@dataclass(frozen=True)
class _Risk:
    projection: np.ndarray
    threshold: float
    offsets: np.ndarray
    horizon_m: float
    step_m: float
    max_unknown_fraction: float
    weight: float
    unknown_weight: float
    strict_above: bool = False

    def rejects(self, peak):
        return peak > self.threshold if self.strict_above else peak >= self.threshold


def _prior_in_ego(world_path, pose, max_cross_track_m):
    """Return a polyline, its cumulative distances and ego's arc-length position."""
    local = (world_path - pose[:2]) @ _rotation(pose[2])
    local = local[np.r_[True, np.linalg.norm(np.diff(local, axis=0), axis=1) > 1e-6]]
    if len(local) < 2:
        return None
    segments = np.diff(local, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    fractions = np.clip(-(local[:-1] * segments).sum(axis=1) / lengths**2, 0, 1)
    closest = local[:-1] + fractions[:, None] * segments
    errors = np.linalg.norm(closest, axis=1)
    # At a crossing prefer the later segment among those equally close to ego.
    index = len(errors) - 1 - int(errors[::-1].argmin())
    if errors[index] > max_cross_track_m:
        return None
    arc = np.r_[0., lengths.cumsum()]
    cursor = arc[index] + fractions[index] * lengths[index]
    if arc[-1] - cursor <= 1e-6:
        return None
    return local, arc, cursor


def _aligned_prefix(paths, prior, horizon_m):
    local, arc, cursor = prior
    distance = np.pad(np.linalg.norm(np.diff(paths, axis=1), axis=-1).cumsum(axis=1), ((0, 0), (1, 0)))
    # Fade near the end of the old path as well as at the configured continuity horizon.
    length = min(horizon_m, arc[-1] - cursor)
    weights = np.clip(1.0 - distance / length, 0.0, 1.0) ** 2
    shifted_arc = cursor + distance
    reference = np.stack([np.interp(shifted_arc, arc, coordinate) for coordinate in local.T], axis=-1)
    # Start at the measured pose and converge back onto the old world path over distance.
    reference -= reference[:, :1, :] * np.exp(-3 * distance[..., None] / length)
    return reference, weights


def _cap_at_distance(path, horizon_m):
    distances = np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=-1).cumsum()]
    if distances[-1] <= horizon_m:
        return path, False
    locations = np.minimum(distances, horizon_m)
    return np.stack([np.interp(locations, distances, coordinate) for coordinate in path.T], axis=-1), True


def _load_patch_head(path, device):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if (weights.get("model") != "PatchHead" or weights.get("token_dim") != _TOKEN_DIM
            or tuple(weights.get("grid", ())) != _PATCH_GRID):
        raise ValueError("Expected a DualVLN STEPP 16x16 PatchHead checkpoint")
    hidden = _positive_int(weights, "hidden_dim", 4096)
    if hidden is None:
        raise ValueError("PatchHead checkpoint is missing hidden_dim")
    with torch.random.fork_rng(devices=[]):
        head = PatchHead(hidden)
    head.load_state_dict(weights["state_dict"])
    head = head.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    return head, weights.get("threshold")


class _FusedRisk(nn.Module):
    """Fuse frozen Sys1 reconstruction and proxy-head scores on the development floor distribution."""

    def __init__(self, patch, direct, distributions):
        super().__init__()
        self.patch, self.direct = patch, direct
        self.ground = tuple(np.asarray(distributions[name + '_ground_sorted'], dtype=np.float64)
                            for name in ('student', 'direct_stepp'))

    @torch.no_grad()
    def forward(self, tokens):
        from .risk_calibration import fusion_score

        pair = torch.cat((self.patch(tokens), self.direct(tokens)), dim=-1).detach().cpu().numpy()
        if not np.isfinite(pair).all():
            return torch.full((*tokens.shape[:-1], 1), torch.nan, dtype=torch.float64)
        # Projection and candidate scoring already run on CPU. Transfer both heads once.
        values = fusion_score(pair[..., 0], pair[..., 1], *self.ground)
        return torch.from_numpy(np.asarray(values, dtype=np.float64)[..., None])


def _calibrated_head(base_dir, config, device):
    from .direct_stepp import load_direct_stepp
    from .risk_calibration import load_risk_calibration

    for field in ('calibration', 'direct_head'):
        if not isinstance(config.get(field), str) or not config[field]:
            raise ValueError(f'Fused risk requires {field}')
    if 'threshold' in config:
        raise ValueError('Fused risk uses only the development calibration threshold')
    calibration = load_risk_calibration(base_dir / config['calibration'])
    paths = dict(student=base_dir / config['head'], direct_stepp=base_dir / config['direct_head'])
    for name, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != calibration['checkpoint_sha256'][name]:
            raise ValueError(f'Wrong checkpoint for risk calibration: {name}')
    patch, _ = _load_patch_head(paths['student'], device)
    direct = load_direct_stepp(paths['direct_stepp'], device)
    head = _FusedRisk(patch, direct, calibration['fusion']).eval()
    return head, calibration['thresholds']['fused']


def _head_and_risk(config, base_dir, device):
    checkpoint = config.get("head")
    if not isinstance(checkpoint, str) or not checkpoint:
        raise ValueError("STEPP risk requires a head checkpoint path")
    kind = config.get("head_type", "patch")
    if kind == "stepp_reconstruction":
        from .direct_stepp import load_direct_stepp
        head = load_direct_stepp(base_dir / checkpoint, device)
        # This checkpoint predicts token vectors, not calibrated risk probabilities.
        # Require an explicit cost threshold whenever this backend is selected.
        default_threshold = None
    elif kind == "calibrated_fusion":
        head, default_threshold = _calibrated_head(base_dir, config, device)
    elif kind == "patch":
        head, default_threshold = _load_patch_head(base_dir / checkpoint, device)
    else:
        raise ValueError("Unknown risk head_type")
    threshold = _number(config, "threshold", default_threshold, minimum=0, maximum=1,
                        open_minimum=kind != "calibrated_fusion")
    radius = _number(config, "radius_m", None, minimum=0, maximum=2, open_minimum=True)
    projection = np.asarray(config.get("ground_to_patch"), dtype=np.float64)
    if projection.shape != (3, 3) or not np.isfinite(projection).all() or np.linalg.matrix_rank(projection) != 3:
        raise ValueError("ground_to_patch must be a finite full-rank 3x3 calibration matrix")
    projection /= np.linalg.norm(projection[2])
    angles = np.arange(16) * (2 * np.pi / 16)
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    offsets = np.vstack((np.zeros((1, 2)), 0.5 * radius * directions[::2], radius * directions))
    risk = _Risk(
        projection=projection,
        threshold=threshold,
        strict_above=kind == "calibrated_fusion",
        offsets=offsets,
        horizon_m=_number(config, "horizon_m", None, minimum=0.05, maximum=10),
        step_m=_number(config, "step_m", 0.05, minimum=0.01, maximum=0.1),
        max_unknown_fraction=_number(config, "max_unknown_fraction", None, minimum=0, maximum=1),
        weight=_number(config, "weight", 2.0, minimum=0, maximum=100),
        unknown_weight=_number(config, "unknown_weight", 1.0, minimum=0, maximum=100),
    )
    if risk.max_unknown_fraction == 1:
        raise ValueError("max_unknown_fraction must be below 1")
    return head, risk


class TrajectorySelector:
    """Score proposals and keep the last accepted path in world coordinates."""

    @classmethod
    def from_environment(cls, device):
        config = os.getenv("INTERNVL_TRAJECTORY_CONFIG")
        return cls.from_file(config, device) if config else None

    @classmethod
    def from_file(cls, config_path, device):
        path = Path(config_path)
        config = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_settings(config, device, base_dir=path.parent)

    @classmethod
    def from_settings(cls, config, device, *, base_dir=Path(".")):
        if not isinstance(config, dict):
            raise ValueError("Expected a JSON trajectory configuration object")
        for option in ("risk", "continuity", "adaptive_prefix"):
            if option in config and not isinstance(config[option], dict):
                raise ValueError(f"{option} must be a configuration object")
        risk_config = config.get("risk")
        continuity_config = config.get("continuity")
        adaptive_config = config.get("adaptive_prefix")
        if adaptive_config is not None and continuity_config is not None:
            raise ValueError("Choose only one continuity method")
        if risk_config is None and continuity_config is None and adaptive_config is None:
            return None
        selector = cls()
        selector.samples = _positive_int(config, "samples", 128)
        selector.steps = _positive_int(config, "steps", 100)
        if risk_config is not None:
            selector.head, selector.risk = _head_and_risk(risk_config, Path(base_dir), device)
            history = _number(risk_config, 'static_history_s', 0, minimum=0, maximum=2)
            if history:
                from .static_risk_memory import StaticRiskMemory
                selector.static_memory = StaticRiskMemory(history)
        if continuity_config is not None:
            selector.continuity = _Continuity(
                horizon_m=_number(continuity_config, "horizon_m", 1.0, minimum=0.05, maximum=10),
                max_cross_track_m=_number(continuity_config, "max_cross_track_m", 0.4, minimum=0, maximum=2),
                weight=_number(continuity_config, "weight", 2.0, minimum=0, maximum=100),
                blend=_number(continuity_config, "blend", 0.5, minimum=0, maximum=1),
            )
        selector.min_length_m = _number(config, "min_length_m", 0.05, minimum=0, maximum=1)
        selector.max_step_m = _number(config, "max_step_m", 0.5, minimum=0.05, maximum=5)
        if adaptive_config is not None:
            from .adaptive_prefix import AdaptivePrefixConfig
            try:
                selector.adaptive = AdaptivePrefixConfig(**adaptive_config)
            except TypeError as error:
                raise ValueError("Invalid adaptive_prefix settings") from error
        return selector

    def __init__(self):
        self.head = None
        self.risk = None
        self.continuity = None
        self.adaptive = None
        self.static_memory = None
        self.samples = self.steps = None
        self.min_length_m = 0.05
        self.max_step_m = 0.5
        self.reset()

    @property
    def needs_plan_source(self):
        return self.adaptive is not None and self.adaptive.reuse_gain != 1.

    def reset(self):
        if self.static_memory is not None:
            self.static_memory.reset()
        self.previous_pose = None
        self.previous_source = None
        self.previous = None
        self._current_grid = None
        self.stats = {}

    def block(self, reason, **details):
        if self.static_memory is not None and reason != 'no_risk_admissible_candidate':
            self.static_memory.reset()
        self.previous_pose = None
        self.previous_source = None
        self.previous = None
        self._current_grid = None
        self.stats = {"blocked": True, "reason": reason, **details}
        return None

    def _risk_metrics(self, paths, grid, valid_patches=None):
        """Sample the swept footprint through the current calibrated scoring horizon."""
        risk = self.risk
        end = np.linalg.norm(np.diff(paths, axis=1), axis=-1).cumsum(axis=1)
        path_distances = np.pad(end, ((0, 0), (1, 0)))
        horizon = np.minimum(end[:, -1], risk.horizon_m)
        stations = np.arange(int(np.ceil(risk.horizon_m / risk.step_m)) + 1) * risk.step_m
        distances = np.minimum(stations[None, :], horizon[:, None])
        # Keep every station before the end and a single sample at the end.
        active = np.column_stack(
            (np.ones(len(paths), dtype=bool), stations[:-1] < horizon[:, None])
        )
        centers = np.array([
            np.stack([np.interp(values, arc, axis) for axis in path.T], axis=-1)
            for values, arc, path in zip(distances, path_distances, paths)
        ])
        ground = centers[:, :, None, :] + risk.offsets
        uvw = ground @ risk.projection[:, :2].T + risk.projection[:, 2]
        depth = uvw[..., 2]
        visible = depth > 1e-8
        uv = uvw[..., :2] / np.where(visible[..., None], depth[..., None], 1.0)
        visible &= ((uv >= 0) & (uv < _PATCH_GRID[0])).all(axis=-1)
        visible &= active[..., None]
        column, row = np.moveaxis(uv.clip(0, _PATCH_GRID[0] - 1).astype(int), -1, 0)
        if valid_patches is not None:
            visible &= valid_patches[row, column]
        measured = np.where(visible, grid[row, column], 0.0)
        # A valid_patches argument marks a separate annotation grid. Do not
        # mix stored model scores into independent ground-truth measurements.
        if self.static_memory is not None and valid_patches is None:
            missing = active[..., None] & ~visible
            scores, recovered = self.static_memory.recover(ground[missing], time.monotonic())
            measured[missing] = scores
            visible[missing] = recovered
        measured_count = visible.sum(axis=(1, 2))
        peak = measured.max(axis=(1, 2))
        mean = measured.sum(axis=(1, 2)) / measured_count.clip(min=1)
        unknown = 1.0 - measured_count / (active.sum(axis=1) * len(risk.offsets))
        return peak, mean, unknown

    def choose(self, paths, pose=None, grid=None, *, plan_source=None):
        paths = np.asarray(paths, dtype=np.float64)
        if paths.ndim != 3 or paths.shape[-1] != 2 or paths.shape[1] < 2:
            raise ValueError("Expected [candidate, waypoint, 2] paths anchored at the origin")
        if self.continuity is not None or self.adaptive is not None or self.static_memory is not None:
            try:
                pose = np.asarray(pose, dtype=np.float64)
            except (TypeError, ValueError):
                return self.block("missing_or_invalid_pose")
            if pose.shape != (3,) or not np.isfinite(pose).all():
                return self.block("missing_or_invalid_pose")
        if self.risk is not None:
            if grid is None:
                return self.block("missing_risk_grid")
            grid = np.asarray(grid)
            if grid.shape != _PATCH_GRID or not np.isfinite(grid).all() or ((grid < 0) | (grid > 1)).any():
                return self.block("invalid_risk_grid")
            if self.static_memory is not None:
                self.static_memory.observe(pose, self.risk.projection, grid, time.monotonic())
        valid = np.isfinite(paths).all(axis=(1, 2)) & (paths[:, 0] == 0).all(axis=1)
        lengths = np.linalg.norm(np.diff(paths, axis=1), axis=-1)
        valid &= (lengths.max(axis=1) <= self.max_step_m) & (lengths.sum(axis=1) >= self.min_length_m)
        candidates = np.flatnonzero(valid)
        if len(candidates) == 0:
            return self.block("no_valid_candidate", samples=len(paths), valid=0, admissible=0)
        proposals = paths[candidates]
        details = {"samples": len(paths), "valid": len(proposals)}
        if self.risk is not None:
            peak, mean, unknown = self._risk_metrics(proposals, grid)
            high_risk = self.risk.rejects(peak)
            uncovered = unknown > self.risk.max_unknown_fraction
            allowed = ~high_risk & ~uncovered
            details.update(high_risk=int(high_risk.sum()), insufficient_coverage=int(uncovered.sum()))
            if not allowed.any():
                return self.block("no_risk_admissible_candidate", **details, admissible=0)
            candidates, proposals = candidates[allowed], proposals[allowed]
            peak, mean, unknown = peak[allowed], mean[allowed], unknown[allowed]
        details["admissible"] = len(proposals)

        if self.adaptive is not None:
            from .adaptive_prefix import _gain_for_source, blend_prefix

            # Risk gating applies both to individual paths and to the proposed
            # average. Two clear paths may pass on opposite sides of an obstacle.
            center = proposals.mean(axis=0)
            gain = _gain_for_source(self.adaptive, plan_source, self.previous_source)
            fused = blend_prefix(center, proposals, pose, self.previous, self.previous_pose, self.adaptive,
                                 min_length_m=self.min_length_m, max_step_m=self.max_step_m, source_gain=gain)
            lengths = np.linalg.norm(np.diff(fused, axis=0), axis=1)
            safe = lengths.max() <= self.max_step_m and lengths.sum() >= self.min_length_m
            p = m = u = None
            if safe and self.risk is not None:
                p, m, u = (float(v[0]) for v in self._risk_metrics(fused[None], grid))
                safe = (not self.risk.rejects(p) and u <= self.risk.max_unknown_fraction
                        and p <= float(peak.max()) and m <= float(mean.max()))
            if safe:
                truncated = False
                if self.risk is not None:
                    fused, truncated = _cap_at_distance(fused, self.risk.horizon_m)
                self.previous = fused @ _rotation(pose[2]).T + pose[:2]
                self.previous_pose = pose.copy()
                if self.needs_plan_source:
                    details.update(plan_source=int(plan_source), source_gain=gain)
                self.previous_source = plan_source
                self._current_grid = grid if self.risk is not None else None
                self.stats = dict(blocked=False, reason=None, selected=None, adaptive_prefix=True,
                                  blended=not np.array_equal(center, fused), truncated=truncated,
                                  prefix_error_m=None, peak_risk=p, mean_risk=m, unknown_fraction=u, **details)
                return fused
            details["adaptive_fallback"] = True

        # The medoid preference compares only admissible proposals, avoiding an average across routes.
        cost = np.linalg.norm(proposals[:, None] - proposals[None], axis=-1).mean(axis=(1, 2))
        curvature = np.linalg.norm(np.diff(proposals, n=2, axis=1), axis=-1)
        if curvature.shape[1]:
            cost += 0.2 * curvature.mean(axis=1)

        prior = None
        if self.continuity is not None and self.previous is not None:
            prior = _prior_in_ego(self.previous, pose, self.continuity.max_cross_track_m)
        if prior is not None:
            reference, weights = _aligned_prefix(proposals, prior, self.continuity.horizon_m)
            weights[:, 0] = 0
            error = np.linalg.norm(reference - proposals, axis=-1)
            total_weight = weights.sum(axis=1)
            disagreement = (weights * error).sum(axis=1) / total_weight.clip(min=1e-9)
            # Proposals without matching stations lack continuity evidence.
            disagreement[total_weight == 0] = np.inf
            if np.isfinite(disagreement).any() and self.continuity.weight:
                missing_penalty = disagreement[np.isfinite(disagreement)].max()
                cost += self.continuity.weight * np.minimum(disagreement, missing_penalty)
        if self.risk is not None:
            cost += self.risk.weight * (peak + mean) + self.risk.unknown_weight * unknown

        selected = int(cost.argmin())
        chosen = proposals[selected]
        blended = False
        prefix_error = None
        if prior is not None and np.isfinite(disagreement[selected]):
            prefix_error = float(disagreement[selected])
            gain = self.continuity.blend * weights[selected, :, None]
            if gain.any():
                blend = chosen + gain * (reference[selected] - chosen)
                step = np.linalg.norm(np.diff(blend, axis=0), axis=-1)
                blend_allowed = step.max() <= self.max_step_m and step.sum() >= self.min_length_m
                if blend_allowed and self.risk is not None:
                    new_peak, new_mean, new_unknown = (result[0] for result in self._risk_metrics(blend[None], grid))
                    blend_allowed = (
                        not self.risk.rejects(new_peak) and new_peak <= peak[selected]
                        and new_mean <= mean[selected] and new_unknown <= unknown[selected]
                    )
                    if blend_allowed:
                        peak[selected], mean[selected], unknown[selected] = new_peak, new_mean, new_unknown
                if blend_allowed and not np.array_equal(blend, chosen):
                    chosen, blended = blend, True
                    error = np.linalg.norm(reference[selected] - chosen, axis=-1)
                    prefix_error = float(np.average(error, weights=weights[selected]))
        truncated = False
        if self.risk is not None:
            chosen, truncated = _cap_at_distance(chosen, self.risk.horizon_m)
        if self.continuity is not None or self.adaptive is not None:
            self.previous_pose = pose.copy()
            self.previous = chosen @ _rotation(pose[2]).T + pose[:2]
        self._current_grid = grid if self.risk is not None else None
        self.stats = {
            "blocked": False,
            "reason": None,
            "selected": int(candidates[selected]),
            "blended": blended,
            "truncated": truncated,
            "prefix_error_m": prefix_error,
            "peak_risk": float(peak[selected]) if self.risk is not None else None,
            "mean_risk": float(mean[selected]) if self.risk is not None else None,
            "unknown_fraction": float(unknown[selected]) if self.risk is not None else None,
            **details,
        }
        return chosen

    def check_execution_path(self, points):
        """Check a controller's actual first segment after action quantization."""
        if self.risk is None:
            return True
        if self._current_grid is None:
            self.block("missing_execution_risk_grid")
            return False
        points = np.asarray(points, dtype=np.float64)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
                or not np.isfinite(points).all() or (points[0] != 0).any()):
            self.block("invalid_execution_path")
            return False
        if np.linalg.norm(np.diff(points, axis=0), axis=-1).sum() > self.risk.horizon_m:
            self.block("execution_path_outside_risk_horizon")
            return False
        peak, _, unknown = self._risk_metrics(points[None], self._current_grid)
        self.stats.update(execution_peak_risk=float(peak[0]), execution_unknown_fraction=float(unknown[0]))
        if self.risk.rejects(peak[0]) or unknown[0] > self.risk.max_unknown_fraction:
            details = {key: value for key, value in self.stats.items() if key not in {"blocked", "reason"}}
            self.block("execution_path_rejected", **details)
            return False
        return True

    @torch.no_grad()
    def predict_grid(self, tokens):
        if self.head is None or tokens is None or tokens.shape != (int(np.prod(_PATCH_GRID)), _TOKEN_DIM):
            return None
        head_input = tokens.to(device=next(self.head.parameters()).device, dtype=torch.float32)
        with torch.autocast(head_input.device.type, enabled=False):
            return self.head(head_input).reshape(_PATCH_GRID).cpu().numpy()

    @torch.no_grad()
    def select(self, deltas, tokens, pose, *, plan_source=None):
        if deltas.ndim != 3 or deltas.shape[-1] != 3:
            raise ValueError("Expected DiT proposals of shape [sample, step, 3]")
        grid = self.predict_grid(tokens)
        if self.head is not None and grid is None:
            return self.block("missing_or_invalid_risk_tokens")
        proposals = deltas.detach().float().cpu().numpy()
        # Training stores four times each XY increment and the relative tangent-angle increment.
        paths = np.pad((proposals[..., :2].astype(np.float64) / _XY_SCALE).cumsum(axis=1), ((0, 0), (1, 0), (0, 0)))
        paths[~np.isfinite(proposals).all(axis=(1, 2))] = np.nan
        chosen = self.choose(paths, pose, grid, plan_source=plan_source)
        if chosen is None:
            return None
        if self.stats["selected"] is None or self.stats["blended"] or self.stats["truncated"]:
            steps = np.diff(chosen, axis=0)
            moving = np.linalg.norm(steps, axis=1) > 1e-6
            heading = np.arctan2(steps[:, 1], steps[:, 0])
            # Preserve the last known heading while the path is stationary.
            last_moving = np.maximum.accumulate(np.where(moving, np.arange(len(steps)) + 1, 0))
            headings = np.r_[0.0, heading][last_moving]
            turns = (np.diff(headings, prepend=0.0) + np.pi) % (2 * np.pi) - np.pi
            output = np.column_stack((_XY_SCALE * steps, turns))
            result = torch.as_tensor(output, device=deltas.device, dtype=torch.float32)
        else:
            result = deltas[self.stats["selected"]].detach().clone()
        return result.unsqueeze(0)
