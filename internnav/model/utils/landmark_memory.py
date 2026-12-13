"""Small online keyframe bank. Only features of past camera observations are retained."""
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class View:
    frame: object
    appearance: np.ndarray
    xy: np.ndarray
    orientation: np.ndarray
    usable_pose: bool


def _view(frame, pose):
    if isinstance(frame.image, Image.Image):
        thumb = frame.image.resize((8, 6), Image.Resampling.BILINEAR).convert('RGB')
        appearance = np.asarray(thumb, dtype=np.float32).reshape(-1) / 255.
    else:
        appearance = np.zeros(144, dtype=np.float32)
    try:
        v = np.asarray(pose, dtype=float)
    except (ValueError, TypeError):
        v = np.empty(0)
    if v.shape == (3,) and np.isfinite(v).all():
        return View(frame, appearance, v[:2].copy(), np.array([np.cos(v[2]), np.sin(v[2])]), True)
    return View(frame, appearance, np.zeros(2), np.zeros(2), False)


def _distances(views):
    """Appearance, displacement and angle each have bounded influence. Pose can be absent."""
    valid = np.array([v.usable_pose for v in views])
    xy = np.stack([v.xy for v in views])
    u = np.stack([v.orientation for v in views])
    rgb = np.stack([v.appearance for v in views])
    displacement = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    rotation = (1 - np.clip(u @ u.T, -1., 1.)) / 2
    # Pairwise RMS, without an N by N by pixels temporary.
    norms = np.sum(np.square(rgb), axis=1)
    rms = np.sqrt(np.maximum(0., norms[:, None] + norms[None] - 2 * (rgb @ rgb.T)) / rgb.shape[1])
    geometry = displacement / (displacement + 2.) + 0.5 * rotation
    return np.minimum(1., 3 * rms) + np.where(valid[:, None] & valid[None], geometry, 0.)


def age_weights(weights, score, ages):
    """Mix full-history utility with utility of retrieving genuinely old observations."""
    matrix = np.asarray(score, dtype=float)
    mass = np.asarray(weights, dtype=float)
    if (mass.shape != (len(ages),) or matrix.shape != (len(ages), len(ages))
            or not len(ages) or not np.all((mass > 0) & np.isfinite(mass))
            or not np.isfinite(matrix).all() or min(ages) < 0):
        raise ValueError('Expected valid ages and a square, positive-mass facility problem')
    all_share = 1.
    rows, objectives = [], []
    for age in (32, 64):
        active = np.asarray(ages) >= age
        if active.any():
            rows.append(.25*mass[active]/mass[active].sum())
            objectives.append(matrix[active]*active[None, :])
            all_share -= .25
    return np.concatenate([all_share*mass/mass.sum(), *rows]), np.vstack([matrix, *objectives])


def improve_selection(weights, score, chosen, fixed):
    """At most three best improvements. Keep the pinned prefix of the selection unchanged."""
    selected = list(chosen)
    if not 1 <= fixed <= len(selected) or len(set(selected)) != len(selected):
        raise ValueError('Refinement needs distinct starting frames and at least one pinned view')
    if fixed == len(selected):
        return selected
    for _ in range(3):
        baseline = float(weights @ score[:, selected].max(axis=1))
        best, swap = baseline, None
        for i in range(fixed, len(selected)):
            rest = selected[:i]+selected[i+1:]
            held = score[:, rest].max(axis=1)
            values = weights @ np.maximum(held[:, None], score)
            values[selected] = -np.inf
            index = int(np.argmax(values))
            if values[index] > best+1.e-12:
                best = float(values[index])
                swap = i, index
        if swap is None:
            break
        selected[swap[0]] = swap[1]
    return selected


class LandmarkMemory:
    """Retain a spatially and visually diverse subset, plus recent subtask boundaries."""
    def __init__(self, capacity=24, *, coverage=False, keep_start=False, refine=False, match_age=False,
                 guard=False):
        if capacity < 6:
            raise ValueError('Landmark capacity must be at least six')
        self.capacity = capacity
        self.coverage = coverage
        self.keep_start = keep_start
        self.guard = guard
        if guard and (not match_age or capacity > 24):
            raise ValueError('Guarded retrieval requires age weighting with at most 24 images')
        self.refine = refine
        self.match_age = match_age
        if (refine and not coverage) or (match_age and not refine):
            raise ValueError('Age matching requires refined coverage')
        self.views = []
        self.mass = []
        self.boundaries = []

    def boundary(self):
        if self.views:
            frame_id = self.views[-1].frame.frame_id
            if not self.boundaries or self.boundaries[-1] != frame_id:
                self.boundaries = (self.boundaries + [frame_id])[-3:]

    def add(self, frame, pose):
        self.views.append(_view(frame, pose))
        self.mass.append(1)
        if len(self.views) <= self.capacity:
            return
        d = _distances(self.views)
        np.fill_diagonal(d, np.inf)
        utility = d.min(axis=1)
        if self.coverage:
            # Each observation represents itself and the neighbours merged into it.
            utility *= np.sqrt(self.mass)
        # Protect the start, the last two frames and up to three transitions.
        for i, view in enumerate(self.views):
            if i == 0 or i >= len(self.views)-2 or view.frame.frame_id in self.boundaries:
                utility[i] = np.inf
        remove = int(np.argmin(utility))
        self.mass[int(d[remove].argmin())] += self.mass[remove]
        del self.mass[remove]
        del self.views[remove]

    def _representatives(self, source, selected, budget, current_index=None):
        """Greedy facility location over a bounded, weighted sample of past observations."""
        mass = {v.frame.frame_id: n for v, n in zip(self.views, self.mass)}
        weights = np.array([mass.get(v.frame.frame_id, 1) for v in source])
        valid = np.array([v.usable_pose for v in source])
        xy = np.stack([v.xy for v in source])
        axis = np.stack([v.orientation for v in source])
        image = np.stack([v.appearance for v in source])
        norm = np.sum(np.square(image), axis=1)
        mse = np.maximum(0., norm[:, None]+norm[None]-2*(image @ image.T)) / image.shape[1]
        appearance = np.exp(-mse / (2 * 0.14**2))
        displacement = np.linalg.norm(xy[:, None]-xy[None], axis=-1)
        angle = np.arccos(np.clip(axis @ axis.T, -1., 1.))
        geometry = 1. / (1. + displacement**4 + (angle / (np.pi/4))**4)
        score = np.where(valid[:, None] & valid[None], 0.75*geometry + 0.25*appearance, appearance)
        fixed = len(selected)
        if self.match_age:
            ages = [current_index-v.frame.history_index for v in source]
            age_w, age_score = age_weights(weights, score, ages)
            if not self.guard:
                weights, score = age_w, age_score
        covered = score[:, selected].max(axis=1)
        while len(selected) < budget:
            gain = weights @ np.maximum(0., score - covered[:, None])
            gain[selected] = -1.
            best = int(np.argmax(gain))
            selected.append(best)
            covered = np.maximum(covered, score[:, best])
        if self.guard:
            from .guarded_selection import guarded_selection
            selected = guarded_selection(weights, score, age_w, age_score, selected, fixed)
        elif self.refine:
            selected = improve_selection(weights, score, selected, fixed)
        return [source[i].frame for i in sorted(selected)]

    def select(self, current, anchor, count):
        """Fill the fixed input budget by farthest-first coverage, always in time order."""
        source = [v for v in self.views if v.frame.frame_id < current.frame_id]
        pinned = [] if anchor is None or anchor.frame_id >= current.frame_id else [anchor]
        budget = min(5, max(0, count) + len(pinned))
        if not source or budget <= len(pinned):
            return pinned
        if pinned and all(v.frame is not anchor for v in source):
            source.append(_view(anchor, None))
            source.sort(key=lambda v: v.frame.frame_id)
        if len(source) <= budget:
            return [v.frame for v in source]
        selected = []
        keys = [v.frame.frame_id for v in source]
        if pinned:
            selected.append(keys.index(anchor.frame_id))
        # Preserve the nearest past frame and the most recent completed subtask.
        required = [len(keys)-1, *[keys.index(k) for k in self.boundaries[-1:] if k in keys]]
        if not self.coverage or (self.keep_start and not pinned):
            # A live waypoint anchor takes priority. Without one, distant starts can be
            # underrepresented when the agent spent a long time near the current location.
            required.append(0)
        for index in required:
            if index not in selected and len(selected) < budget:
                selected.append(index)
        if self.coverage:
            at = current.history_index if self.match_age else None
            return self._representatives(source, selected, budget, at)
        if len(selected) < budget:
            d = _distances(source)
            times = np.asarray(keys, dtype=np.float64)
            d += 0.15 * np.abs(times[:, None] - times[None]) / max(1., times[-1] - times[0])
            while len(selected) < budget:
                gap = d[:, selected].min(axis=1)
                gap[selected] = -1.
                selected.append(int(np.argmax(gap)))
        return [source[i].frame for i in sorted(selected)]
