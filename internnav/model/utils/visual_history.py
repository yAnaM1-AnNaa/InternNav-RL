import os
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class VisualFrame:
    frame_id: int
    image: Image.Image
    history_index: int
    look_down: bool


class VisualHistory:
    """Record the task's normal observations and the first waypoint frame."""

    _RECENT_LIMIT = 32
    _ARCHIVE_LIMIT = 64

    def __init__(self, *, bounded_limit=5):
        if type(bounded_limit) is not int or not 1 <= bounded_limit <= self._RECENT_LIMIT:
            raise ValueError('bounded_limit must be in [1, 32]')
        self.bounded_limit = bounded_limit
        mode = os.getenv('INTERNVL_VISUAL_HISTORY_MODE', 'bounded')
        banks = ('landmark', 'coverage', 'coverage_start', 'coverage_refine', 'coverage_age', 'coverage_guard')
        if mode not in ('bounded', 'uniform', *banks):
            raise ValueError('INTERNVL_VISUAL_HISTORY_MODE must be bounded, uniform or one of '+', '.join(banks))
        self._bounded = mode != 'uniform'
        self.landmarks = None
        if mode in banks:
            from .landmark_memory import LandmarkMemory
            refine = mode in ('coverage_refine', 'coverage_age', 'coverage_guard')
            self.landmarks = LandmarkMemory(coverage=mode != 'landmark', keep_start=mode == 'coverage_start' or refine,
                                            refine=refine, match_age=mode in ('coverage_age', 'coverage_guard'),
                                            guard=mode == 'coverage_guard')
        self._recent = deque() if self._bounded else []
        self._archive = []
        self._archive_stride = 1
        self._history_size = 0
        self._next_frame_id = 0
        self.anchor = None
        self._reservation = None

    def capture(self, image, *, look_down=False, pose=None):
        frame = VisualFrame(self._next_frame_id, image, self._history_size, look_down)
        self._next_frame_id += 1
        if not look_down:
            self._history_size += 1
            self._recent.append(frame)
            if self.landmarks is not None:
                self.landmarks.add(frame, pose)
                if len(self._recent) > 2:
                    self._recent.popleft()
            elif self._bounded and len(self._recent) > self._RECENT_LIMIT:
                self._archive_frame(self._recent.popleft())
        return frame

    def subtask_boundary(self):
        if self.landmarks is not None:
            self.landmarks.boundary()
            self.anchor = None
            self._reservation = None

    def reserve(self, frame, count):
        """Freeze the one outstanding S2 job's choices before newer observations can evict them."""
        if self.landmarks is not None and not frame.look_down:
            self._reservation = (frame.frame_id, count, self.landmarks.select(frame, self.anchor, count))

    def _archive_frame(self, frame):
        # Keep the last frame in each interval. Doubling its size reuses the
        # existing representatives and eventually replaces each old frame.
        if (frame.history_index + 1) % self._archive_stride == 0:
            self._archive.append(frame)
        if len(self._archive) > self._ARCHIVE_LIMIT:
            self._archive_stride *= 2
            self._archive = self._archive[1::2]

    def set_anchor(self, frame):
        if self.anchor is None:
            self.anchor = frame

    def select(self, current, num_history):
        """Return historical frames in capture order, excluding the current frame."""
        anchor = self.anchor
        if self.landmarks is not None:
            if self._reservation is not None and self._reservation[:2] == (current.frame_id, num_history):
                _, _, result = self._reservation
                self._reservation = None
                return result
            return self.landmarks.select(current, anchor, num_history)
        if anchor is None or anchor.frame_id >= current.frame_id:
            start = 0
            history = []
            if self._bounded:
                num_history = min(num_history, self.bounded_limit)
        else:
            start = anchor.history_index + (not anchor.look_down)
            history = [anchor]
            num_history = min(num_history, self.bounded_limit - 1 if self._bounded else 4)

        end = current.history_index
        if self._bounded:
            history.extend(self._sample_bounded(start, end, num_history))
        elif start < end:
            indices = np.unique(np.linspace(start, end - 1, num_history, dtype=np.intp))
            history.extend(self._recent[index] for index in indices)
        return history

    def _sample_bounded(self, start, end, num_history):
        candidates = [frame for frame in (*self._archive, *self._recent) if start <= frame.history_index < end]
        count = min(num_history, len(candidates))
        targets = np.linspace(start, end - 1, count, dtype=np.intp)
        indices = [frame.history_index for frame in candidates]
        selected = []
        first = 0
        for offset, target in enumerate(targets):
            # Choose the closest frame to each original uniform target while
            # leaving enough later frames for the remaining targets.
            last = len(candidates) - count + offset
            right = bisect_left(indices, target, first, last + 1)
            left = max(first, right - 1)
            if right > last or target - indices[left] <= indices[right] - target:
                right = left
            selected.append(candidates[right])
            first = right + 1
        return selected

    def generation_kwargs(self, frames, frame_embedding_cache, anchor_prefix_cache):
        kwargs = {
            'frame_ids': tuple(frame.frame_id for frame in frames),
            'frame_embedding_cache': frame_embedding_cache,
        }
        if anchor_prefix_cache is not None and frames[0] is self.anchor:
            kwargs['anchor_prefix_cache'] = anchor_prefix_cache
        return kwargs
