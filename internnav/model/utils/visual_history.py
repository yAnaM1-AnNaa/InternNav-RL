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

    def __init__(self):
        self._frames = []
        self._next_frame_id = 0
        self.anchor = None

    def capture(self, image, *, look_down=False):
        frame = VisualFrame(self._next_frame_id, image, len(self._frames), look_down)
        self._next_frame_id += 1
        if not look_down:
            self._frames.append(frame)
        return frame

    def set_anchor(self, frame):
        if self.anchor is None:
            self.anchor = frame

    def select(self, current, num_history):
        """Return historical frames in capture order, excluding the current frame."""
        anchor = self.anchor
        if anchor is None or anchor.frame_id >= current.frame_id:
            start = 0
            history = []
        else:
            start = anchor.history_index + (not anchor.look_down)
            history = [anchor]
            num_history = min(num_history, 4)

        end = current.history_index
        if start < end:
            indices = np.unique(np.linspace(start, end - 1, num_history, dtype=np.intp))
            history.extend(self._frames[index] for index in indices)
        return history

    def generation_kwargs(self, frames, frame_embedding_cache, anchor_prefix_cache):
        kwargs = {
            'frame_ids': tuple(frame.frame_id for frame in frames),
            'frame_embedding_cache': frame_embedding_cache,
        }
        if anchor_prefix_cache is not None and frames[0] is self.anchor:
            kwargs['anchor_prefix_cache'] = anchor_prefix_cache
        return kwargs
