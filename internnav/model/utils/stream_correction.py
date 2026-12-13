"""Opt in to a causal, four-action-preserving correction of continuous asynchronous XY outputs."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .command_filter import commands
from .lateral_correction import LateralCorrector, WIDTH

FORMAT = 'internnav-lateral-v1'


class StreamCorrection:
    """Consume restored metric XY only. Nothing here authorizes robot motion or evaluates collision risk."""

    def __init__(self, model):
        if not isinstance(model, dict) or model.get('features') not in WIDTH:
            raise ValueError('Unknown lateral feature set')
        self.control = LateralCorrector(model)
        self.reset()

    @classmethod
    def load(cls, path, selector):
        if (selector is None or selector.adaptive is None or selector.adaptive.max_blend != 0.
                or selector.risk is not None or selector.continuity is not None):
            raise ValueError('Stream correction requires a standalone center trajectory selector')
        doc = json.loads(Path(path).read_bytes())
        if doc.get('format') != FORMAT:
            raise ValueError('Unexpected correction format')
        return cls(doc['model'])

    def reset(self):
        self.control.reset()
        self.last_tick = None

    def apply(self, path, pose, tick, source, *, look_down=False):
        """Skip corrections without a current pose and plan. Discard stale continuity on gaps."""
        started = perf_counter()
        info = dict(group=self.control.feature_group, applied=False, source=source)
        if (look_down or source is None or not 0 <= source <= tick or np.shape(pose) != (3,)
                or not np.isfinite(pose).all() or np.shape(path) != (33, 2)
                or not np.isfinite(path).all() or np.any(np.asarray(path)[0] != 0) or not commands(path)):
            self.reset()
            return path, dict(info, skipped=True)
        restart = self.last_tick is None or tick != self.last_tick+1
        candidate = self.control.apply(path, pose, source, interrupted=restart)
        offset = np.linalg.norm(candidate-path, axis=1)
        if (not np.isfinite(offset).all() or offset.max() > .04000001 or offset[[0, -1]].any()
                or commands(path) != commands(candidate)):
            self.reset()
            raise ValueError('Invalid correction or controller mismatch')
        self.last_tick = tick
        info.update(skipped=False, restarted=restart, applied=bool(offset.any()), max_m=float(offset.max()),
                    ms=1000.*(perf_counter()-started))
        return candidate, info
