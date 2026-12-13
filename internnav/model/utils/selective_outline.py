"""Choose one of two frozen splitters and estimate the chance the whole list is usable."""
import hashlib
import json
import math
from pathlib import Path

from .context_boundaries import decode
from .route_outline import InvalidOutline
from .tagged_outline import ContextOutline

FLOOR = 1e-6
REGISTRY = 'context-augment-logit-v1'


def select_model(text):
    return 'context' if any(p in text for p in '.,;!?') else 'augment'


def joint(scores, cutoff=.4):
    """Independence approximation for the exact capped list, including *non*-cuts."""
    chosen = set(decode(scores, cutoff))
    p = math.prod(s if i in chosen else 1-s for i, s in enumerate(scores, 1))
    return min(1-FLOOR, max(FLOOR, p))


def adjusted(p, slope, intercept):
    if not (0 < p < 1 and math.isfinite(slope) and slope >= 0 and math.isfinite(intercept)):
        raise ValueError('Invalid probability or calibration curve')
    x = intercept + slope*(math.log(p)-math.log1p(-p))
    v = math.exp(-abs(x))
    return (1 if x >= 0 else v)/(1+v)


class SelectiveOutline:
    """The confidence applies to text agreement, never to navigation success."""

    def __init__(self, context, augment, calibration):
        self.card = json.loads(Path(calibration).read_bytes())
        if self.card['version'] != REGISTRY:
            raise ValueError('Unknown calibration version')
        self.models = {}
        for name, path in [('context', context), ('augment', augment)]:
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != self.card['weights'][name]:
                raise ValueError('Wrong checkpoint for this calibration')
            self.models[name] = ContextOutline(path)
            if self.models[name].segmenter.threshold != .4:
                raise ValueError('Unexpected segmentation threshold')
        adjusted(.5, **self.card['params'])

    def predict(self, text):
        if not isinstance(text, str):
            raise InvalidOutline('Expected text')
        name = select_model(text)
        planner = self.models[name]
        result = planner.partition(text)
        try:
            commands = planner.commands(result)
        except InvalidOutline:
            commands = None
        raw = joint(result['probabilities']) if commands is not None else 0.
        calibrated = adjusted(raw, **self.card['params']) if raw else 0.
        return dict(**result, model=name, threshold=.4, valid=commands is not None, commands=commands,
                    raw_confidence=raw, text_confidence=calibrated)

    def propose(self, text, *, minimum=.9):
        """Return None for abstention. This must not be interpreted as a STOP."""
        if not 0 <= minimum <= 1:
            raise ValueError('Expected a probability threshold')
        row = self.predict(text)
        return row['commands'] if row['text_confidence'] >= minimum else None


class RobustOutline(ContextOutline):
    """Single augmented checkpoint with independent whole-list calibration."""

    def __init__(self, weights, calibration):
        self.card = json.loads(Path(calibration).read_bytes())
        if (self.card.get('version') != 'augmented-logit-v1'
                or hashlib.sha256(Path(weights).read_bytes()).hexdigest() != self.card['weights']):
            raise ValueError('Expected the calibrated augmented model')
        super().__init__(weights)
        if self.segmenter.threshold != .4:
            raise ValueError('Unexpected cutoff')
        adjusted(.5, **self.card['params'])

    def predict(self, text):
        result = self.partition(text)
        try:
            commands = self.commands(result)
        except InvalidOutline:
            commands = None
        raw = joint(result['probabilities']) if commands is not None else 0.
        return dict(**result, model='augment', threshold=.4, valid=commands is not None, commands=commands,
                    raw_confidence=raw, text_confidence=adjusted(raw, **self.card['params']) if raw else 0.)

    def propose(self, text, *, minimum=.9):
        if not 0 <= minimum <= 1:
            raise ValueError('Expected a probability threshold')
        result = self.predict(text)
        return result['commands'] if result['text_confidence'] >= minimum else None
