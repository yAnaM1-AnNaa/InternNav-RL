"""Turn a CPU word-boundary model into a callable route planner."""
import json

from .context_boundaries import ContextSegmenter
from .route_outline import InvalidOutline, parse_outline


class ContextOutline:
    """Adapt original spans to the existing one-to-six-command execution contract."""

    def __init__(self, checkpoint):
        self.segmenter = ContextSegmenter.load(checkpoint)

    def __call__(self, instruction, rgb=None):
        if (not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 1000
                or '<|' in instruction
                or any(not c.isprintable() and c not in '\r\n\t' for c in instruction)):
            raise InvalidOutline('Invalid instruction')
        try:
            predicted = self.segmenter(instruction)
            spans = [' '.join(row['text'].split()) for row in predicted['spans']]
            return parse_outline(json.dumps(spans, ensure_ascii=False))
        except ValueError as exc:
            raise InvalidOutline('Cut sequence cannot be executed as a valid outline') from exc
