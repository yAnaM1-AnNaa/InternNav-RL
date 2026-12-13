"""Turn a CPU word-boundary model into a callable route planner."""
import json

from .context_boundaries import ContextSegmenter
from .route_outline import InvalidOutline, parse_outline


class ContextOutline:
    """Adapt original spans to the existing one-to-six-command execution contract."""

    def __init__(self, checkpoint):
        self.segmenter = ContextSegmenter.load(checkpoint)

    def partition(self, instruction):
        if (not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 1000
                or '<|' in instruction
                or any(not c.isprintable() and c not in '\r\n\t' for c in instruction)):
            raise InvalidOutline('Invalid instruction')
        try:
            return self.segmenter(instruction)
        except ValueError as exc:
            raise InvalidOutline('No usable word partition') from exc

    @staticmethod
    def commands(predicted):
        try:
            spans = [' '.join(row['text'].split()) for row in predicted['spans']]
            return parse_outline(json.dumps(spans, ensure_ascii=False))
        except ValueError as exc:
            raise InvalidOutline('Cut sequence cannot be executed as a valid outline') from exc

    def __call__(self, instruction, rgb=None):
        return self.commands(self.partition(instruction))
