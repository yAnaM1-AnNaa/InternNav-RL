"""Common text-only categories for route planning and progress estimation."""
import math
import re


def relative_turn(text):
    """Only accept isolated relative turns. Landmarks, conditions and translation require the VLM."""
    words = ' '.join(text.casefold().split()).rstrip('.!')
    if words in ('turn around', 'turn round', 'make a u-turn'):
        return math.pi
    match = re.fullmatch(
        r'(?:turn (?:to (?:the |your )?)?|take (?:a )?|make a )(left|right)(?: turn)?', words)
    if not match:
        return None
    return (1 if match.group(1) == 'left' else -1) * math.pi/2


KINDS = ('rotation', 'stop', 'turn', 'move')


def kind(step):
    if relative_turn(step) is not None:
        return 'rotation'
    if re.match(r'(?:stop|wait|stand|stay|pause)\b', step.strip(), re.I):
        return 'stop'
    if re.match(r'(?:turn|take (?:a |the )?(?:left|right)|make (?:a )?(?:left|right))\b', step.strip(), re.I):
        return 'turn'
    return 'move'
