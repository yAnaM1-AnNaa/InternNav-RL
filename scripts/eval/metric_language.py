"""Blind interpretability control for metric Habitat-GS instructions.

Turn magnitudes are the signed median of matching single-turn training
examples, rounded to 15 degrees. No route labels, images or map at test time.
"""
import argparse
import gzip
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np


METERS = re.compile(r'\b(\d{1,4}(?:\.\d+)?)\s*[- ]?\s*(?:m|meters?|metres?)\b', re.I)
TURN = re.compile(
    r'\b(?:turn|turning|bear|veer|take|make)\s+'
    r'(?:(slightly|a bit|a little|sharply|a sharp|a slight|a|to the|to your)\s+)?(left|right)\b',
    re.I,
)
TICKS = {'ordinary': 5, 'slight': 1, 'sharp': 10}


def turn_type(match):
    adjective = (match.group(1) or '').lower()
    if 'sharp' in adjective:
        return 'sharp'
    if 'slight' in adjective or adjective in ('a little', 'a bit'):
        return 'slight'
    return 'ordinary'


def fit(episodes):
    """Use the train split only. Return calibration counts with the angle medians."""
    bins = defaultdict(list)
    for row in episodes:
        turns = list(TURN.finditer(row['instruction']['instruction_text']))
        if len(turns) != 1 or len(row['reference_path']) != 3:
            continue
        delta = np.diff(np.array(row['reference_path']), axis=0)
        heading = np.arctan2(-delta[:, 0], -delta[:, 2])
        turn = np.diff(np.unwrap(heading))[0]
        signed = np.rad2deg(turn) * (1 if turns[0].group(2).lower() == 'left' else -1)
        bins[turn_type(turns[0])].append(float(signed))
    result = {}
    for name, values in bins.items():
        degrees = statistics.median(values)
        result[name] = dict(count=len(values), median_deg=degrees, ticks=round(degrees/15))
    return result


def read_commands(text, use_turns=True):
    commands = []
    items = [*METERS.finditer(text)]
    if use_turns:
        items.extend(TURN.finditer(text))
    for match in sorted(items, key=lambda m: m.start()):
        if match.re is METERS:
            action = 'move_forward'
            count = round(4*float(match.group(1)))
        else:
            action = 'turn_' + match.group(2).lower()
            count = TICKS[turn_type(match)]
        commands.extend([action]*min(120-len(commands), count))
        if len(commands) >= 120:
            break
    return commands


class MetricLanguage:
    needs_rgb = False

    def __init__(self, use_turns):
        self.use_turns = use_turns

    def reset(self, instruction, seed, *, guide=''):
        self.commands = read_commands(instruction, self.use_turns)
        self.stalls = 0

    def act(self, obs, down_view):
        if obs.index and self.commands[obs.index-1] == 'move_forward':
            self.stalls = self.stalls+1 if obs.collided else 0
        if self.stalls >= 3:
            return 'blocked', {}
        if obs.index >= len(self.commands):
            return 'done', {}
        return self.commands[obs.index], {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    args = parser.parse_args()
    if args.train.name != 'train.json.gz':
        parser.error('Supply Habitat-GS train.json.gz')
    with gzip.open(args.train, 'rt', encoding='utf8') as f:
        values = fit(json.load(f)['episodes'])
    print(json.dumps(values, indent=2))
    if {k: v['ticks'] for k, v in values.items()} != TICKS:
        raise ValueError('Training calibration differs from frozen values')


if __name__ == '__main__':
    main()
