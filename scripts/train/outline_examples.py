"""One supervised sample per route instruction, using only the first camera view."""

import json
from itertools import groupby

import torch
from PIL import Image

from internnav.model.utils.instruction_spans import WORD, attach_end_verbs, partition, project
from internnav.model.utils.route_outline import OUTLINE_TOKENS, encode_outline, parse_outline
from scripts.train.train_goal_lora import GoalExample, examples


def source_targets(goal, steps):
    """Restore the input words and keep terminal verbs with their following argument."""
    cuts = project(goal, steps)
    if None in cuts:
        raise ValueError('Missing source word for an outline boundary')
    result = [' '.join(span['text'].split()) for span in partition(goal, attach_end_verbs(goal, cuts))]
    if len(result) != len(steps) or WORD.findall(' '.join(result)) != WORD.findall(goal):
        raise ValueError('Source partition changed instruction words or step count')
    return result


def outline_examples(path, *, source_spans=False):
    for line, episode in groupby(examples(path), key=lambda e: e.episode_line):
        rows = list(episode)
        if rows[-1].target != 'DONE' or len(rows) < 2:
            raise ValueError(f'Incomplete route at line {line}')
        steps = [row.target[5:] for row in rows[:-1]]
        if source_spans:
            steps = source_targets(rows[0].goal, steps)
        target = json.dumps(steps, ensure_ascii=False)
        if parse_outline(target) != steps:
            raise ValueError(f'Unusable subtask at line {line}')
        first = rows[0]
        yield GoalExample(first.goal, [], first.image, target, line, 0)


def prepare_outline(processor, example, device):
    ids = processor.tokenizer.encode(example.target, add_special_tokens=False)
    eos = processor.tokenizer.eos_token_id
    if eos is None or len(ids)+1 > OUTLINE_TOKENS:
        raise ValueError(f'Invalid outline token count or EOS at line {example.episode_line}')
    with Image.open(example.image) as image:
        batch = encode_outline(processor, example.goal, image, device)
    return batch, torch.tensor([[*ids, eos]], device=device)
