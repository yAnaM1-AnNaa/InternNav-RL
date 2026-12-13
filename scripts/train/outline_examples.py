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


def fgr_steps(goal, clauses):
    """Return source-preserving targets, or an explicit reason the execution protocol cannot encode them."""
    if len(clauses) > 6:
        return None, 'over_six'
    cuts = project(goal, clauses)
    return steps_from_cuts(goal, cuts)


def steps_from_cuts(goal, cuts):
    """Check the execution protocol for a proposed partition of the input text."""
    if len(cuts) > 5:
        return None, 'over_six'
    if None in cuts:
        return None, 'unprojected'
    steps = [' '.join(span['text'].split()) for span in partition(goal, cuts)]
    try:
        generated = parse_outline(json.dumps(steps, ensure_ascii=False))
    except ValueError:
        return None, 'protocol'
    if generated != steps or WORD.findall(' '.join(steps)) != WORD.findall(goal):
        raise ValueError('Instruction words changed during clause projection')
    return generated, None


def fgr_examples(path, *, clauses, splits, partition_name='train', audit=None):
    """Use an existing IROS train image list with original FGR2R clause supervision."""
    import ast
    import hashlib
    from collections import Counter
    if partition_name not in ('train', 'dev'):
        raise ValueError('Only the training and development partitions are permitted')
    training = set(json.loads(splits.read_bytes())[partition_name])
    if hashlib.sha256(clauses.read_bytes()).hexdigest() != (
            '703837ee87a14d1b1fcb7d5bd6ce261faacc82e0d911a16396792cfa53d54fbc'):
        raise ValueError('Expected the registered original FGR2R train file')

    def normalize(text):
        return ' '.join(text.casefold().split())

    lookup = {}
    for row in json.loads(clauses.read_bytes()):
        if row['scan'] not in training:
            continue
        groups = row['new_instructions']
        if isinstance(groups, str):
            groups = ast.literal_eval(groups)
        if len(row['instructions']) != len(groups):
            continue
        for text, steps in zip(row['instructions'], groups, strict=True):
            key = row['scan'], str(row['path_id']), normalize(text)
            if key in lookup:
                raise ValueError('Ambiguous clause supervision')
            lookup[key] = [' '.join(s) for s in steps]
    dropped = Counter()
    seen = set()
    for i, line in enumerate(path.read_text(encoding='utf8').splitlines(), 1):
        row = json.loads(line)
        goal = row['goal'].strip()
        key = row['scene_id'], str(row['route_id']), normalize(goal)
        if key in seen or key[0] not in training:
            raise ValueError(f'Repeated example or unexpected scene on line {i}')
        seen.add(key)
        if key not in lookup:
            if partition_name == 'train':
                raise ValueError(f'Missing training instruction on line {i}')
            dropped['no_matched_clauses'] += 1
            continue
        image = path.parent/row['steps'][0]['image']
        if not image.resolve().is_relative_to(path.parent.resolve()):
            raise ValueError('Start view must stay inside the training directory')
        steps, reason = fgr_steps(goal, lookup[key])
        if reason:
            dropped[reason] += 1
            continue
        yield GoalExample(goal, [], image, json.dumps(steps, ensure_ascii=False), i, 0)
    if audit is not None:
        audit.update(partition=partition_name, input=len(seen), excluded=dict(dropped),
                     included=len(seen)-sum(dropped.values()))
    print('FGR', partition_name, 'total', len(seen), 'excluded', dict(dropped), flush=True)
