"""Image interventions for separating a local STOP from goal completion.

Only training manifests with IROS decision-frame paths are accepted. A pair
uses the same goal and identical local-STOP history. The negative observation
simulates a final subtask that made no progress. Its semantic destination is
not known, so optimize a ranking surrogate rather than labelling its route.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def stalled_images(episodes, routes, split_path, min_displacement_m=2.0):
    if not np.isfinite(min_displacement_m) or min_displacement_m <= 0:
        raise ValueError('Expected positive movement for a matched completion pair')
    split = json.loads(Path(split_path).read_text(encoding='utf8'))
    train = set(split['train'])
    if any(train.intersection(scenes) for key, scenes in split.items() if key != 'train'):
        raise ValueError('Overlapping training and held-out scenes')
    pairs = {}
    episodes = Path(episodes)
    for line, text in enumerate(episodes.read_text(encoding='utf8').splitlines(), 1):
        if not text.strip():
            continue
        row = json.loads(text)
        scene, route = row['scene_id'], str(row['route_id'])
        if scene not in train or not route.isdecimal():
            raise ValueError(f'Expected a training scene and numeric route at line {line}')
        steps = row['steps']
        if (len(steps) < 2 or steps[-1]['target'] != 'DONE'
                or not steps[-2]['target'].startswith('NEXT ') or steps[-2]['outcome'] != 'stop'):
            continue
        files = [Path(step['image']) for step in steps[-2:]]
        if any(f.parent != Path('frames') / scene / route or not f.stem.isdecimal() for f in files):
            raise ValueError(f'Expected IROS frame paths at line {line}')
        previous, terminal = [int(f.stem) for f in files]
        with np.load(Path(routes) / scene / route / 'state.npz', allow_pickle=False) as state:
            poses = state['poses']
        if not 0 <= previous < terminal == len(poses)-1 or not np.isfinite(poses[[previous, terminal]]).all():
            raise ValueError(f'Invalid terminal observation at line {line}')
        displacement = np.linalg.norm(poses[terminal, :2] - poses[previous, :2])
        if displacement >= min_displacement_m:
            pairs[line, len(steps)-1] = episodes.parent / files[0]
    return pairs


def action_tokens(tokenizer):
    starts = [tokenizer.encode(text, add_special_tokens=False)[0] for text in ('NEXT Walk', 'DONE')]
    if starts[0] == starts[1]:
        raise ValueError('Need distinct leading NEXT and DONE tokens')
    return starts


def relative_completion_loss(positive, stalled, tokens, *, margin=1.0):
    """Pairwise logistic loss on the first-token DONE-vs-NEXT log odds."""
    def score(logits):
        return logits[:, tokens[1]].float() - logits[:, tokens[0]].float()

    return F.softplus(margin - (score(positive) - score(stalled))).mean()


def completion_penalty(model, processor, example, stalled_image, positive, tokens):
    from PIL import Image
    from internnav.model.utils.goal_planner import encode_goal

    with Image.open(stalled_image) as image:
        batch = encode_goal(processor, example.goal, example.history, image, model.device)
    scores = model(**batch, use_cache=False, return_dict=True).logits[:, -1]
    return relative_completion_loss(positive, scores, tokens)
