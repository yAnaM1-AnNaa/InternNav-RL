"""Predict an ordered route once from the first RGB view and the unsegmented instruction."""

import json

import torch
from PIL import Image

from .goal_lora import GoalLoRA
from .goal_planner import decision


class OutlineLoRA(GoalLoRA):
    # Same frozen backbone, incompatible prompts and outputs. Reject the wrong checkpoint at load time.
    checkpoint_format = 'internnav-outline-v1'


OUTLINE_TOKENS = 160


class InvalidOutline(ValueError):
    """Generation completed but did not return a valid route."""


def parse_outline(text):
    """Accept an entire bounded list. Never execute a partial or malformed answer."""
    if not isinstance(text, str) or not 1 <= len(text) <= 2048:
        raise ValueError('Expected a short JSON answer')
    try:
        steps = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise ValueError('Expected a JSON route outline') from exc
    if not isinstance(steps, list) or not 1 <= len(steps) <= 6 or not all(isinstance(s, str) for s in steps):
        raise ValueError('Expected one to six subtask strings')
    clean = []
    for s in steps:
        words = s.strip().split()
        if not s.isprintable() or not words:
            raise ValueError('Expected printable nonempty instructions')
        head = words[0].upper().rstrip('.!?')
        # "Stop at the window" is valid. The planner's protocol controls are not.
        if head in ('NEXT', 'DONE', 'BLOCKED') or (head == 'STOP' and len(words) == 1):
            raise ValueError('Control text is not a route step')
        clean.append(decision('NEXT ' + s.strip())[5:])
    if sum(map(len, clean)) + len(clean)-1 > 1000:
        raise ValueError('Excessively long outline')
    return clean


def encode_outline(processor, instruction, view, device):
    if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 1000 or '<|' in instruction:
        raise ValueError('Expected one unsplit navigation instruction')
    prompt = (
        'Break the following route into one to six short, ordered English navigation instructions. '
        'Keep the landmarks and directions. Use the starting view. '
        'Output only a JSON array of strings, with no commentary or completion flag.\n'
        + json.dumps({'instruction': instruction}, ensure_ascii=False)
    )
    image = view.convert('RGB').resize((384, 384))
    content = [{'type': 'text', 'text': prompt}, {'type': 'image', 'image': image}]
    text = processor.apply_chat_template([{'role': 'user', 'content': content}],
                                         tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=[image], return_tensors='pt').to(device)


@torch.no_grad()
def decode_outlines(model, processor, batch):
    options = {}
    if getattr(type(model.config), 'model_type', None) == 'internvla_n1':
        options['suppress_tokens'] = [151667]
    output = model.generate(**batch, max_new_tokens=OUTLINE_TOKENS, do_sample=False, use_cache=True,
                            return_dict_in_generate=False, **options)
    answer = output[:, batch['input_ids'].shape[1]:]
    return processor.tokenizer.batch_decode(answer, skip_special_tokens=True)


class OutlinePlanner:
    """Share N1 between outline and waypoint predictions without merging weights."""
    def __init__(self, agent, checkpoint, *, boundary_model=None):
        policy = getattr(agent, 'policy', agent)
        self.model, self.processor = policy.model, policy.processor
        self.adapter = OutlineLoRA.load(self.model, checkpoint)
        self.boundaries = None
        if boundary_model:
            from .instruction_spans import BoundaryModel
            self.boundaries = BoundaryModel.load(boundary_model)

    def validate(self, instruction, text):
        try:
            steps = parse_outline(text)
            if self.boundaries is None:
                return steps
            # Use the LoRA only to suggest splits. Revalidate the actual commands before execution.
            chosen = self.boundaries(instruction, steps, attach_end=True)
            spans = [' '.join(row['text'].split()) for row in chosen['spans']]
            return parse_outline(json.dumps(spans, ensure_ascii=False))
        except ValueError as exc:
            raise InvalidOutline('Invalid outline generated') from exc

    @torch.no_grad()
    def __call__(self, instruction, rgb):
        batch = encode_outline(self.processor, instruction, Image.fromarray(rgb), self.model.device)
        with GoalLoRA.activate(self.adapter):
            text, = decode_outlines(self.model, self.processor, batch)
        return self.validate(instruction, text)
