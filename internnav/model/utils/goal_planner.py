"""Closed-loop goal decomposition. No reference path, step list or simulator goal in the prompt."""
import json
import math
import os
import time

import torch
from PIL import Image

from .goal_lora import GoalLoRA

GOAL_MAX_NEW_TOKENS = 64


def decision(text):
    """Constrain the text channel before it can enter the waypoint prompt."""
    if not isinstance(text, str):
        raise ValueError('Planner must return text')
    text = text.strip()
    if text in ('DONE', 'BLOCKED'):
        return text
    if text.startswith('NEXT ') and 0 < len(text[5:].strip()) <= 180:
        step = text[5:].strip()
        if all(c.isprintable() for c in text) and not any(c in step for c in '<>[]{}'):
            if step.upper() not in {'STOP', 'DONE', 'BLOCKED'}:
                return 'NEXT ' + step
    raise ValueError('Expected NEXT <one navigation instruction>, DONE or BLOCKED')


def encode_goal(processor, goal, history, image, device):
    if not isinstance(goal, str) or not goal.strip() or len(goal) > 1000 or '<|' in goal:
        raise ValueError('Expected a short goal without special tokens')
    prompt = (
        'Plan one short, visually grounded navigation subtask at a time. '
        'Use the current view and previous attempts. A local stop does not prove success. '
        'Explore a visible opening when the target is hidden. Avoid failed routes. '
        'Write the navigation instruction in English. '
        'Do not invent an unseen route. Reply on one line: NEXT <one instruction> '
        'or DONE only if the final destination is reached, or BLOCKED if no safe progress is possible.\n'
        + json.dumps({'goal': goal, 'attempts': history[-8:]}, ensure_ascii=False)
    )
    image = image.convert('RGB').resize((384, 384))
    content = [{'type': 'text', 'text': prompt}, {'type': 'image', 'image': image}]
    text = processor.apply_chat_template([{'role': 'user', 'content': content}],
                                         tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=[image], return_tensors='pt').to(device)


@torch.no_grad()
def generate_decision(model, processor, batch):
    kwargs = {}
    if getattr(type(model.config), 'model_type', None) == 'internvla_n1':
        kwargs['suppress_tokens'] = [151667]
    ids = model.generate(
        **batch, do_sample=False, max_new_tokens=GOAL_MAX_NEW_TOKENS,
        use_cache=True, return_dict_in_generate=False, **kwargs,
    )
    return processor.tokenizer.decode(ids[0, batch['input_ids'].shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def completion_evidence(model, processor, batch):
    """Return DONE minus NEXT at the initial generation position for one view."""
    done, next_step = [processor.tokenizer.encode(text, add_special_tokens=False)[0]
                       for text in ('DONE', 'NEXT Walk')]
    if done == next_step:
        raise ValueError('Completion verification needs distinct action tokens')
    options = dict(use_cache=False, return_dict=True, logits_to_keep=1)
    logits = model(**batch, **options).logits[0, -1].float()
    return (logits[done] - logits[next_step]).item()


class GoalPlanner:
    """Use the navigation VLM only between subtasks, after the old S2 worker has stopped."""
    def __init__(self, agent):
        separate = os.getenv('INTERNVL_GOAL_MODEL')
        tagger = os.getenv('INTERNVL_GOAL_TAGGER')
        if tagger and separate:
            raise ValueError('The standalone gap tagger does not use a separate language model')
        if separate:
            from .goal_lora import load_goal_model
            self.model, self.processor = load_goal_model(
                separate, backend=os.getenv('INTERNVL_GOAL_BACKEND', 'qwen2.5-vl'),
                device=os.getenv('INTERNVL_GOAL_DEVICE', 'cuda:0'),
            )
        else:
            policy = getattr(agent, 'policy', agent)
            self.model, self.processor = policy.model, policy.processor
        weights = os.getenv('INTERNVL_GOAL_LORA')
        outline = os.getenv('INTERNVL_GOAL_OUTLINE')
        boundaries = os.getenv('INTERNVL_GOAL_BOUNDARIES')
        if tagger and (weights or outline or boundaries):
            raise ValueError('Use a standalone gap tagger or a language adapter, not both')
        if boundaries and not outline:
            raise ValueError('INTERNVL_GOAL_BOUNDARIES requires an outline checkpoint')
        self.uses_outline = bool(outline or tagger)
        if self.uses_outline:
            from .route_outline import OutlinePlanner
            if weights or os.getenv('INTERNVL_VERIFY_GOAL_DONE', '0') != '0':
                raise ValueError('An outline uses a separate checkpoint and explicit local stops')
            if tagger:
                from .tagged_outline import ContextOutline
                self.outline = ContextOutline(tagger)
            else:
                self.outline = OutlinePlanner(self, outline, boundary_model=boundaries)
        self.adapter = GoalLoRA.load(self.model, weights) if weights else None
        mode = os.getenv('INTERNVL_VERIFY_GOAL_DONE', '0')
        if mode not in ('0', '1', 'gray', 'previous'):
            raise ValueError('INTERNVL_VERIFY_GOAL_DONE expects 0, 1, gray or previous')
        self.verify_done = mode != '0'
        self.previous_control = mode == 'previous'
        self.last_evidence = None

    @torch.no_grad()
    def __call__(self, goal, history, rgb, *, previous_rgb=None):
        if getattr(self, 'uses_outline', False) is True:
            raise ValueError('An outline belongs to one GoalTask and must be planned through that task')
        batch = encode_goal(self.processor, goal, history, Image.fromarray(rgb), self.model.device)
        self.last_evidence = None
        with GoalLoRA.activate(self.adapter):
            answer = generate_decision(self.model, self.processor, batch)
            if self.verify_done and answer.strip() == 'DONE':
                previous = getattr(self, 'previous_control', False)
                if previous and previous_rgb is None:
                    # The first decision has no earlier attempt to compare against.
                    self.last_evidence = dict(control='previous', available=False, confirmed=None)
                    return 'BLOCKED' if history else answer
                image = Image.fromarray(previous_rgb) if previous else Image.new('RGB', (384, 384), (128,)*3)
                counterfactual = encode_goal(self.processor, goal, history, image, self.model.device)
                observed = completion_evidence(self.model, self.processor, batch)
                control = completion_evidence(self.model, self.processor, counterfactual)
                valid = math.isfinite(observed) and math.isfinite(control)
                label = 'previous' if previous else 'gray'
                self.last_evidence = dict(observed=observed if valid else None, control=label, available=True,
                                          confirmed=valid and observed > control)
                self.last_evidence[label] = control if valid else None
                if not self.last_evidence['confirmed']:
                    # A rejection is an abstention. Never start a new motion by force.
                    return 'BLOCKED'
            return answer


class GoalTask:
    """The waypoint model stops a step. Only the high-level planner may declare DONE."""
    def __init__(self, name, config, *, mode=None):
        self.name = name
        self.goal = config['goal']
        self.mode = os.getenv('INTERNVL_GOAL_MODE', 'closed_loop') if mode is None else mode
        if self.mode not in ('closed_loop', 'direct'):
            raise ValueError('Expected INTERNVL_GOAL_MODE=closed_loop or direct')
        if ('instructions' in config or not isinstance(self.goal, str) or not self.goal.strip()
                or len(self.goal) > 1000 or '<|' in self.goal):
            raise ValueError('Use one nonempty goal without a scripted route')
        self.limit = int(config.get('max_subtasks', 12))
        self.total = float(config.get('total_time', 600))
        self.budget = float(config.get('step_time', 60))
        if self.limit < 1 or not all(math.isfinite(x) and x > 0 for x in (self.total, self.budget)):
            raise ValueError('Invalid goal budget')
        self.reset(0)

    def reset(self, now):
        self.deadline = now + self.total
        self.step_deadline = None
        self.history = []
        self.outline = None
        self.step_outcomes = {}
        self.status = 'running'
        self.active = None
        self.planning_ms = []
        self.completion_checks = []
        self._attempt_start = None
        self.holds = 0
        if self.mode == 'direct':
            self.active = self.goal
            self.step_deadline = self.deadline
            self.step_outcomes['1'] = 'pending'

    @property
    def completed(self):
        return self.status != 'running'

    @property
    def needs_plan(self):
        return not self.completed and self.active is None

    def instruction(self):
        return self.active or self.goal

    def update(self, now, *, stopped=False, blocked=None):
        if self.completed:
            return False
        expired = now >= self.deadline
        if expired:
            self.status = 'task_timeout'
        if self.active is None:
            return expired
        if blocked is not None:
            self.holds = self.holds + 1 if blocked else 0
        if not expired and not stopped and now < self.step_deadline and self.holds < 3:
            return False
        outcome = ('task_timeout' if expired else 'step_timeout' if now >= self.step_deadline
                   else 'blocked' if blocked else 'stop')
        self.step_outcomes[str(len(self.history) + 1)] = outcome
        self.history.append({'step': self.active, 'outcome': outcome})
        if self.mode == 'direct':
            self.status = 'declared_done' if outcome == 'stop' else outcome
        self.active = None
        self.holds = 0
        return True

    def plan(self, planner, rgb, clock=time.monotonic):
        if not self.needs_plan:
            return
        start = clock()
        if self.update(start):
            return
        # The planner can be shared across environments. Keep visual state per task.
        use_previous = getattr(planner, 'previous_control', False) is True
        kwargs = {'previous_rgb': self._attempt_start} if use_previous else {}
        if getattr(planner, 'uses_outline', False) is True:
            answer = self._outline_answer(planner, rgb)
        else:
            answer = planner(self.goal, self.history[-8:], rgb, **kwargs)
        check = getattr(planner, 'last_evidence', None)
        if isinstance(check, dict):
            self.completion_checks.append(dict(check))
        now = clock()
        self.planning_ms.append((now - start) * 1000)
        if self.update(now):
            return
        try:
            action = decision(answer)
        except ValueError:
            self.status = 'invalid_plan'
            return
        if action in ('DONE', 'BLOCKED'):
            self.status = 'declared_done' if action == 'DONE' else 'blocked'
            return
        if len(self.history) >= self.limit:
            self.status = 'step_limit'
            return
        step = action[5:]
        key = ' '.join(step.casefold().split())
        if len(self.history) >= 2 and all(
            ' '.join(attempt['step'].casefold().split()) == key for attempt in self.history[-2:]
        ):
            self.status = 'repeated_plan'
            return
        self._attempt_start = rgb.copy() if use_previous else None
        self.active = step
        self.step_deadline = min(self.deadline, now + self.budget)
        self.step_outcomes[str(len(self.history) + 1)] = 'pending'

    def _outline_answer(self, planner, rgb):
        # The planner can be shared by many environments. The list must never be shared.
        if self.outline is None:
            from .route_outline import InvalidOutline
            try:
                self.outline = tuple(planner.outline(self.goal, rgb))
            except InvalidOutline:
                return 'INVALID'
            if not self.outline:
                return 'INVALID'
        if self.history and self.history[-1]['outcome'] != 'stop':
            return 'BLOCKED'
        index = len(self.history)
        return 'DONE' if index == len(self.outline) else 'NEXT ' + self.outline[index]

    def report(self):
        return dict(goal=self.goal, goal_mode=self.mode, goal_status=self.status, attempts=self.history.copy(),
                    step_outcomes=self.step_outcomes.copy(), planning_ms=self.planning_ms.copy(),
                    **({'outline': list(self.outline)} if self.outline else {}),
                    **({'completion_checks': self.completion_checks.copy()} if self.completion_checks else {}))
