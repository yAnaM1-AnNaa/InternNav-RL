"""Synchronous DualVLN controls for measuring the effect of instruction decomposition."""
import math
import re
import time
from types import SimpleNamespace

import torch

from internnav.model.utils.goal_planner import GoalTask
from internnav.model.utils.vln_utils import traj_to_actions
from scripts.eval.interactive_vln import MOVES
from scripts.eval.record_irostraj import reply_kind


def load_agent(model, device):
    from internnav.agent.internvla_n1_agent_realworld import InternVLAN1AsyncAgent

    agent = InternVLAN1AsyncAgent(SimpleNamespace(
        model_path=model, device=device, resize_w=384, resize_h=384, num_history=5, plan_step_gap=4,
    ))
    if agent.model.get_system1_type() != 'nextdit_async':
        raise ValueError('Expected DualVLN with NextDiT')
    return agent


def split_sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s.strip()]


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


class Navigation:
    """Issue up to four actions per block. A pixel plan may optionally be tracked once."""
    def __init__(self, agent, *, down_limit=3, waypoint_blocks=1):
        if type(down_limit) is not int or not 1 <= down_limit <= 3:
            raise ValueError('down_limit must be in [1, 3]')
        if type(waypoint_blocks) is not int or waypoint_blocks not in (1, 2):
            raise ValueError('waypoint_blocks must be 1 or 2')
        self.down_limit = down_limit
        self.waypoint_blocks = waypoint_blocks
        self.agent = agent

    def reset(self, seed):
        self.agent.reset()
        self.generator = torch.Generator(device=self.agent.device).manual_seed(seed)
        self.frame = None
        self.index = None
        self.pending = []
        self.continuation = None

    def new_step(self):
        self.agent.reset(preserve_memory=True)
        self.agent._visual_history.anchor = None
        self.pending.clear()
        self.continuation = None

    def _pixel_block(self, plan, rgb, pose, log):
        start = time.monotonic()
        agent = self.agent
        inputs, _ = agent._s1_inputs.prepare(plan, rgb, None, nextdit=True)
        deltas = agent.model.generate_traj(
            plan.latent, inputs, generator=self.generator, trajectory_noise=agent.s1_noise,
            trajectory_selector=agent._trajectory_selector, trajectory_pose=pose,
            trajectory_source=plan.source,
            num_inference_steps=agent.s1_steps, num_sample_trajs=32,
        )
        if deltas is None or not torch.isfinite(deltas).all().item():
            log['dit_rejection'] = True
            return None
        codes, path = traj_to_actions(deltas.clone(), return_trajectory=True)
        log.update(dit_ms=(time.monotonic()-start)*1000, prefix=path[:9].tolist(), trajectory=path.tolist())
        if not codes:
            log['empty_path'] = True
        return codes

    def observe(self, obs):
        if obs.collided:
            self.pending.clear()
            self.continuation = None
        if obs.index != self.index:
            self.frame = self.agent._capture_s2_frame(obs.rgb, pose=obs.pose)
            self.index = obs.index

    @torch.no_grad()
    def move(self, obs, instruction, down_view, info):
        agent = self.agent
        self.observe(obs)
        if self.pending:
            return self.pending.pop(0)
        if self.continuation is not None:
            plan, self.continuation = self.continuation, None
            if plan.instruction == instruction and obs.index == plan.source + 4:
                follow = dict(source=plan.source, pitch_level=plan.pitch_level)
                info.setdefault('continuations', []).append(follow)
                codes = self._pixel_block(plan, down_view(plan.pitch_level), obs.pose, follow)
                if codes is None:
                    return 'blocked'
                if codes:
                    self.pending = [MOVES[c-1] for c in codes[:4]]
                    return self.pending.pop(0)
                # Reobserve immediately if the tracked goal no longer suggests any motion.
        query = dict(instruction=instruction)
        info.setdefault('queries', []).append(query)
        start = time.monotonic()
        action, latent, pixel = agent.step_s2(obs.rgb, None, obs.pose, instruction, None, frame=self.frame)
        query['frames'] = [f.frame_id for f in agent._s2_input_frames]
        text = agent.llm_output.strip()
        query['reply'] = text
        down = None
        for level in range(1, self.down_limit+1):
            if text != '↓':
                break
            down = down_view(level)
            action, latent, pixel = agent.step_s2(down, None, obs.pose, instruction, None, look_down=True)
            text = agent.llm_output.strip()
            query['down_reply'] = text
            query.setdefault('down_replies', []).append(text)
        query['ms'] = (time.monotonic() - start) * 1000
        kind = reply_kind(text)
        if text == '↓':
            query['look_limit'] = True
            return 'invalid_plan'
        if action == [0] or kind == 'stop':
            return 'stop'
        if kind == 'arrow':
            codes = [code for code in agent.parse_actions(text) if code in (1, 2, 3)]
        elif kind == 'pixel' and latent is not None:
            rgb = down if down is not None else down_view()
            plan = SimpleNamespace(rgb_memory=rgb, latent=latent, instruction=instruction, source=obs.index,
                                   pitch_level=max(1, len(query.get('down_replies', ()))))
            codes = self._pixel_block(plan, rgb, obs.pose, query)
            if codes is None:
                return 'blocked'
            if not codes:
                # Same fallback as the first pixel prediction in HabitatVlnEvaluator.
                codes = [2]
            elif self.waypoint_blocks == 2 and len(codes) >= 4:
                self.continuation = plan
        else:
            return 'invalid_plan'
        if not codes:
            return 'invalid_plan'
        self.pending = [MOVES[c-1] for c in codes[:4]]
        return self.pending.pop(0)


class Hierarchy:
    """Keep model input and scored destination separate, even on the manual control."""
    needs_rgb = True

    def __init__(self, nav, arm, planner=None):
        self.nav = nav
        self.arm = arm
        self.planner = planner
        if arm not in ('direct', 'guide', 'sentence', 'lora', 'history_free', 'outline', 'rewrite', 'context'):
            raise ValueError(f'Unknown arm {arm}')
        if arm in ('lora', 'history_free', 'context') and planner is None:
            raise ValueError('LoRA arm requires a planner')
        if arm in ('outline', 'rewrite') and getattr(planner, 'uses_outline', False) is not True:
            raise ValueError('Select a route-outline planner for this arm')

    def reset(self, instruction, seed, *, guide=''):
        self.nav.reset(seed)
        self.previous = None
        self.turn_goal = None
        self.stalls = 0
        self.parts = []
        if self.arm == 'guide':
            if not guide:
                raise ValueError('Missing human instruction')
            self.parts = [guide, instruction]
        elif self.arm == 'sentence':
            self.parts = split_sentences(instruction)
        self.task = GoalTask('simulation', dict(goal=instruction, max_subtasks=6,
                                                total_time=10_000, step_time=32),
                             mode='direct' if self.arm == 'direct' else 'closed_loop')

    def propose(self, goal, history, rgb):
        if self.parts:
            if history and history[-1]['outcome'] != 'stop':
                return 'BLOCKED'
            return 'DONE' if len(history) == len(self.parts) else 'NEXT ' + self.parts[len(history)]
        return self.planner(goal, [] if self.arm == 'history_free' else history, rgb)

    def act(self, obs, down_view):
        task = self.task
        info = {}
        if self.arm == 'rewrite' and not task.completed and task.mode != 'direct':
            from internnav.model.utils.route_outline import InvalidOutline
            start = time.monotonic()
            try:
                outline = self.planner.outline(task.goal, obs.rgb)
            except InvalidOutline:
                return 'invalid_plan', dict(outline_error=True)
            info['outline'] = outline
            info['outline_ms'] = (time.monotonic()-start)*1000
            self.task = task = GoalTask('simulation', dict(goal=' '.join(outline), total_time=10_000),
                                        mode='direct')
        feedback = obs.collided if self.previous == 'move_forward' else None
        if feedback is not None:
            self.stalls = self.stalls+1 if feedback else 0
        if self.stalls >= 3:
            return 'blocked', dict(feedback='blocked')
        if task.update(obs.index, blocked=feedback):
            info['feedback'] = task.history[-1]['outcome']
        while not task.completed:
            if task.needs_plan:
                start = time.monotonic()
                planner = self.planner if self.arm in ('lora', 'outline', 'context') else self.propose
                task.plan(planner, obs.rgb, clock=lambda: obs.index)
                info.setdefault('plans', []).append(dict(
                    answer=task.active or task.status, ms=(time.monotonic()-start)*1000,
                    attempts=len(task.history),
                ))
                if task.completion_checks:
                    info['plans'][-1]['completion'] = task.completion_checks[-1]
                if task.outline and not task.history:
                    info['outline'] = list(task.outline)
                    info['outline_ms'] = info['plans'][-1]['ms']
                elif self.arm == 'outline' and task.status == 'invalid_plan' and not task.outline:
                    info['outline_error'] = True
                if self.arm == 'context':
                    self.turn_goal = None
                    if task.status == 'declared_done':
                        # Recheck the complete route and keep navigating if N1 disagrees.
                        info['verify_route'] = True
                        self.nav.new_step()
                        self.task = task = GoalTask('simulation', dict(goal=task.goal, total_time=10_000),
                                                    mode='direct')
                        continue
                    if task.active:
                        angle = relative_turn(task.active)
                        if angle is not None:
                            self.turn_goal = obs.pose[2] + angle
                if task.completed:
                    break
                if task.history:
                    self.nav.new_step()
            if self.turn_goal is not None:
                self.nav.observe(obs)
                delta = math.remainder(self.turn_goal - obs.pose[2], math.tau)
                info['turn_remaining_deg'] = math.degrees(delta)
                if abs(delta) <= math.radians(7.5):
                    task.update(obs.index, stopped=True)
                    info.setdefault('ends', []).append(dict(task.history[-1], source='odometry'))
                    self.turn_goal = None
                    continue
                result = 'turn_left' if delta > 0 else 'turn_right'
            else:
                result = self.nav.move(obs, task.instruction(), down_view, info)
            if result == 'stop':
                # A local STOP is never silently promoted to global success in the LoRA arm.
                task.update(obs.index, stopped=True)
                info.setdefault('ends', []).append(dict(task.history[-1]))
                continue
            self.previous = result
            return result, info
        status = {'declared_done': 'done', 'step_timeout': 'step_limit'}.get(task.status, task.status)
        return status, info


class Straight:
    """A language- and vision-free control. Stop after a fixed number of attempted translations."""
    needs_rgb = False

    def __init__(self, count):
        self.count = count

    def reset(self, instruction, seed, *, guide=''):
        pass

    def act(self, obs, down_view):
        return ('move_forward' if obs.index < self.count else 'done'), {}
