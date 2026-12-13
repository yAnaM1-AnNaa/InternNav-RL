"""CPU regression tests for the real scheduling code, without loading VLM weights.

Load the agent classes without their optional simulator/model imports. Their
production method bodies run unchanged with lightweight inference substitutes.
Run with: python -m unittest discover -s tests/unit_test -p test_latent_scheduling.py
"""
import ast
import copy
import importlib.util
import io
import json
import os
import re
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List
from unittest.mock import Mock, patch

import numpy as np
import torch
from flask import Flask, jsonify, request
from PIL import Image

from internnav.model.basemodel.internvla_n1.planning_memory import isaac_planar_pose
from internnav.model.utils.visual_history import VisualHistory
from internnav.model.utils.vln_utils import traj_to_actions
from internnav.utils.sys1_inputs import Sys1Inputs
from internnav.utils.trajectory_metrics import trajectory_prefix_error

ROOT = Path(__file__).resolve().parents[2]


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


planner_module = load_file('latent_planner', 'internnav/utils/latent_planner.py')
LatestLatentPlanner = planner_module.LatestLatentPlanner
PlanTiming = planner_module.PlanTiming
Task = load_file('instruction_task', 'internnav/utils/instruction_task.py').InstructionTask


class Output(SimpleNamespace):
    def __init__(self, **kwargs):
        super().__init__(output_action=None, output_latent=None, output_pixel=None,
                         output_trajectory=None, rgb_memory=None, depth_memory=None)
        self.__dict__.update(kwargs)


def load_definition(path, name, extra=None):
    tree = ast.parse((ROOT / path).read_text(encoding='utf-8'))
    node = next(node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name)
    node.decorator_list = []
    namespace = dict(globals(), S1Input=Output, S2Input=Output, S1Output=Output, S2Output=Output,
                     Agent=object, spaces=SimpleNamespace(Box=lambda **kwargs: None), AgentCfg=object)
    namespace.update(extra or {})
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROOT / path), 'exec'), namespace)
    return namespace[name]


RealAgent = load_definition('internnav/agent/internvla_n1_agent_realworld.py', 'InternVLAN1AsyncAgent')
SimAgent = load_definition('internnav/agent/internvla_n1_agent.py', 'InternVLAN1Agent')
create_app = load_definition('scripts/realworld/http_internvla_server.py', 'create_app',
                             {'CAMERA_POSE': np.eye(4), 'CAMERA_INTRINSIC': np.eye(4)})


def plan(number, stop=False):
    return Output(output_latent=None if stop else torch.full((1, 4, 8), float(number)),
                  output_action=[0] if stop else None,
                  rgb_memory=np.full((4, 4, 3), number, dtype=np.uint8),
                  depth_memory=np.full((4, 4), number, dtype=np.float32))


def make_agent():
    agent = RealAgent.__new__(RealAgent)
    agent.device = torch.device('cpu')
    agent._s1_inputs = Sys1Inputs(agent.device)
    agent._save_debug_frames = False
    agent._planner = LatestLatentPlanner()
    agent._step_lock = threading.Lock()
    agent._history_lock = threading.RLock()
    agent._anchor_prefix_cache = None
    agent._planning_memory = None
    agent._trajectory_selector = None
    agent._previous_trajectory = None
    agent._visual_history = VisualHistory()
    agent.resize_w = agent.resize_h = 4
    agent.episode_idx = 0
    agent._observation_idx = 0
    agent._tick_idx = 0
    agent.last_s2_idx = 0
    agent.PLAN_STEP_GAP = 1000
    agent.step_no_infer = Mock()
    agent.step_s1 = Mock(return_value=torch.zeros(1, 4, 3))
    return agent


def inputs(value=10):
    return (np.full((4, 4, 3), value, dtype=np.uint8), np.ones((4, 4), dtype=np.float32),
            np.eye(4), 'turn left then find the chair', np.eye(4))


class PlannerTests(unittest.TestCase):
    def test_latest_replaces_pending_and_keeps_active_snapshot(self):
        planner = LatestLatentPlanner()
        first, second, third = plan(1), plan(2), plan(3)
        planner.publish(0, first)
        generation, active = planner.take()
        planner.publish(generation, second)
        planner.publish(generation, third)
        self.assertIs(active, first)
        self.assertIs(planner.take()[1], third)
        self.assertIs(planner.take()[1], third)

    def test_initial_wait_and_reuse_while_worker_busy(self):
        planner = LatestLatentPlanner()
        started, release = threading.Event(), threading.Event()

        def infer():
            started.set()
            self.assertTrue(release.wait(3))
            return plan(2)

        planner.publish(0, plan(1))
        planner.take()
        self.assertTrue(planner.submit(infer))
        self.assertTrue(started.wait(3))
        try:
            self.assertFalse(planner.submit(infer))
            self.assertEqual(planner.take()[1].output_latent[0, 0, 0], 1)
        finally:
            release.set()
            planner._worker.join(3)
        self.assertEqual(planner.take()[1].output_latent[0, 0, 0], 2)

    def test_stop_overrides_pending_and_latches_until_reset(self):
        planner = LatestLatentPlanner()
        planner.publish(0, plan(1))
        generation, _ = planner.take()
        planner.publish(0, plan(2))
        planner.publish(0, plan(0, stop=True))
        planner.publish(0, plan(3))
        self.assertIsNone(planner.take()[1])
        self.assertFalse(planner.is_current(generation))
        self.assertFalse(planner.submit(lambda: plan(4)))
        planner.reset()
        planner.publish(0, plan(5))  # late result from the previous instruction
        planner.publish(1, plan(6))
        self.assertEqual(planner.take()[1].output_latent[0, 0, 0], 6)

    def test_failure_wakes_first_plan_waiter_and_allows_retry(self):
        planner = LatestLatentPlanner()
        planner.submit(Mock(side_effect=ValueError('bad image')))
        with self.assertRaisesRegex(RuntimeError, 'System 2 inference failed'):
            planner.take()
        planner._worker.join(3)
        self.assertTrue(planner.submit(lambda: plan(1)))
        self.assertEqual(planner.take()[1].output_latent[0, 0, 0], 1)
        planner.reset()

    def test_reset_discards_inflight_result(self):
        planner = LatestLatentPlanner()
        started, release = threading.Event(), threading.Event()

        def infer():
            started.set()
            self.assertTrue(release.wait(3))
            return plan(9)

        planner.submit(infer)
        self.assertTrue(started.wait(3))
        with ThreadPoolExecutor(1) as executor:
            resetting = executor.submit(planner.reset)
            try:
                # The generation changes before reset waits for the worker.
                deadline = time.monotonic() + 3
                while planner.is_current(0) and time.monotonic() < deadline:
                    time.sleep(0.001)
                self.assertFalse(planner.is_current(0))
            finally:
                release.set()
            resetting.result(3)
        planner.publish(1, plan(2))
        self.assertEqual(planner.take()[1].output_latent[0, 0, 0], 2)

    def test_take_wait_idle_waits_for_inflight_worker_instead_of_reusing_active(self):
        planner = LatestLatentPlanner()
        started, release = threading.Event(), threading.Event()
        planner.publish(0, plan(1))
        self.assertEqual(planner.take()[1].output_latent[0, 0, 0], 1)

        def infer():
            started.set()
            self.assertTrue(release.wait(3))
            return plan(2)

        self.assertTrue(planner.submit(infer))
        self.assertTrue(started.wait(3))
        with ThreadPoolExecutor(1) as executor:
            taking = executor.submit(planner.take, wait_idle=True)
            time.sleep(0.05)
            self.assertFalse(taking.done())
            release.set()
            _, latest = taking.result(3)
        self.assertEqual(latest.output_latent[0, 0, 0], 2)


class AgentTests(unittest.TestCase):
    def test_nextdit_reuses_processed_anchor_rgb_and_skips_depth(self):
        cache = Sys1Inputs(torch.device('cpu'))
        anchor = plan(1)
        with patch.object(cache, '_rgb', wraps=cache._rgb) as convert:
            rgb1, depth1 = cache.prepare(anchor, inputs(20)[0], None, nextdit=True)
            rgb2, depth2 = cache.prepare(anchor, inputs(40)[0], None, nextdit=True)
            self.assertEqual(convert.call_count, 3)
        self.assertEqual(rgb1.shape, (1, 2, 224, 224, 3))
        self.assertEqual(rgb1.dtype, torch.float32)
        self.assertIsNone(depth1)
        self.assertIsNone(depth2)
        torch.testing.assert_close(rgb1[:, 0], rgb2[:, 0])
        self.assertAlmostEqual(float(rgb1[0, 1, 0, 0, 0]), 20 / 255)
        self.assertAlmostEqual(float(rgb2[0, 1, 0, 0, 0]), 40 / 255)

    def test_replaced_pending_plans_are_counted_once_and_latest_plan_is_reused(self):
        agent = make_agent()
        started = time.monotonic()
        agent._tick_idx = 2
        agent._planner.publish(0, plan(1), timing=PlanTiming(0, started, 10.0))
        agent._planner.publish(0, plan(2), timing=PlanTiming(1, started, 11.0))
        first = agent.step(*inputs())
        second = agent.step(*inputs())
        self.assertEqual(first.metrics['s2_completed'], [{'s2_plan_id': 0, 's2_ms': 10.0},
                                                         {'s2_plan_id': 1, 's2_ms': 11.0}])
        self.assertEqual(first.metrics['s2_plan_id'], 1)
        self.assertEqual(first.metrics['s2_age_ticks'], 1)
        self.assertFalse(first.metrics['s2_reused'])
        self.assertEqual(second.metrics['s2_completed'], [])
        self.assertTrue(second.metrics['s2_reused'])
        self.assertIsNotNone(second.metrics['s1_ms'])
        json.dumps(second.metrics, allow_nan=False)

    def test_handoff_uses_the_published_plan_tick_across_repeated_polls(self):
        agent = make_agent()
        agent._trajectory_selector = SimpleNamespace(needs_plan_source=True, stats={})
        for tick in (0, 0, 2):
            if tick or not agent.step_s1.called:
                agent._planner.publish(0, plan(tick), timing=PlanTiming(tick, time.monotonic(), 3.))
            result = agent.step(*inputs())
            self.assertEqual(result.metrics['s2_plan_id'], tick)
            self.assertEqual(agent.step_s1.call_args.kwargs['plan_source'], tick)

    def test_optional_correction_checks_the_published_source_and_discards_its_state_on_stop(self):
        agent = make_agent()
        agent._stream_correction = Mock()
        agent._stream_correction.apply.side_effect = lambda xy, *a, **kw: (xy, {'source': a[2]})
        agent._planner.publish(0, plan(1), timing=PlanTiming(0, time.monotonic(), 8.0))
        rgb, depth, _, text, intrinsic = inputs()
        result = agent.step(rgb, depth, np.zeros(3), text, intrinsic)
        self.assertEqual(result.status, 'trajectory')
        self.assertEqual(result.metrics['trajectory_selection']['stream_correction']['source'], 0)
        self.assertIsNotNone(agent._previous_trajectory)
        agent._planner.publish(0, plan(2, stop=True))
        stopped = agent.step(rgb, depth, np.zeros(3), text, intrinsic)
        self.assertEqual(stopped.status, 'stop')
        agent._stream_correction.reset.assert_called_once()
        self.assertIsNone(agent._previous_trajectory)

    def test_expired_latent_holds_position_without_running_s1(self):
        agent = make_agent()
        agent._planner = LatestLatentPlanner(max_age_ticks=1)
        agent._tick_idx = 2
        agent._planner.publish(0, plan(1), timing=PlanTiming(0, time.monotonic(), 8.0))
        result = agent.step(*inputs())
        self.assertEqual(result.output_action, [-1])
        self.assertEqual(result.status, 'stale_plan')
        self.assertEqual(result.metrics['reason'], 'max_age_ticks')
        self.assertIsNone(result.output_trajectory)
        agent.step_s1.assert_not_called()
        self.assertEqual(agent.last_s2_idx, float('-inf'))

    def test_trajectory_selector_receives_measured_pose_and_blocks_without_stop(self):
        agent = make_agent()
        agent._planner.publish(0, plan(1))
        agent._trajectory_selector = SimpleNamespace(stats={'blocked': True, 'reason': 'no_risk_admissible_candidate'})
        agent.step_s1.return_value = None
        rgb, depth, _, instruction, intrinsic = inputs()
        pose = np.array([1.0, 2.0, 0.45])
        result = agent.step(rgb, depth, pose, instruction, intrinsic)
        self.assertIs(agent.step_s1.call_args.kwargs['pose'], pose)
        self.assertEqual(result.output_action, [-1])
        self.assertEqual(result.status, 'blocked')
        self.assertTrue(result.metrics['blocked'])
        self.assertEqual(result.metrics['reason'], 'no_risk_admissible_candidate')
        self.assertIsNone(result.output_trajectory)

    def test_s1_keeps_plan_until_finished_then_uses_newest_with_matching_frame(self):
        agent = make_agent()
        agent._planner.publish(0, plan(1))
        started, release = threading.Event(), threading.Event()
        seen = []

        def infer(latent, rgb, depth):
            seen.append((float(latent[0, 0, 0]), float(rgb[0, 0, 0, 0, 0])))
            if len(seen) == 1:
                started.set()
                self.assertTrue(release.wait(3))
            return torch.zeros(1, 4, 3)

        agent.step_s1 = infer
        with ThreadPoolExecutor(1) as executor:
            first = executor.submit(agent.step, *inputs())
            self.assertTrue(started.wait(3))
            try:
                agent._planner.publish(0, plan(2))
                agent._planner.publish(0, plan(3))
            finally:
                release.set()
            self.assertIsNotNone(first.result(3).output_trajectory)
        agent.step(*inputs(20))
        agent.step(*inputs(30))
        self.assertEqual([x[0] for x in seen], [1, 3, 3])
        self.assertAlmostEqual(seen[1][1], 3 / 255)

    def test_stop_received_during_s1_discards_trajectory(self):
        agent = make_agent()
        agent._planner.publish(0, plan(1))

        def infer(*args):
            agent._planner.publish(0, plan(0, stop=True))
            return torch.zeros(1, 4, 3)

        agent.step_s1 = infer
        result = agent.step(*inputs())
        self.assertEqual(result.output_action, [0])
        self.assertIsNone(result.output_trajectory)

    def test_initial_plan_is_generated_without_pixel_goal(self):
        agent = make_agent()
        agent.last_s2_idx = -100
        agent.PLAN_STEP_GAP = 4
        agent.step_s2 = Mock(return_value=(None, plan(7).output_latent, None))
        cold = agent.step(*inputs())
        self.assertEqual(cold.output_action, [-1])
        self.assertIsNone(cold.output_trajectory)
        self.assertEqual(agent.step_s1.call_count, 0)
        agent._planner.wait_idle()
        result = agent.step(*inputs())
        self.assertIsNotNone(result.output_trajectory)
        self.assertIsNone(result.output_action)
        self.assertEqual(agent.step_s1.call_args.args[0][0, 0, 0], 7)
        agent._planner.reset()

    def test_real_s2_routes_current_latents_for_all_non_stop_outputs(self):
        agent = make_agent()
        class Batch(dict):
            __getattr__ = dict.__getitem__

        prepared = Batch(input_ids=torch.tensor([[1, 2]]))
        agent._prepare_s2_inputs = Mock(return_value=(prepared, 1))
        decoder = Mock()
        agent.processor = SimpleNamespace(tokenizer=SimpleNamespace(decode=decoder))
        generation = SimpleNamespace(sequences=torch.tensor([[1, 2, 3]]))
        generator = Mock()
        agent.model = SimpleNamespace(generate_with_latents=generator)
        with tempfile.TemporaryDirectory() as directory:
            agent.save_dir = directory
            for text in ['←←', '↓', 'nothing visible', '123', '12 34', 'do not STOP here', 'STOP']:
                current = torch.randn(1, 4, 8)
                decoder.return_value = text
                generator.return_value = (generation, current)
                action, latent, pixel = agent.step_s2(*inputs())
                self.assertNotIn('memory_latents', generator.call_args.kwargs)
                if text == 'STOP':
                    self.assertEqual(action, [0])
                    self.assertIsNone(latent)
                else:
                    self.assertIsNone(action)
                    self.assertIs(latent, current)
                self.assertEqual(agent.llm_output, text)
                if text == '12 34':
                    self.assertEqual(pixel, [34, 12])

    def test_snapshot_preprocessing_does_not_block_camera_ingest(self):
        agent = make_agent()
        agent.snapshot_history = True
        started, release = threading.Event(), threading.Event()

        def prepare(*args, **kwargs):
            started.set()
            if not release.wait(5):
                raise AssertionError('Preprocessing never released')
            raise RuntimeError('End of mock preprocessing')

        agent._prepare_s2_inputs = prepare
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(agent.step_s2, *inputs())
            try:
                self.assertTrue(started.wait(2))
                acquired = agent._history_lock.acquire(timeout=0.5)
                if acquired:
                    agent._history_lock.release()
                self.assertTrue(acquired)
            finally:
                release.set()
            with self.assertRaisesRegex(RuntimeError, 'End of mock'):
                pending.result(timeout=2)

    def test_simulation_uses_s1_on_every_step_and_stop_preempts(self):
        agent = SimAgent.__new__(SimAgent)
        agent._planner = LatestLatentPlanner()
        agent._step_lock = threading.Lock()
        agent.mode = 'partial_async'
        agent.device = torch.device('cpu')
        agent._s1_inputs = Sys1Inputs(agent.device)
        agent.episode_step = 0
        agent._last_s2_step = 0
        agent.sys2_max_forward_step = 100
        agent.sys1_depth_threshold = 5
        agent.sys1_infer_times = 0
        agent.vis_debug = False
        agent.policy = SimpleNamespace(step_no_infer=Mock(),
            s1_step_latent=Mock(return_value=SimpleNamespace(idx=[2, 2, 1])))
        observation = {'rgb': inputs()[0], 'depth': inputs()[1][..., None], 'instruction': 'find chair'}
        first = plan(1)
        first.depth_memory = first.depth_memory[..., None]
        agent._planner.publish(0, first)
        self.assertEqual(agent.step([observation])[0]['action'], [2])
        self.assertEqual(agent.step([observation])[0]['action'], [2])
        self.assertEqual(agent.policy.s1_step_latent.call_count, 2)
        agent._planner.publish(0, plan(0, stop=True))
        self.assertEqual(agent.step([observation])[0]['action'], [0])
        self.assertEqual(agent.policy.s1_step_latent.call_count, 2)

    def test_simulation_sync_mode_waits_for_each_frame_s2(self):
        agent = SimAgent.__new__(SimAgent)
        agent._planner = LatestLatentPlanner()
        agent._step_lock = threading.Lock()
        agent.mode = 'sync'
        agent.device = torch.device('cpu')
        agent._s1_inputs = Sys1Inputs(agent.device)
        agent.camera_intrinsic = np.eye(4)
        agent.episode_step = 0
        agent._last_s2_step = -8
        agent.sys2_max_forward_step = 8
        agent.sys1_depth_threshold = 5
        agent.sys1_infer_times = 0
        agent.vis_debug = False
        seen_latents = []

        def fake_s2(rgb, depth, pose, instruction, intrinsic, frame=None):
            time.sleep(0.03)
            return plan(int(rgb[0, 0, 0]))

        def fake_s1(rgbs, depths, latent):
            seen_latents.append(int(latent[0, 0, 0]))
            return SimpleNamespace(idx=[1])

        agent.policy = SimpleNamespace(
            model=SimpleNamespace(get_system1_type=lambda: 'nextdit_async'),
            capture_s2_frame=Mock(side_effect=lambda rgb, pose=None: SimpleNamespace(frame_id=0)),
            s2_step=Mock(side_effect=fake_s2),
            step_no_infer=Mock(),
            s1_step_latent=Mock(side_effect=fake_s1),
        )
        obs1 = {'rgb': inputs(11)[0], 'depth': inputs(11)[1][..., None], 'instruction': 'find chair'}
        obs2 = {'rgb': inputs(22)[0], 'depth': inputs(22)[1][..., None], 'instruction': 'find chair'}
        agent.step([obs1])
        agent.step([obs2])
        self.assertEqual(seen_latents, [11, 22])
        self.assertEqual(agent.policy.step_no_infer.call_count, 0)
        agent._planner.reset()

    def test_simulation_records_s2_frame_before_next_step_no_infer(self):
        agent = SimAgent.__new__(SimAgent)
        agent._planner = LatestLatentPlanner()
        agent._step_lock = threading.Lock()
        agent.mode = 'partial_async'
        agent.device = torch.device('cpu')
        agent._s1_inputs = Sys1Inputs(agent.device)
        agent.camera_intrinsic = np.eye(4)
        agent.episode_step = 0
        agent._last_s2_step = -2
        agent.sys2_max_forward_step = 2
        agent.sys1_depth_threshold = 5
        agent.sys1_infer_times = 0
        agent.vis_debug = False
        first = plan(1)
        first.depth_memory = first.depth_memory[..., None]
        agent._planner.publish(0, first)
        order = []
        started, release = threading.Event(), threading.Event()

        def capture(rgb, pose=None):
            order.append(('s2_capture', int(rgb[0, 0, 0])))
            return SimpleNamespace(frame_id=len(order))

        def slow_s2(rgb, depth, pose, instruction, intrinsic, frame=None):
            started.set()
            self.assertTrue(release.wait(3))
            p = plan(int(rgb[0, 0, 0]))
            p.depth_memory = depth
            return p

        def record_only(rgb, depth, pose):
            order.append(('no_infer', int(rgb[0, 0, 0])))

        agent.policy = SimpleNamespace(
            capture_s2_frame=capture,
            s2_step=slow_s2,
            step_no_infer=record_only,
            s1_step_latent=Mock(return_value=SimpleNamespace(idx=[1])),
        )
        obs0 = {'rgb': inputs(10)[0], 'depth': inputs(10)[1][..., None], 'instruction': 'find chair'}
        obs1 = {'rgb': inputs(20)[0], 'depth': inputs(20)[1][..., None], 'instruction': 'find chair'}
        try:
            agent.step([obs0])
            self.assertTrue(started.wait(3))
            agent.step([obs1])
        finally:
            release.set()
            agent._planner.reset()
        self.assertEqual(order, [('s2_capture', 10), ('no_infer', 20)])

    def test_real_records_s2_frame_before_next_step_no_infer(self):
        agent = make_agent()
        agent._planner.publish(0, plan(1))
        agent.last_s2_idx = -100
        agent.PLAN_STEP_GAP = 4
        order = []
        started, release = threading.Event(), threading.Event()

        def capture(rgb, look_down=False, *, pose=None):
            order.append(('s2_capture', int(rgb[0, 0, 0])))
            return SimpleNamespace(frame_id=len(order))

        def slow_s2(rgb, depth, pose, instruction, intrinsic, look_down=False, *, frame=None):
            started.set()
            self.assertTrue(release.wait(3))
            return None, plan(int(rgb[0, 0, 0])).output_latent, None

        agent._capture_s2_frame = capture
        agent.step_s2 = slow_s2
        agent.step_no_infer = lambda rgb, depth, pose: order.append(('no_infer', int(rgb[0, 0, 0])))
        try:
            agent.step(*inputs(10))
            self.assertTrue(started.wait(3))
            agent.step(*inputs(20))
        finally:
            release.set()
            agent._planner.reset()
        self.assertEqual(order, [('s2_capture', 10), ('no_infer', 20)])

    def test_real_look_down_waits_for_busy_s2_and_does_not_pollute_history(self):
        agent = make_agent()
        agent._planner.publish(0, plan(1))
        agent.last_s2_idx = -100
        agent.PLAN_STEP_GAP = 10
        started, release = threading.Event(), threading.Event()

        def slow_s2(rgb, depth, pose, instruction, intrinsic, look_down=False, *, frame=None):
            if not look_down:
                started.set()
                self.assertTrue(release.wait(3))
                return None, plan(2).output_latent, None
            return None, plan(9).output_latent, [12, 34]

        agent.step_s2 = slow_s2
        agent.step(*inputs(10))
        self.assertTrue(started.wait(3))
        with ThreadPoolExecutor(1) as executor:
            looking = executor.submit(agent.step, *inputs(30), True)
            time.sleep(0.05)
            self.assertFalse(looking.done())
            release.set()
            result = looking.result(3)
        self.assertEqual(result.output_pixel, [12, 34])
        self.assertEqual(agent.step_s1.call_args.args[0][0, 0, 0], 9)
        self.assertEqual(agent.step_no_infer.call_count, 0)
        agent._planner.reset()

    def test_real_cold_start_holds_still_until_first_plan_and_repeats_after_reset(self):
        agent = make_agent()
        agent.last_s2_idx = float('-inf')
        agent.PLAN_STEP_GAP = 4
        started, release = threading.Event(), threading.Event()
        s2_calls = 0

        def slow_s2(rgb, depth, pose, instruction, intrinsic, look_down=False, *, frame=None):
            nonlocal s2_calls
            s2_calls += 1
            started.set()
            self.assertTrue(release.wait(3))
            return None, plan(int(rgb[0, 0, 0])).output_latent, None

        agent.step_s2 = slow_s2
        try:
            first = agent.step(*inputs(10))
            self.assertEqual(first.output_action, [-1])
            self.assertTrue(started.wait(3))
            # While S2 warms up, further polls hold still without spamming history or gap counter.
            second = agent.step(*inputs(10))
            self.assertEqual(second.output_action, [-1])
            self.assertEqual(agent.step_s1.call_count, 0)
            self.assertEqual(agent.step_no_infer.call_count, 0)
            self.assertEqual(agent._observation_idx, 1)
            self.assertEqual(s2_calls, 1)
            release.set()
            agent._planner.wait_idle()
            ready = agent.step(*inputs(11))
            self.assertIsNotNone(ready.output_trajectory)
            self.assertEqual(agent.step_s1.call_args.args[0][0, 0, 0], 10)
            # Resetting for the next task step re-enters cold start cleanly.
            started.clear()
            release.clear()
            agent._planner.reset()
            agent._observation_idx = 0
            agent.last_s2_idx = float('-inf')
            next_cold = agent.step(*inputs(20))
            self.assertEqual(next_cold.output_action, [-1])
            self.assertTrue(started.wait(3))
            self.assertEqual(s2_calls, 2)
        finally:
            release.set()
            agent._planner.reset()

    def test_simulation_cold_start_stands_still_then_waits_for_first_plan(self):
        agent = SimAgent.__new__(SimAgent)
        agent._planner = LatestLatentPlanner()
        agent._step_lock = threading.Lock()
        agent.mode = 'partial_async'
        agent.device = torch.device('cpu')
        agent._s1_inputs = Sys1Inputs(agent.device)
        agent.camera_intrinsic = np.eye(4)
        agent.episode_step = 0
        agent._last_s2_step = -8
        agent.sys2_max_forward_step = 8
        agent.sys1_depth_threshold = 5
        agent.sys1_infer_times = 0
        agent.vis_debug = False
        started, release = threading.Event(), threading.Event()
        seen_latents = []

        def slow_s2(rgb, depth, pose, instruction, intrinsic, frame=None):
            started.set()
            self.assertTrue(release.wait(3))
            p = plan(int(rgb[0, 0, 0]))
            p.depth_memory = depth
            return p

        def fake_s1(rgbs, depths, latent):
            seen_latents.append(int(latent[0, 0, 0]))
            return SimpleNamespace(idx=[1])

        agent.policy = SimpleNamespace(
            capture_s2_frame=Mock(side_effect=lambda rgb, pose=None: SimpleNamespace(frame_id=0)),
            s2_step=slow_s2,
            step_no_infer=Mock(),
            s1_step_latent=Mock(side_effect=fake_s1),
            reset=Mock(),
        )
        obs0 = {'rgb': inputs(15)[0], 'depth': inputs(15)[1][..., None], 'instruction': 'find chair'}
        obs1 = {'rgb': inputs(16)[0], 'depth': inputs(16)[1][..., None], 'instruction': 'find chair'}
        try:
            # Step 0 triggers S2 and returns stand_still (-1) without calling S1.
            self.assertEqual(agent.step([obs0])[0]['action'], [-1])
            self.assertEqual(agent.policy.s1_step_latent.call_count, 0)
            self.assertTrue(started.wait(3))
            # Step 1 waits for Step 0's S2 and then runs S1 with the fresh latent.
            with ThreadPoolExecutor(1) as executor:
                step1 = executor.submit(agent.step, [obs1])
                time.sleep(0.05)
                self.assertFalse(step1.done())
                release.set()
                self.assertEqual(step1.result(3)[0]['action'], [1])
            self.assertEqual(seen_latents, [15])
            # Resetting for the next task step re-enters cold start.
            started.clear()
            release.clear()
            agent.reset(preserve_memory=True)
            self.assertEqual(agent.step([obs1])[0]['action'], [-1])
            self.assertTrue(started.wait(3))
        finally:
            release.set()
            agent._planner.reset()


class SimulationInstructionTests(unittest.TestCase):
    def test_three_part_route_discards_late_motion_and_keeps_episode(self):
        path = 'internnav/evaluator/vln_distributed_evaluator.py'
        status = load_definition(path, 'runner_status_code')
        clock = Mock(side_effect=[0, 1, 2, 3, 7, 8, 9])
        evaluator_type = load_definition(path, 'VLNDistributedEvaluator', {
            'DistributedEvaluator': object, 'EvalCfg': object, 'InstructionTask': Task,
            'runner_status_code': status, 'monotonic': clock, 'time': time.time, 'log': Mock(),
        })
        evaluator = evaluator_type.__new__(evaluator_type)
        evaluator.instruction_tasks = [None]
        evaluator.eval_config = SimpleNamespace(agent=SimpleNamespace(model_name='internvla_n1'))
        evaluator.runner_status = np.array([status.NORMAL])
        evaluator.robot_name = 'h1'
        evaluator.robot_flash = True
        evaluator.fake_obs = {}
        evaluator.agent = Mock()
        evaluator.agent.step.side_effect = [
            [{'action': [0], 'ideal_flag': True}],
            [{'action': [1], 'ideal_flag': True}],
            [{'action': [0], 'ideal_flag': True}],
        ]
        config = {'name': 'route', 'instructions': {'a': 'hall', 'b': 'stairs', 'c': 'door'}, 'total_time': 12}
        evaluator.start_instruction_tasks([SimpleNamespace(data={'instruction_task': config})], [0])
        for step, word, expected in [(0, 'hall', 'stand_still'), (1, 'stairs', 'stand_still'), (2, 'door', 'stop')]:
            obs, actions = evaluator.get_action([{'instruction': ''}], [])
            self.assertIn(word, obs[0]['instruction'])
            self.assertEqual(actions.tolist(), [{'h1': {expected: []}}])
            self.assertEqual(evaluator.instruction_tasks[0].index, step + 1)
        self.assertEqual(evaluator.agent.reset.call_count, 2)
        for call in evaluator.agent.reset.call_args_list:
            self.assertEqual(call.args, ([0],))
            self.assertEqual(call.kwargs, {'preserve_memory': True})
        self.assertEqual(evaluator.instruction_tasks[0].step_outcomes, {'a': 'stop', 'b': 'step_timeout', 'c': 'stop'})


class HttpInstructionTests(unittest.TestCase):
    @staticmethod
    def post(client, reset=False, **metadata):
        image, depth = io.BytesIO(), io.BytesIO()
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(image, format='PNG')
        Image.fromarray(np.zeros((4, 4), dtype=np.uint16)).save(depth, format='PNG')
        image.seek(0)
        depth.seek(0)
        return client.post('/eval_dual', data={
            'json': json.dumps({'reset': reset, **metadata}), 'image': (image, 'rgb.png'), 'depth': (depth, 'depth.png')})

    def test_optional_odometry_is_validated_and_forwarded_with_image(self):
        agent = Mock()
        agent.step.return_value = Output(output_trajectory=np.zeros((3, 2)))
        client = create_app(agent, Task('route', {'instructions': {'a': 'walk'}})).test_client()
        self.assertEqual(self.post(client, reset=True, odom=[1, 2]).status_code, 400)
        agent.reset.assert_not_called()
        self.assertEqual(self.post(client, reset=True, odom=[1, 2, 0.3]).status_code, 200)
        np.testing.assert_allclose(agent.step.call_args.args[2], [1, 2, 0.3])
        self.assertEqual(self.post(client).status_code, 200)
        self.assertIsNone(agent.step.call_args.args[2])

    def test_stop_advances_instruction_preserving_memory_and_finishes_task(self):
        agent = SimpleNamespace(reset=Mock(), step=Mock(side_effect=[
            Output(output_trajectory=np.zeros((3, 2))), Output(output_action=[0]),
            Output(output_trajectory=np.zeros((3, 2))), Output(output_action=[0])]))
        task = Task('task', {'instructions': {'first': 'find chair', 'second': 'find door'}})
        client = create_app(agent, task).test_client()
        self.assertIn('trajectory', self.post(client, True).json)
        self.assertEqual(task.index, 0)
        self.assertEqual(self.post(client).json, {'discrete_action': [0]})
        self.assertEqual(task.index, 1)
        agent.reset.assert_called_with(preserve_memory=True)
        self.assertIn('trajectory', self.post(client).json)
        self.assertIn('find door', agent.step.call_args.args[3])
        self.assertTrue(self.post(client).json['task_completed'])
        self.assertTrue(task.completed)

    def test_inference_crossing_deadline_discards_trajectory(self):
        agent = Mock()
        agent.step.side_effect = [Output(output_trajectory=np.zeros((3, 2))), Output(output_action=[0])]
        task = Task('route', {'instructions': {'one': 'find chair', 'two': 'find door'}, 'total_time': 10})
        client = create_app(agent, task).test_client()
        with patch.dict(create_app.__globals__, time=SimpleNamespace(monotonic=Mock(side_effect=[0, 5, 6, 7, 8]))):
            self.assertEqual(self.post(client, True).json, {'discrete_action': [0]})
            agent.reset.assert_called_with(preserve_memory=True)
            terminal = self.post(client).json
            self.assertEqual(terminal['step_outcomes'], {'one': 'step_timeout', 'two': 'stop'})
            self.assertTrue(terminal['task_completed'])
            self.assertEqual(self.post(client).json, terminal)
            self.assertEqual(agent.step.call_count, 2)

    def test_final_step_timeout_returns_completion(self):
        agent = SimpleNamespace(reset=Mock(), step=Mock(return_value=Output(output_trajectory=np.zeros((3, 2)))))
        task = Task('task', {'instructions': {'only': 'find chair'}})
        client = create_app(agent, task).test_client()
        self.post(client, True)
        task.step_deadline = time.monotonic() - 1
        self.assertTrue(self.post(client).json['task_completed'])
        self.assertEqual(agent.step.call_count, 1)

    def test_cold_start_holds_still_without_advancing_task(self):
        agent = SimpleNamespace(reset=Mock(), step=Mock(side_effect=[
            Output(output_action=[-1]),
            Output(output_trajectory=np.zeros((3, 2))),
            Output(output_action=[-1]),
            Output(output_trajectory=np.zeros((3, 2))),
        ]))
        task = Task('task', {'instructions': {'first': 'find chair', 'second': 'find door'}})
        client = create_app(agent, task).test_client()
        self.assertEqual(self.post(client, True).json, {'discrete_action': [0], 'cold_start': True})
        self.assertEqual(task.index, 0)
        self.assertIn('trajectory', self.post(client).json)
        self.assertEqual(task.index, 0)
        # Timeout advances to step 2 and immediately holds still during step 2's cold start.
        task.step_deadline = time.monotonic() - 1
        self.assertEqual(self.post(client).json, {'discrete_action': [0], 'cold_start': True})
        self.assertEqual(task.index, 1)
        agent.reset.assert_called_with(preserve_memory=True)
        self.assertIn('trajectory', self.post(client).json)


if __name__ == '__main__':
    unittest.main()
