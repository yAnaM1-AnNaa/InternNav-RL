"""Exercise visual-history selection through both System 2 entry points on CPU."""

import ast
import copy
import itertools
import re
import tempfile
import threading
import time
import unittest
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Union

import numpy as np
import torch
from internnav.model.basemodel.internvla_n1.planning_memory import PlanningMemory, PlanningMemoryAdapter
from PIL import Image

from internnav.model.utils.visual_history import VisualHistory

ROOT = Path(__file__).resolve().parents[2]

def load_definition(path, name, namespaces=None):
    text = (ROOT / path).read_text(encoding='utf-8')
    node = next(node for node in ast.parse(text).body if getattr(node, 'name', None) == name)
    namespace = globals() if namespaces is None else {**globals(), **namespaces}
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), namespace)
    return namespace[name]


POLICY = 'internnav/model/basemodel/internvla_n1/internvla_n1_policy.py'
REAL_AGENT = 'internnav/agent/internvla_n1_agent_realworld.py'
TOKEN = '<image>'


class Batch(dict):
    input_ids = np.array([[1, 2]])

    def to(self, device):
        return self


class Processor:
    tokenizer = SimpleNamespace(decode=lambda outputs, **kwargs: outputs[0])

    def apply_chat_template(self, history, **kwargs):
        return history

    def __call__(self, *, text, images, **kwargs):
        assert sum(content['type'] == 'image' for message in text[0] for content in message['content']) == len(images)
        return Batch()


class VisualHistoryTests(unittest.TestCase):
    def test_uniform_sampling_before_and_after_anchor(self):
        history = VisualHistory()
        frames = [history.capture(None) for _ in range(15)]
        self.assertEqual([f.frame_id for f in history.select(frames[5], 3)], [0, 2, 4])
        history.set_anchor(frames[2])
        history.set_anchor(frames[3])
        self.assertEqual([f.frame_id for f in history.select(frames[14], 8)], [2, 3, 6, 9, 13])
        self.assertEqual([f.frame_id for f in history.select(frames[5], 8)], [2, 3, 4])
        self.assertEqual([f.frame_id for f in history.select(frames[3], 0)], [2])

    def test_delayed_inference_uses_look_down_capture_and_reset_preserves_timeline(self):
        for filename, name, realworld in (
            (POLICY, 'InternVLAN1Net', False),
            (REAL_AGENT, 'InternVLAN1AsyncAgent', True),
        ):
            with self.subTest(realworld=realworld), tempfile.TemporaryDirectory() as directory:
                self.exercise_agent(filename, name, realworld, directory)

    def exercise_agent(self, filename, name, realworld, directory):
        definitions = {
            'PreTrainedModel': object,
            'InternVLAN1ModelConfig': object,
            'ModelCfg': object,
            'DEFAULT_IMAGE_TOKEN': TOKEN,
            'split_and_clean': lambda text: [part for part in re.split(r'(<image>)', text) if part],
            'torch': SimpleNamespace(no_grad=nullcontext),
            'S2Output': lambda: SimpleNamespace(output_action=None, output_pixel=None),
            'FrameEmbeddingCache': object,
            'AnchorPrefixCache': object,
            'datetime': SimpleNamespace(now=lambda: SimpleNamespace(strftime=lambda _: '')),
            'os': SimpleNamespace(makedirs=lambda *args, **kwargs: None),
        }
        cls = load_definition(filename, name, definitions)
        agent = cls.__new__(cls)
        agent._history_lock = threading.RLock()
        agent._step_lock = threading.Lock()
        agent._planner = SimpleNamespace(reset=lambda: None)
        agent._planning_memory = PlanningMemory(PlanningMemoryAdapter(16, 4))
        agent._visual_history = VisualHistory()
        agent._frame_embedding_cache = object()
        agent._anchor_prefix_cache = object()
        agent._s2_input_frames = []
        agent.DEFAULT_IMAGE_TOKEN = TOKEN
        agent.resize_w = agent.resize_h = 2
        agent.num_history = 7
        agent.episode_idx = 0
        agent.device = 'cpu'
        agent.conversation = [{'from': 'human', 'value': 'Find <instruction>.'}]
        agent.conjunctions = ['here is ']
        agent.processor = Processor()
        agent.save_dir = directory

        entered, release = threading.Event(), threading.Event()
        calls = []
        replies = iter(['look down', '12 34', 'STOP', '90 80', 'STOP'])

        def generate(**kwargs):
            self.assertNotIn('memory_latents', kwargs)
            calls.append(kwargs)
            reply = next(replies)
            if reply == '12 34':
                entered.set()
                if not release.wait(3):
                    raise RuntimeError('Test did not release System 2 generation')
            return SimpleNamespace(sequences=[[1, 2, reply]]), torch.ones(1, 4, 16)

        def rgb(value):
            return np.full((3, 4, 3), value, dtype=np.uint8)

        def record(value):
            agent.step_no_infer(rgb(value), None, (value, 0, 0))

        agent.model = SimpleNamespace(generate_with_latents=generate)
        infer = agent.step_s2 if realworld else agent.s2_step
        reserve = agent._capture_s2_frame if realworld else agent.capture_s2_frame

        record(10)
        reserved = reserve(rgb(20), pose=(20, 0, 0))
        record(30)
        infer(rgb(20), None, None, 'chair', None, frame=reserved)
        self.assertEqual(calls[-1]['frame_ids'], (0, 1))
        self.assertIsNone(agent._visual_history.anchor)

        with ThreadPoolExecutor(1) as pool:
            args = (rgb(40), None, (40, 0, 0), 'chair', None, True)
            future = pool.submit(infer, *args)
            try:
                self.assertTrue(entered.wait(3))
                for value in range(50, 120, 10):
                    record(value)
            finally:
                release.set()
            future.result(timeout=3)

        anchor = agent._visual_history.anchor
        self.assertEqual(anchor.frame_id, 3)
        self.assertEqual(anchor.image.getpixel((0, 0)), (40, 40, 40))
        self.assertEqual(anchor.image.size, (4, 3))
        infer(rgb(115), None, (115, 0, 0), 'chair', None, True)
        old_prefix_cache = agent._anchor_prefix_cache
        old_embedding_cache = agent._frame_embedding_cache

        agent.reset(preserve_memory=True)
        agent.save_dir = directory
        self.assertIsNot(agent._anchor_prefix_cache, old_prefix_cache)
        self.assertIs(agent._frame_embedding_cache, old_embedding_cache)
        infer(rgb(120), None, (120, 0, 0), 'door', None)
        self.assertEqual(calls[-1]['plan_prefix'].shape, (1, 6, 16))
        self.assertEqual(calls[-1]['frame_ids'], (3, 4, 6, 8, 10, 12))
        self.assertIs(calls[-1]['anchor_prefix_cache'], agent._anchor_prefix_cache)
        self.assertIs(agent._visual_history.anchor, anchor)

        agent.reset()
        agent.save_dir = directory
        self.assertIsNot(agent._frame_embedding_cache, old_embedding_cache)
        self.assertIsNone(agent._visual_history.anchor)
        infer(rgb(130), None, None, 'table', None)
        self.assertIsNone(calls[-1]['plan_prefix'])
        self.assertEqual(calls[-1]['frame_ids'], (0,))
        self.assertNotIn('anchor_prefix_cache', calls[-1])


if __name__ == '__main__':
    unittest.main()
