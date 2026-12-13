import copy
import itertools
import os
import re
import sys
import threading
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).parent.parent.parent))

from collections import OrderedDict

from PIL import Image
from transformers import AutoProcessor

from internnav.model.basemodel.internvla_n1.frame_embedding_cache import FrameEmbeddingCache
from internnav.model.basemodel.internvla_n1.internvla_n1 import AnchorPrefixCache, InternVLAN1ForCausalLM
from internnav.model.basemodel.internvla_n1.navigation_options import configure_navigation
from internnav.model.basemodel.internvla_n1.planning_memory import PlanningMemory
from internnav.model.utils.trajectory_selection import TrajectorySelector
from internnav.model.utils.visual_history import VisualHistory
from internnav.model.utils.vln_utils import S2Output, split_and_clean, traj_to_actions
from internnav.utils.latent_planner import LatestLatentPlanner
from internnav.utils.sys1_inputs import Sys1Inputs
from internnav.utils.trajectory_metrics import trajectory_prefix_error

DEFAULT_IMAGE_TOKEN = "<image>"


class InternVLAN1AsyncAgent:
    def __init__(self, args):
        self._planner = LatestLatentPlanner.from_environment()
        self._step_lock = threading.Lock()
        self._history_lock = threading.RLock()
        self._observation_idx = 0
        self._tick_idx = 0
        self._previous_trajectory = None
        self.device = torch.device(args.device)
        self._s1_inputs = Sys1Inputs(self.device)
        self._save_debug_frames = os.getenv('INTERNVL_SAVE_REALWORLD_DEBUG') == '1'
        self.save_dir = "test_data/" + datetime.now().strftime("%Y%m%d_%H%M%S")
        if self._save_debug_frames:
            os.makedirs(self.save_dir, exist_ok=True)
        print(f"args.model_path: {args.model_path}")
        self.model = InternVLAN1ForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=os.getenv('INTERNVL_ATTN_IMPLEMENTATION', 'flash_attention_2'),
            device_map={"": self.device},
        )
        self.model.eval()
        self.model.to(self.device)
        self.snapshot_history = os.getenv('INTERNVL_SNAPSHOT_HISTORY') == '1'
        self._trajectory_selector = TrajectorySelector.from_environment(self.device)
        self._stream_correction = None
        if weights := os.getenv('INTERNVL_STREAM_CORRECTION'):
            from internnav.model.utils.stream_correction import StreamCorrection
            self._stream_correction = StreamCorrection.load(weights, self._trajectory_selector)

        self.processor = AutoProcessor.from_pretrained(args.model_path)
        self.processor.tokenizer.padding_side = 'left'
        from internnav.model.basemodel.internvla_n1.frame_preprocessing import for_s2
        self._history_processor = for_s2(self.processor)

        self.resize_w = args.resize_w
        self.resize_h = args.resize_h
        self.num_history = args.num_history
        self.PLAN_STEP_GAP = args.plan_step_gap

        prompt = "You are an autonomous navigation assistant. Your task is to <instruction>. Where should you go next to stay on track? Please output the next waypoint's coordinates in the image. Please output STOP when you have successfully completed the task."
        answer = ""
        self.conversation = [{"from": "human", "value": prompt}, {"from": "gpt", "value": answer}]
        self.conjunctions = [
            'you can see ',
            'in front of you is ',
            'there is ',
            'you can spot ',
            'you are toward the ',
            'ahead of you is ',
            'in your sight is ',
        ]

        self.actions2idx = OrderedDict(
            {
                'STOP': [0],
                "↑": [1],
                "←": [2],
                "→": [3],
                "↓": [5],
            }
        )

        self._visual_history = VisualHistory()
        self._planning_memory = PlanningMemory.from_environment(self.model)
        configure_navigation(self)
        self._s2_input_frames = []
        self._frame_embedding_cache = FrameEmbeddingCache()
        self._anchor_prefix_cache = AnchorPrefixCache() if os.getenv('INTERNVL_ENABLE_ANCHOR_PREFIX_CACHE') == '1' else None
        self.episode_idx = 0
        self.conversation_history = []
        self.llm_output = ""
        self.past_key_values = None
        self.last_s2_idx = float('-inf')

        # output
        self.output_action = None
        self.output_latent = None
        self.output_pixel = None
        self.pixel_goal_rgb = None
        self.pixel_goal_depth = None

    def reset(self, *, preserve_memory=False):
        with self._step_lock:
            self._planner.reset()
            with self._history_lock:
                self._reset_state(preserve_memory=preserve_memory)

    def _reset_state(self, *, preserve_memory=False):
        self._observation_idx = 0
        self._tick_idx = 0
        self._previous_trajectory = None
        self._s1_inputs.reset()
        if getattr(self, 's1_noise', None) is not None:
            self.s1_noise.reset()
        if self._trajectory_selector is not None:
            self._trajectory_selector.reset()
        if getattr(self, '_stream_correction', None) is not None:
            self._stream_correction.reset()
        self.last_s2_idx = float('-inf')
        self.conversation_history = []
        self.llm_output = ""
        self.input_images = []
        self._s2_input_frames = []
        self.past_key_values = None
        if self._anchor_prefix_cache is not None:
            self._anchor_prefix_cache = AnchorPrefixCache()
        if preserve_memory:
            self._visual_history.subtask_boundary()
        else:
            if self._planning_memory is not None:
                self._planning_memory.reset()
            self._visual_history = VisualHistory()
            self._frame_embedding_cache = FrameEmbeddingCache()
            if getattr(self, '_history_processor', None) is not None:
                self._history_processor.image_processor.clear()
            self.episode_idx = 0

        self.output_action = None
        self.output_latent = None
        self.output_pixel = None
        self.pixel_goal_rgb = None
        self.pixel_goal_depth = None

        self.save_dir = "test_data/" + datetime.now().strftime("%Y%m%d_%H%M%S")
        if self._save_debug_frames:
            os.makedirs(self.save_dir, exist_ok=True)

    def parse_actions(self, output):
        action_patterns = '|'.join(re.escape(action) for action in self.actions2idx)
        regex = re.compile(action_patterns)
        matches = regex.findall(output)
        actions = [self.actions2idx[match] for match in matches]
        actions = itertools.chain.from_iterable(actions)
        return list(actions)

    def step_no_infer(self, rgb, depth, pose):
        self._save_frame(self._capture_s2_frame(rgb, pose=pose))

    def _capture_s2_frame(self, rgb, look_down=False, *, pose=None):
        with self._history_lock:
            image = Image.fromarray(rgb).convert('RGB')
            if not look_down:
                image = image.resize((self.resize_w, self.resize_h))
                self.episode_idx += 1
            frame = self._visual_history.capture(image, look_down=look_down, pose=pose)
            if self._planning_memory is not None:
                self._planning_memory.observe(frame.frame_id, pose)
            return frame

    def _save_frame(self, frame):
        if not self._save_debug_frames:
            return
        suffix = '_look_down' if frame.look_down else ''
        frame.image.save(f"{self.save_dir}/debug_raw_{frame.history_index: 04d}{suffix}.jpg")

    def trajectory_tovw(self, trajectory, kp=1.0):
        subgoal = trajectory[-1]
        linear_vel, angular_vel = kp * np.linalg.norm(subgoal[:2]), kp * subgoal[2]
        linear_vel = np.clip(linear_vel, 0, 0.5)
        angular_vel = np.clip(angular_vel, -0.5, 0.5)
        return linear_vel, angular_vel

    def _infer_plan(self, rgb, depth, pose, instruction, intrinsic, look_down, frame):
        # Separate CUDA stream allows the independent S1/S2 paths to overlap.
        stream = getattr(self, '_s2_stream', None)
        if stream is None and self.device.type == 'cuda':
            stream = torch.cuda.Stream(device=self.device)
            self._s2_stream = stream
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            try:
                action, latent, pixel = self.step_s2(rgb, depth, pose, instruction, intrinsic, look_down, frame=frame)
            finally:
                if stream is not None:
                    stream.synchronize()
        return S2Output(
            output_action=action,
            output_latent=latent,
            output_pixel=pixel,
            rgb_memory=rgb,
            depth_memory=depth,
        )

    def step(self, rgb, depth, pose, instruction, intrinsic, look_down=False):
        # HTTP callers and instruction resets must not overlap S1 invocations.
        with self._step_lock:
            return self._step(rgb, depth, pose, instruction, intrinsic, look_down)

    def _submit_plan(self, rgb, depth, pose, instruction, intrinsic, look_down, tick, captured_at):
        # Reserve the frame before another observation can enter the timeline.
        frame = self._capture_s2_frame(rgb, look_down, pose=pose)
        if self._visual_history.landmarks is not None:
            with self._history_lock:
                self._visual_history.reserve(frame, self.num_history)
        submitted = self._planner.submit(
            self._infer_plan, rgb.copy(), depth.copy(), copy.deepcopy(pose), instruction,
            copy.deepcopy(intrinsic), look_down, frame, source_tick=tick, captured_at=captured_at,
        )
        if submitted:
            self.last_s2_idx = self._observation_idx
        else:
            self._save_frame(frame)
        return submitted

    def _step(self, rgb, depth, pose, instruction, intrinsic, look_down):
        captured_at = time.monotonic()
        tick = self._tick_idx
        self._tick_idx += 1
        submitted = False
        if look_down:
            # Wait for any prior S2 turn so look_down builds on the latest conversation/output.
            self._planner.wait_idle()

        # Cold start at the beginning of each task step (after __init__ or reset):
        # trigger the initial S2 inference in the background and hold still until
        # the first latent (or STOP/error) is ready, without polling duplicate frames
        # into visual history or advancing the step gap counter.
        if not look_down and not self._planner.has_result:
            if self._planner.can_submit:
                self._observation_idx += 1
                submitted = self._submit_plan(rgb, depth, pose, instruction, intrinsic, look_down, tick, captured_at)
            return self._finish_tick(tick, 'cold_start', action=[-1], submitted=submitted)

        self._observation_idx += 1
        due = self._observation_idx - self.last_s2_idx > self.PLAN_STEP_GAP
        if (due or look_down) and self._planner.can_submit:
            submitted = self._submit_plan(rgb, depth, pose, instruction, intrinsic, look_down, tick, captured_at)
        elif not look_down:
            self.step_no_infer(rgb, depth, pose)

        try:
            _, plan, timing = self._planner.take_snapshot(wait_idle=look_down)
        except RuntimeError:
            self.last_s2_idx = float('-inf')
            raise
        if plan is None:
            return self._finish_tick(tick, 'stop', action=[0], timing=timing, submitted=submitted)
        stale = self._planner.stale_reason(timing, tick)
        if stale:
            self.last_s2_idx = float('-inf')
            return self._finish_tick(tick, 'stale_plan', action=[-1], timing=timing, submitted=submitted, reason=stale)
        selector = self._trajectory_selector
        if look_down and selector is not None and selector.risk is not None:
            selector.block('uncalibrated_camera_pose')
            return self._finish_tick(tick, 'blocked', action=[-1], timing=timing, submitted=submitted,
                                     selection=selector.stats)

        # Keep this complete plan snapshot until this S1 inference has finished.
        system1_type = getattr(getattr(self, 'model', None), 'get_system1_type', lambda: '')()
        started = time.monotonic()
        rgbs, depths = self._s1_inputs.prepare(plan, rgb, depth, nextdit='nextdit' in system1_type)
        pose_kwargs = {} if selector is None else {'pose': pose}
        if getattr(selector, 'needs_plan_source', False):
            pose_kwargs['plan_source'] = timing.source_tick if timing else None
        with torch.no_grad():
            trajectories = self.step_s1(plan.output_latent, rgbs, depths, **pose_kwargs)
            trajectory = None if trajectories is None else traj_to_actions(trajectories, use_discrate_action=False)
        selection = None if selector is None else selector.stats
        correction = getattr(self, '_stream_correction', None)
        if correction is not None and trajectory is not None:
            trajectory, audit = correction.apply(trajectory, pose, tick, timing.source_tick if timing else None,
                                                 look_down=look_down)
            selection = dict(selection or {}, stream_correction=audit)
        s1_ms = (time.monotonic() - started) * 1000
        tick_metrics = {'timing': timing, 'submitted': submitted, 's1_ms': s1_ms, 'selection': selection}
        if trajectory is None:
            self.last_s2_idx = float('-inf')
            return self._finish_tick(tick, 'blocked', action=[-1], **tick_metrics)
        stale = self._planner.stale_reason(timing, tick)
        if stale:
            self.last_s2_idx = float('-inf')
            if selector is not None:
                selector.reset()
            return self._finish_tick(tick, 'stale_plan', action=[-1], reason=stale, **tick_metrics)
        return self._finish_tick(tick, 'trajectory', trajectory=trajectory, pixel=plan.output_pixel,
                                 pose=pose, **tick_metrics)

    def _finish_tick(self, tick, status, *, action=None, trajectory=None, pixel=None, pose=None, **metrics):
        measured = (trajectory is not None and np.isfinite(trajectory).all()
                    and np.shape(pose) == (3,) and np.isfinite(pose).all())
        error = None
        if measured and self._previous_trajectory is not None:
            error = trajectory_prefix_error(*self._previous_trajectory, trajectory, pose)
        event = self._planner.finish_tick(tick, status, trajectory_prefix_error_m=error, **metrics)
        if event['status'] != 'trajectory' and getattr(self, '_stream_correction', None) is not None:
            self._stream_correction.reset()
            self._previous_trajectory = None
        if event['status'] == 'stop':
            action, trajectory, pixel = [0], None, None
        elif trajectory is not None:
            self._previous_trajectory = (trajectory, tuple(pose)) if measured else None
        return S2Output(output_action=action, output_trajectory=trajectory, output_pixel=pixel,
                        status=event['status'], metrics=event)

    def _prepare_s2_inputs(self, rgb, depth, pose, instruction, intrinsic, look_down, *, frame=None):
        if frame is None:
            frame = self._capture_s2_frame(rgb, look_down, pose=pose)
        self._save_frame(frame)

        if not look_down:
            self.conversation_history = []
            self.past_key_values = None

            sources = copy.deepcopy(self.conversation)
            sources[0]["value"] = sources[0]["value"].replace('<instruction>.', instruction)
            # Pin the immutable images, then allow S1 to append observations
            # while Qwen prepares its tensors and copies them to the device.
            with self._history_lock:
                history = self._visual_history.select(frame, self.num_history)
            if history:
                placeholder = (DEFAULT_IMAGE_TOKEN + '\n') * len(history)
                sources[0]["value"] += f' These are your historical observations: {placeholder}.'

            self._s2_input_frames = [*history, frame]
            self.input_images = [entry.image for entry in self._s2_input_frames]
            input_img_id = 0
        else:
            self._s2_input_frames.append(frame)
            self.input_images.append(frame.image)
            input_img_id = -1
            assert self.llm_output != "", "Last llm_output should not be empty when look down"
            sources = [{"from": "human", "value": ""}, {"from": "gpt", "value": ""}]
            self.conversation_history.append(
                {'role': 'assistant', 'content': [{'type': 'text', 'text': self.llm_output}]}
            )

        prompt = self.conjunctions[0] + DEFAULT_IMAGE_TOKEN
        sources[0]["value"] += f" {prompt}."
        prompt_instruction = copy.deepcopy(sources[0]["value"])
        parts = split_and_clean(prompt_instruction)

        content = []
        for i in range(len(parts)):
            if parts[i] == "<image>":
                content.append({"type": "image", "image": self.input_images[input_img_id]})
                input_img_id += 1
            else:
                content.append({"type": "text", "text": parts[i]})

        self.conversation_history.append({'role': 'user', 'content': content})

        text = self.processor.apply_chat_template(self.conversation_history, tokenize=False, add_generation_prompt=True)

        processor = getattr(self, '_history_processor', None) or self.processor
        inputs = processor(text=[text], images=self.input_images, return_tensors="pt").to(self.device)
        return inputs, frame.history_index + (not frame.look_down)

    def step_s2(self, rgb, depth, pose, instruction, intrinsic, look_down=False, *, frame=None):
        # A single S2 worker owns the conversation. Reset waits for this worker.
        with nullcontext() if getattr(self, 'snapshot_history', False) else self._history_lock:
            frame_kwargs = {'frame': frame} if frame is not None else {}
            inputs, inference_idx = self._prepare_s2_inputs(
                rgb, depth, pose, instruction, intrinsic, look_down, **frame_kwargs
            )
        with self._history_lock:
            frames = getattr(self, '_s2_input_frames', ())
            frame = frames[-1] if frames else None
            cache_kwargs = (
                self._visual_history.generation_kwargs(frames, self._frame_embedding_cache, self._anchor_prefix_cache)
                if frames else {}
            )
        t0 = time.time()
        with torch.no_grad():
            kwargs = dict(inputs, **cache_kwargs, max_new_tokens=128, do_sample=False)
            if getattr(self, 'query_order', 'prefill') == 'answer_first':
                kwargs.update(answer_first=True, reuse_answer_cache=self.reuse_answer_cache)
            if self._planning_memory is None:
                outputs, trajectory_latents = self.model.generate_with_latents(**kwargs)
            else:
                outputs, trajectory_latents = self._planning_memory.generate(self.model, frame.frame_id, **kwargs)
        output_ids = outputs.sequences

        t1 = time.time()
        self.llm_output = self.processor.tokenizer.decode(
            output_ids[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        if self._save_debug_frames:
            with open(f"{self.save_dir}/llm_output_{inference_idx: 04d}.txt", 'w', encoding='utf-8') as f:
                f.write(self.llm_output)
        self.last_output_ids = output_ids[0]
        print(f"output {inference_idx}  {self.llm_output} cost: {t1 - t0}s")
        if re.fullmatch(r'\s*STOP[.!。！]?\s*', self.llm_output, flags=re.IGNORECASE):
            return [0], None, None
        # Coordinates remain diagnostic output; every non-STOP reply supplies a plan.
        coordinates = re.fullmatch(r'\s*(\d+)\s+(\d+)\s*', self.llm_output)
        pixel_goal = None
        if coordinates:
            pixel_goal = [int(coordinates[2]), int(coordinates[1])]
            if frame is not None:
                with self._history_lock:
                    self._visual_history.set_anchor(frame)
        return None, trajectory_latents, pixel_goal

    def step_s1(self, latent, rgb, depth, *, pose=None, plan_source=None):
        selector = self._trajectory_selector
        selection_kwargs = {} if selector is None else {'trajectory_selector': selector, 'trajectory_pose': pose}
        if plan_source is not None:
            selection_kwargs['trajectory_source'] = plan_source
        generator = getattr(self, '_s1_generator', None)
        if generator is not None:
            selection_kwargs['generator'] = generator
        if getattr(self, 's1_noise', None) is not None and self.s1_noise.mode != 'independent':
            selection_kwargs['trajectory_noise'] = self.s1_noise
        if getattr(self, 's1_steps', 10) != 10:
            selection_kwargs['num_inference_steps'] = self.s1_steps
        return self.model.generate_traj(latent, rgb, depth, **selection_kwargs)
