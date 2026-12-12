import copy
import itertools
import os
import re
import threading
from collections import OrderedDict
from typing import Union

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, PreTrainedModel

from internnav.configs.model.base_encoders import ModelCfg
from internnav.model.basemodel.internvla_n1.frame_embedding_cache import FrameEmbeddingCache
from internnav.model.basemodel.internvla_n1.internvla_n1 import (
    AnchorPrefixCache,
    InternVLAN1ForCausalLM,
    InternVLAN1ModelConfig,
)
from internnav.model.basemodel.internvla_n1.navigation_options import configure_navigation
from internnav.model.basemodel.internvla_n1.planning_memory import PlanningMemory
from internnav.model.utils.trajectory_selection import TrajectorySelector
from internnav.model.utils.visual_history import VisualHistory
from internnav.model.utils.vln_utils import (
    S1Output,
    S2Output,
    chunk_token,
    split_and_clean,
    traj_to_actions,
)


class InternVLAN1Net(PreTrainedModel):
    config_class = InternVLAN1ModelConfig

    def __init__(self, config: Union[InternVLAN1ModelConfig, ModelCfg]):
        super().__init__(config)
        self.model_config = ModelCfg(**config.model_cfg['model'])

        self.model = InternVLAN1ForCausalLM.from_pretrained(
            self.model_config.model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=os.getenv('INTERNVL_ATTN_IMPLEMENTATION', 'flash_attention_2'),
            device_map={"": self.model_config.device},
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_config.model_path, use_fast=True)
        self.processor = AutoProcessor.from_pretrained(self.model_config.model_path)
        self.processor.tokenizer = self.tokenizer
        self.processor.tokenizer.padding_side = 'left'
        from internnav.model.basemodel.internvla_n1.frame_preprocessing import for_s2
        self._history_processor = for_s2(self.processor)

        self.init_prompts()

        self.num_frames = self.model_config.num_frames
        self.num_history = self.model_config.num_history
        self.num_future_steps = self.model_config.num_future_steps
        self.continuous_traj = self.model_config.continuous_traj
        self._trajectory_selector = TrajectorySelector.from_environment(self.model.device)
        if self._trajectory_selector is not None and not self.continuous_traj:
            raise ValueError('Trajectory selection requires continuous NextDiT outputs before action conversion')
        self.resize_w = self.model_config.resize_w
        self.resize_h = self.model_config.resize_h

        self._visual_history = VisualHistory()
        self._planning_memory = PlanningMemory.from_environment(self.model)
        configure_navigation(self)
        self._s2_input_frames = []
        self._frame_embedding_cache = FrameEmbeddingCache()
        self._anchor_prefix_cache = AnchorPrefixCache() if os.getenv('INTERNVL_ENABLE_ANCHOR_PREFIX_CACHE') == '1' else None
        self.episode_idx = 0  # S2's episode idx is different from the system's idx
        self.conversation_history = []  # Multi-turn conversation exists when looking down
        self.llm_output = ""
        self._history_lock = threading.RLock()

    def init_prompts(self):
        self.DEFAULT_IMAGE_TOKEN = "<image>"
        # For absolute pixel goal
        prompt = "You are an autonomous navigation assistant. Your task is to <instruction>. Where should you go next to stay on track? Please output the next waypoint\'s coordinates in the image. Please output STOP when you have successfully completed the task."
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

    def reset(self, *, preserve_memory=False):
        with self._history_lock:
            if getattr(self, 's1_noise', None) is not None:
                self.s1_noise.reset()
            if self._trajectory_selector is not None:
                self._trajectory_selector.reset()
            self.conversation_history = []
            self.llm_output = ""
            self.input_images = []
            self._s2_input_frames = []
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

    def parse_actions(self, output):
        action_patterns = '|'.join(re.escape(action) for action in self.actions2idx)
        regex = re.compile(action_patterns)
        matches = regex.findall(output)
        actions = [self.actions2idx[match] for match in matches]
        actions = itertools.chain.from_iterable(actions)
        return list(actions)

    def capture_s2_frame(self, rgb, look_down=False, *, pose=None):
        with self._history_lock:
            image = Image.fromarray(rgb).convert('RGB')
            if not look_down:
                image = image.resize((self.resize_w, self.resize_h))
                self.episode_idx += 1
            frame = self._visual_history.capture(image, look_down=look_down, pose=pose)
            if self._planning_memory is not None:
                self._planning_memory.observe(frame.frame_id, pose)
            return frame

    def step_no_infer(self, rgb, depth, pose):
        self.capture_s2_frame(rgb, pose=pose)

    def _prepare_s2_inputs(self, rgb, depth, pose, instruction, intrinsic, look_down=False, *, frame=None):
        if frame is None:
            frame = self.capture_s2_frame(rgb, look_down, pose=pose)

        # 2. Prepare input for the model
        if not look_down:
            # Clear conversation history when not looking down, provide normal image history and instruction
            self.conversation_history = []
            # 2.1 instruction
            sources = copy.deepcopy(self.conversation)
            sources[0]["value"] = sources[0]["value"].replace('<instruction>.', instruction)
            # 2.2 images
            history = self._visual_history.select(frame, self.num_history)
            if history:
                placeholder = (self.DEFAULT_IMAGE_TOKEN + '\n') * len(history)
                sources[0]["value"] += f' These are your historical observations: {placeholder}.'

            self._s2_input_frames = [*history, frame]
            self.input_images = [entry.image for entry in self._s2_input_frames]
            input_img_id = 0
        else:
            # Continue conversation based on previous when looking down
            self._s2_input_frames.append(frame)
            self.input_images.append(frame.image)
            input_img_id = -1
            assert self.llm_output != "", "Last llm_output should not be empty when look down"
            sources = [{"from": "human", "value": ""}, {"from": "gpt", "value": ""}]
            self.conversation_history.append(
                {'role': 'assistant', 'content': [{'type': 'text', 'text': self.llm_output}]}
            )

        prompt = self.conjunctions[0] + self.DEFAULT_IMAGE_TOKEN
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

        return inputs

    def s2_step(self, rgb, depth, pose, instruction, intrinsic, look_down=False, *, frame=None):
        with self._history_lock:
            frame_kwargs = {'frame': frame} if frame is not None else {}
            inputs = self._prepare_s2_inputs(rgb, depth, pose, instruction, intrinsic, look_down, **frame_kwargs)
            frames = getattr(self, '_s2_input_frames', ())
            frame = frames[-1] if frames else None
            cache_kwargs = (
                self._visual_history.generation_kwargs(frames, self._frame_embedding_cache, self._anchor_prefix_cache)
                if frames else {}
            )

        # 3. Model inference
        with torch.no_grad():
            kwargs = dict(inputs, **cache_kwargs, max_new_tokens=128, do_sample=False)
            if getattr(self, 'query_order', 'prefill') == 'answer_first':
                kwargs.update(answer_first=True, reuse_answer_cache=self.reuse_answer_cache)
            if self._planning_memory is None:
                generation, trajectory_latents = self.model.generate_with_latents(**kwargs)
            else:
                generation, trajectory_latents = self._planning_memory.generate(self.model, frame.frame_id, **kwargs)
        output_ids = generation.sequences
        self.llm_output = self.processor.tokenizer.decode(
            output_ids[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        inference_idx = self.episode_idx if frame is None else frame.history_index + (not frame.look_down)
        print(f"============ output {inference_idx}  {self.llm_output}")
        output = S2Output()

        if re.fullmatch(r'\s*STOP[.!。！]?\s*', self.llm_output, flags=re.IGNORECASE):
            output.output_action = [0]
        else:
            output.output_latent = trajectory_latents
            coordinates = re.fullmatch(r'\s*(\d+)\s+(\d+)\s*', self.llm_output)
            if coordinates:
                output.output_pixel = np.array([int(coordinates[2]), int(coordinates[1])])
                if frame is not None:
                    with self._history_lock:
                        self._visual_history.set_anchor(frame)
        return output

    def s1_step_latent(self, rgb, depth, latent, *, pose=None, plan_source=None):
        selector = self._trajectory_selector
        selection_kwargs = {} if selector is None else {'trajectory_selector': selector, 'trajectory_pose': pose}
        if plan_source is not None:
            selection_kwargs['trajectory_source'] = plan_source
        if getattr(self, 's1_noise', None) is not None and self.s1_noise.mode != 'independent':
            selection_kwargs['trajectory_noise'] = self.s1_noise
        if getattr(self, 's1_steps', 10) != 10:
            selection_kwargs['num_inference_steps'] = self.s1_steps
        with torch.no_grad():
            dp_actions = self.model.generate_traj(
                traj_latents=latent, images_dp=rgb, depths_dp=depth, **selection_kwargs
            )

        if dp_actions is None:
            return S1Output(idx=[], trajectory_metrics=selector.stats.copy())

        trajectory = None
        if self.continuous_traj:
            action_list, trajectory = traj_to_actions(dp_actions, return_trajectory=True)
            # Simulation executes only the first discrete action, which can leave the sampled path.
            if selector is not None and action_list[:1] == [1]:
                if not selector.check_execution_path(((0.0, 0.0), (0.25, 0.0))):
                    return S1Output(idx=[], trajectory_metrics=selector.stats.copy())
        else:
            random_choice = np.random.choice(dp_actions.shape[0])
            action_list = chunk_token(dp_actions[random_choice])

        action_list = [x for x in action_list if x != 0]

        stats = None if selector is None else selector.stats.copy()
        return S1Output(idx=action_list[:4], trajectory=trajectory, trajectory_metrics=stats)
