"""Episode-local System 2 memory. All poses use forward/left axes and yaw in radians."""
import os
import threading
from collections import deque

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn


_DEFAULT_MEMORY_GAIN = 0.25


def isaac_planar_pose(position, rotation):
    if position is None or rotation is None:
        return None
    w, x, y, z = rotation  # Isaac articulation world pose, scalar-first quaternion
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return float(position[0]), float(position[1]), float(yaw)


def segment_features(poses):
    """Four time-ordered samples relative to the segment start, including travelled distance."""
    points = np.asarray(poses, dtype=np.float64)
    xy = points[:, :2] - points[0, :2]
    c, s = np.cos(points[0, 2]), np.sin(points[0, 2])
    local = xy @ np.array([[c, -s], [s, c]])
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    yaw = np.unwrap(points[:, 2]) - points[0, 2]
    t = np.arange(len(points))
    sample = np.linspace(0, t[-1], 4)
    angle = np.interp(sample, t, yaw)
    return np.stack([np.interp(sample, t, local[:, 0]), np.interp(sample, t, local[:, 1]),
                     np.sin(angle), np.cos(angle), np.interp(sample, t, distance)], axis=-1)


class PlanningMemoryAdapter(nn.Module):
    def __init__(self, hidden_size, width=128):
        super().__init__()
        self.latent_projection = nn.Linear(hidden_size, width)
        self.latent_mlp = nn.Sequential(nn.GELU(), nn.Linear(4 * width, hidden_size))
        self.path_mlp = nn.Sequential(nn.Linear(4 * 5, width), nn.GELU(), nn.Linear(width, hidden_size))

    def compact_latents(self, states):
        if states.ndim != 3 or states.shape[:2] != (1, 4):
            raise ValueError('Expected four trajectory states from one planning session')
        return self.latent_mlp(self.latent_projection(states).flatten(1)).unsqueeze(1)

    def compact_path(self, poses):
        weight = self.path_mlp[0].weight
        features = torch.as_tensor(segment_features(poses), device=weight.device, dtype=weight.dtype)
        return self.path_mlp(features.reshape(1, 1, 20))


class PlanningMemory:
    """One planning worker per session. Observation capture may overlap its inference."""
    def __init__(self, adapter, *, isolated=False, gain=_DEFAULT_MEMORY_GAIN):
        if isolated:
            import transformers

            if transformers.__version__ != '4.51.0':
                raise ValueError('Isolated planning memory requires transformers==4.51.0')
            if not 0.0 <= gain <= 1.0:
                raise ValueError('INTERNVL_MEMORY_GAIN must be between 0 and 1')
        self.adapter = adapter
        self.isolated = isolated
        self.gain = gain
        self._lock = threading.Lock()
        self.reset()

    @classmethod
    def from_environment(cls, model):
        filename = os.getenv('INTERNVL_PLANNING_MEMORY_ADAPTER')
        if not filename:
            return None
        if model.get_n_query() != 4:
            raise ValueError('Planning memory requires a four-query DualVLN checkpoint')
        weights = load_file(filename)
        queries = model.get_model().latent_queries
        adapter = PlanningMemoryAdapter(queries.shape[-1], weights['latent_projection.weight'].shape[0])
        adapter.load_state_dict(weights)
        isolated = os.getenv('INTERNVL_MEMORY_ISOLATE') == '1'
        gain = _DEFAULT_MEMORY_GAIN
        if isolated:
            try:
                gain = float(os.getenv('INTERNVL_MEMORY_GAIN', str(gain)))
            except ValueError as error:
                raise ValueError('INTERNVL_MEMORY_GAIN must be between 0 and 1') from error
        return cls(adapter.to(device=queries.device, dtype=queries.dtype).eval(), isolated=isolated, gain=gain)

    def reset(self):
        self.paths = deque(maxlen=4)
        self.latents = deque(maxlen=8)
        self._observations = deque()
        self._last_plan = None

    def detach_history(self):
        self.paths = deque((x.detach() for x in self.paths), maxlen=4)
        self.latents = deque((x.detach() for x in self.latents), maxlen=8)

    def observe(self, index, pose):
        if pose is not None:
            point = np.asarray(pose, dtype=np.float64)
            if point.shape != (3,) or not np.isfinite(point).all():
                raise ValueError('Expected finite planar odometry [x, y, yaw]')
            pose = tuple(point)
        with self._lock:
            if self._observations and index <= self._observations[-1][0]:
                raise ValueError('Observation indices must increase within a task')
            self._observations.append((index, pose))

    def prepare(self, index):
        with self._lock:
            segment = []
            for observation in self._observations:
                if observation[0] > index:
                    break
                segment.append(observation)
            if not segment or segment[-1][0] != index or index == self._last_plan:
                raise ValueError('Planning requires a new captured observation')
        poses = [pose for _, pose in segment]
        path = None
        if self._last_plan is not None and len(poses) >= 2 and all(p is not None for p in poses):
            path = self.adapter.compact_path(poses)
        paths = list(self.paths)
        if path is not None:
            paths = (paths + [path])[-4:]
        tokens = paths + list(self.latents)
        return (torch.cat(tokens, dim=1) if tokens else None), path

    def commit(self, index, path, states):
        latent = self.adapter.compact_latents(states.detach())
        if path is not None:
            self.paths.append(path)
        self.latents.append(latent)
        self._last_plan = index
        with self._lock:
            while self._observations and self._observations[0][0] < index:
                self._observations.popleft()

    @torch.no_grad()
    def generate(self, model, index, **kwargs):
        prefix, path = self.prepare(index)
        if self.isolated:
            self._validate_isolated_generation(model, kwargs)
            kwargs['return_legacy_cache'] = False
            result, states = model.generate_with_latents(plan_prefix=None, **kwargs)
            memory_states = states
            if prefix is not None:
                memory_states = self._isolated_query_states(model, result, prefix, kwargs)
                if self.gain:
                    states = torch.lerp(states, memory_states, self.gain)
        else:
            result, states = model.generate_with_latents(plan_prefix=prefix, **kwargs)
            memory_states = states
        self.commit(index, path, memory_states)
        return result, states

    @staticmethod
    def _validate_isolated_generation(model, kwargs):
        input_ids = kwargs.get('input_ids')
        if (input_ids is None or input_ids.ndim != 2 or input_ids.shape[0] != 1 or not input_ids.shape[1]
                or model.get_n_query() != 4 or model.training or kwargs.get('answer_first')):
            raise ValueError('Isolated planning memory requires batch-one, four-query, prefill inference')
        config = kwargs.get('generation_config') or model.generation_config
        if (
            not kwargs.get('use_cache', True)
            or kwargs.get('num_beams', config.num_beams) != 1
            or kwargs.get('num_return_sequences', config.num_return_sequences) != 1
            or kwargs.get('cache_implementation', config.cache_implementation) is not None
            or kwargs.get('return_legacy_cache', config.return_legacy_cache)
            or any(kwargs.get(name) is not None for name in (
                'assistant_model', 'past_key_values', 'inputs_embeds', 'position_ids', 'cache_position', 'rope_deltas',
            ))
        ):
            raise ValueError('Isolated planning memory requires single-sequence generation with a fresh DynamicCache')

    @staticmethod
    def _isolated_query_states(model, result, prefix, kwargs):
        from transformers.cache_utils import DynamicCache
        from transformers.generation import GenerateDecoderOnlyOutput

        input_ids = kwargs['input_ids']
        prompt_length = input_ids.shape[1]
        num_queries = model.get_n_query()
        text_cache = getattr(result, 'past_key_values', None)
        # Clean prefill caches the prompt and queries. Decoding caches every answer token except the last one.
        if (type(result) is not GenerateDecoderOnlyOutput or type(text_cache) is not DynamicCache
                or text_cache.get_seq_length() != result.sequences.shape[1] + num_queries - 1
                or result.sequences.shape[1] <= prompt_length):
            raise ValueError('Isolated planning memory received an unsupported text cache')
        prompt_cache = DynamicCache.from_legacy_cache(tuple(
            (key[..., :prompt_length, :].clone(), value[..., :prompt_length, :].clone())
            for key, value in text_cache.to_legacy_cache()
        ))

        ids = model.planning_input_ids(input_ids, prefix)
        suffix = ids[:, prompt_length:]
        attention_mask = kwargs.get('attention_mask')
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones(suffix.shape)], dim=1)
        positions, _ = model.get_rope_index(
            ids, kwargs.get('image_grid_thw'), kwargs.get('video_grid_thw'),
            kwargs.get('second_per_grid_ts'), attention_mask,
        )
        embeds = model._embed_decoder_inputs(suffix, plan_prefix=prefix)
        hidden = model.get_model()(
            inputs_embeds=embeds,
            position_ids=positions[..., prompt_length:].to(embeds.device),
            attention_mask=attention_mask.to(embeds.device),
            past_key_values=prompt_cache,
            cache_position=torch.arange(prompt_length, ids.shape[1], device=embeds.device),
            use_cache=True,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )[0]
        return hidden[:, -num_queries:].clone()
