import os
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from diffusers.utils.torch_utils import randn_tensor
from transformers import (
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLModel,
)
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast

from .internvla_n1_arch import InternVLAN1MetaForCausalLM, InternVLAN1MetaModel

TRAJ_TOKEN_INDEX = 151667
IMAGE_TOKEN_INDEX = 151655
_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]


@dataclass
class AnchorPrefixCache:
    """Episode-local snapshot of the decoder prefix through the anchor image."""

    input_ids: Optional[torch.Tensor] = None
    image_grid: Optional[torch.Tensor] = None
    pixels: Optional[torch.Tensor] = None
    key_values: Optional[tuple] = None


class InternVLAN1ModelConfig(Qwen2_5_VLConfig):
    model_type = "internvla_n1"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model_cfg = kwargs.get('model_cfg', None)


class InternVLAN1Model(InternVLAN1MetaModel, Qwen2_5_VLModel):
    config_class = InternVLAN1ModelConfig

    def __init__(self, config: Qwen2_5_VLConfig):
        super(InternVLAN1Model, self).__init__(config)


class InternVLAN1ForCausalLM(Qwen2_5_VLForConditionalGeneration, InternVLAN1MetaForCausalLM):
    config_class = InternVLAN1ModelConfig

    def __init__(self, config):
        Qwen2_5_VLForConditionalGeneration.__init__(self, config)
        config.model_type == "internvla_n1"

        self.model = InternVLAN1Model(config)
        self.rope_deltas = None
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # Initialize weights and apply final processing
        self.post_init()

        for name, value in (("_resnet_mean", _RESNET_MEAN), ("_resnet_std", _RESNET_STD)):
            self.register_buffer(name, torch.FloatTensor(value).view(1, 1, 3, 1, 1), persistent=False)

    def get_model(self):
        return self.model

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        t_s_pos: Optional[list] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
        traj_images: Optional[torch.Tensor] = None,
        traj_depths: Optional[torch.Tensor] = None,
        video_frame_num: Optional[torch.Tensor] = None,
        traj_poses: Optional[torch.Tensor] = None,
        frame_embedding_cache=None,
        frame_ids=None,
        plan_prefix=None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:

        Example:

        ```python
        >>> from PIL import Image
        >>> import requests
        >>> from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        >>> model = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
        >>> processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

        >>> messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "What is shown in this image?"},
                ],
            },
        ]
        >>> url = "https://www.ilankelman.org/stopsigns/australia.jpg"
        >>> image = Image.open(requests.get(url, stream=True).raw)

        >>> text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        >>> inputs = processor(text=[text], images=[image], vision_infos=[vision_infos])

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "The image shows a street scene with a red stop sign in the foreground. In the background, there is a large red gate with Chinese characters ..."
        ```"""

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if inputs_embeds is None:
            inputs_embeds = self.model.embed_tokens(input_ids)
            if pixel_values is not None:
                pixel_values = pixel_values.type(self.visual.dtype)
                if frame_embedding_cache is None or frame_ids is None or self.training or torch.is_grad_enabled():
                    image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
                else:
                    image_embeds = frame_embedding_cache.encode(self.visual, pixel_values, image_grid_thw, frame_ids)
                n_image_tokens = (input_ids == self.config.image_token_id).sum().item()
                n_image_features = image_embeds.shape[0]
                if n_image_tokens != n_image_features:
                    raise ValueError(
                        f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
                    )

                mask = input_ids == self.config.image_token_id
                mask_unsqueezed = mask.unsqueeze(-1)
                mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
                image_mask = mask_expanded.to(inputs_embeds.device)

                image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

            if pixel_values_videos is not None:
                pixel_values_videos = pixel_values_videos.type(self.visual.dtype)
                video_embeds = self.visual(pixel_values_videos, grid_thw=video_grid_thw)
                n_video_tokens = (input_ids == self.config.video_token_id).sum().item()
                n_video_features = video_embeds.shape[0]
                if n_video_tokens != n_video_features:
                    raise ValueError(
                        f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {n_video_features}"
                    )

                mask = input_ids == self.config.video_token_id
                mask_unsqueezed = mask.unsqueeze(-1)
                mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
                video_mask = mask_expanded.to(inputs_embeds.device)

                video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

            n_traj_tokens = (input_ids == TRAJ_TOKEN_INDEX).sum().item()
            traj_idx = input_ids == TRAJ_TOKEN_INDEX
            if n_traj_tokens != 0:
                if plan_prefix is not None:
                    # Soft memory slots immediately precede each row's learned trajectory queries.
                    first = traj_idx.long().argmax(dim=1)
                    length = plan_prefix.shape[1]
                    rows = torch.arange(input_ids.shape[0], device=input_ids.device)[:, None]
                    slots = first[:, None] + torch.arange(-length, 0, device=input_ids.device)
                    inputs_embeds[rows, slots] = plan_prefix.to(inputs_embeds)
                latent_queries = self.get_model().latent_queries.expand(input_ids.shape[0], -1, -1)
                inputs_embeds[traj_idx] = latent_queries.to(inputs_embeds).reshape(-1, inputs_embeds.shape[-1])

            if attention_mask is not None:
                attention_mask = attention_mask.to(inputs_embeds.device)

        # if we get 4D attention mask we cannot calculate rope deltas anymore. TODO @raushan fixme
        if position_ids is None and (attention_mask is None or attention_mask.ndim == 2):
            # calculate RoPE index once per generation in the pre-fill stage only
            if (
                (cache_position is not None and cache_position[0] == 0)
                or self.rope_deltas is None
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            ):
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    second_per_grid_ts,
                    attention_mask,
                )
                self.rope_deltas = rope_deltas
            # then use the prev pre-calculated rope-deltas to get the correct position ids
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = (
                    (cache_position[0] + self.rope_deltas).to(inputs_embeds.device) if cache_position is not None else 0
                )
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:  # otherwise `deltas` is an int `0`
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        outputs = self.model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            traj_hidden_states = []
            for b in range(hidden_states.shape[0]):
                traj_hidden_states.append(hidden_states[b, t_s_pos[b] : t_s_pos[b] + self.config.n_query, :])

            traj_hidden_states = torch.stack(traj_hidden_states, dim=0)
            traj_hidden_states = traj_hidden_states.unsqueeze(1).repeat(1, traj_poses.size(1), 1, 1).flatten(0, 1)
            loss_mask = torch.arange(traj_images.size(1), device=self.device).expand(
                traj_images.size(0), traj_images.size(1)
            ) < video_frame_num.unsqueeze(1)

            if 'nextdit' in self.get_system1_type():
                if 'async' in self.get_system1_type():
                    cur_images = traj_images.flatten(0, 1)
                    pix_goal_images = traj_images[:, 0:1].repeat(1, traj_images.size(1), 1, 1, 1).flatten(0, 1)
                    bsz = cur_images.size(0)
                    images_dp = torch.stack([pix_goal_images, cur_images], dim=1).permute(0, 1, 4, 2, 3)
                    images_dp_norm = (images_dp - self._resnet_mean) / self._resnet_std

                    images_dp_feat = (
                        self.get_model()
                        .rgb_model.get_intermediate_layers(images_dp_norm.flatten(0, 1))[0]
                        .unflatten(dim=0, sizes=(bsz, -1))
                    )

                    memory_feat = self.get_model().memory_encoder(
                        images_dp_feat.flatten(1, 2)
                    )  # [bs*select_size,512,384]
                    memory_feat = torch.cat([images_dp_feat.flatten(1, 2), memory_feat], dim=-1)
                    memory_tokens = self.get_model().rgb_resampler(memory_feat)

                    traj_hidden_states = self.get_model().cond_projector(traj_hidden_states)
                    latents = torch.cat([memory_tokens, traj_hidden_states], dim=1)
                else:
                    traj_hidden_states = self.get_model().cond_projector(traj_hidden_states)
                    latents = traj_hidden_states

                relative_poses = traj_poses.flatten(0, 1)
                bsz = relative_poses.shape[0]
                noise = torch.randn(relative_poses.shape, device=relative_poses.device, dtype=relative_poses.dtype)
                u = torch.rand(size=(bsz,), device="cpu")
                indices = (u * self.get_model().noise_scheduler.config.num_train_timesteps).long()
                timesteps = self.get_model().noise_scheduler.timesteps[indices].to(device=latents.device)
                sigmas = self.get_sigmas(
                    timesteps, latents.device, n_dim=relative_poses.shape[-1], dtype=relative_poses.dtype
                )

                noisy_trajectory = (1 - sigmas) * relative_poses + sigmas * noise
                action_features = self.get_model().action_encoder(noisy_trajectory)
                pos_ids = torch.arange(relative_poses.shape[1]).reshape(1, -1).repeat(bsz, 1).to(relative_poses.device)
                pos_embed = self.get_model().pos_encoding(pos_ids)
                action_features += pos_embed

                noise_pred = self.get_model().traj_dit(
                    x=action_features,
                    timestep=timesteps,
                    z_latents=latents,
                )
                noise_pred = self.get_model().action_decoder(noise_pred)
                target = noise - relative_poses
                loss = F.mse_loss(noise_pred.float(), target.float(), reduction="none")
                mask = loss_mask.flatten(0, 1)[:, None, None]
                masked_loss = loss * mask
                loss = masked_loss.sum() / mask.sum() / (loss.shape[1] * loss.shape[2])
            elif 'navdp' in self.get_system1_type():
                if 'async' in self.get_system1_type():
                    cur_images = traj_images.flatten(0, 1)
                    cur_depths = traj_depths.flatten(0, 1)
                    pix_goal_images = traj_images[:, 0:1].repeat(1, traj_images.size(1), 1, 1, 1).flatten(0, 1)
                    pix_goal_depths = traj_depths[:, 0:1].repeat(1, traj_depths.size(1), 1, 1).flatten(0, 1)
                    images_dp = torch.stack([pix_goal_images, cur_images], dim=1)  # (bs*select_size, 2, 224, 224, 3)
                    depths_dp = torch.stack([pix_goal_depths, cur_depths], dim=1).unsqueeze(
                        -1
                    )  # (bs*select_size, 2, 224, 224, 1)
                    pred_pg, noise = self.model.navdp.forward_vlm_traj(
                        traj_hidden_states, images_dp, depths_dp, tensor_label_actions=traj_poses
                    )
                    pg_action_loss = (pred_pg - noise).square()
                    mask = loss_mask.flatten(0, 1)[:, None, None]
                    masked_loss = pg_action_loss * mask
                    loss = masked_loss.sum() / mask.sum() / (pg_action_loss.shape[1] * pg_action_loss.shape[2])

            else:
                raise NotImplementedError

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
        self, input_ids, *args, anchor_suffix_position_ids=None,
        frame_embedding_cache=None, frame_ids=None, plan_prefix=None, **kwargs
    ):
        model_inputs = super().prepare_inputs_for_generation(input_ids, *args, **kwargs)
        if plan_prefix is not None:
            model_inputs['plan_prefix'] = plan_prefix
        if frame_embedding_cache is not None:
            model_inputs['frame_embedding_cache'] = frame_embedding_cache
            model_inputs['frame_ids'] = frame_ids
        if anchor_suffix_position_ids is not None:
            cache_position = model_inputs['cache_position']
            if input_ids.shape[-1] == anchor_suffix_position_ids.shape[-1]:
                # Qwen treats any nonzero cache position as text-only decode.
                # This first pass still has uncached frames to encode.
                model_inputs['pixel_values'] = kwargs.get('pixel_values')
                model_inputs['position_ids'] = anchor_suffix_position_ids.index_select(-1, cache_position)
        return model_inputs

    def _anchor_prefix(self, input_ids, attention_mask, generation_kwargs):
        pixels = generation_kwargs.get('pixel_values')
        grid = generation_kwargs.get('image_grid_thw')
        if (
            self.training
            or input_ids.shape[0] != 1
            or generation_kwargs.get('num_beams', self.generation_config.num_beams) != 1
            or generation_kwargs.get('assistant_model') is not None
            or pixels is None
            or grid is None
            or grid.shape[0] == 0
            or generation_kwargs.get('pixel_values_videos') is not None
            or generation_kwargs.get('inputs_embeds') is not None
            or generation_kwargs.get('position_ids') is not None
            or generation_kwargs.get('past_key_values') is not None
            or generation_kwargs.get('cache_implementation') is not None
            or not attention_mask.all()
        ):
            return None

        tokens = input_ids[0].tolist()
        try:
            start = tokens.index(self.config.vision_start_token_id)
            end = tokens.index(self.config.vision_end_token_id, start + 1)
        except ValueError:
            return None
        pixel_count = int(grid[0].prod())
        merge_size = self.config.vision_config.spatial_merge_size
        if (
            end - start - 1 != pixel_count // merge_size**2
            or self.config.image_token_id in tokens[:start]
            or any(token != self.config.image_token_id for token in tokens[start + 1 : end])
            or TRAJ_TOKEN_INDEX in tokens[: end + 1]
        ):
            return None

        return input_ids[:, : end + 1], grid[:1], pixels[:pixel_count]

    def planning_input_ids(self, input_ids, plan_prefix=None):
        batch = input_ids.shape[0]
        query_ids = input_ids.new_full((batch, self.get_n_query()), TRAJ_TOKEN_INDEX)
        if plan_prefix is None:
            return torch.cat([input_ids, query_ids], dim=1)
        if (plan_prefix.ndim != 3 or plan_prefix.shape[0] != batch
                or plan_prefix.shape[-1] != self.config.hidden_size or not 1 <= plan_prefix.shape[1] <= 12):
            raise ValueError('Expected 1 to 12 path/latent embeddings per batch row')
        # Ordinary text positions for multimodal RoPE. The embeddings are replaced during prefill.
        slots = input_ids.new_zeros((batch, plan_prefix.shape[1]))
        return torch.cat([input_ids, slots, query_ids], dim=1)

    @torch.no_grad()
    def generate_with_latents(
        self, input_ids, attention_mask=None, anchor_prefix_cache=None, plan_prefix=None, **kwargs
    ):
        """Read trajectory states from learned query embeddings during prompt prefill.

        System 1 consumes the resulting hidden states. Text is decoded from the same prefill.
        """
        prompt_length = input_ids.shape[1]
        num_queries = self.get_n_query()
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        anchor = self._anchor_prefix(input_ids, attention_mask, kwargs) if anchor_prefix_cache is not None else None
        generation_ids = self.planning_input_ids(input_ids, plan_prefix)
        suffix = generation_ids[:, prompt_length:]
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones(suffix.shape)], dim=1)
        if plan_prefix is not None:
            kwargs['plan_prefix'] = plan_prefix
        suppressed_tokens = kwargs.pop('suppress_tokens', self.generation_config.suppress_tokens) or []
        latent_tokens = None

        if anchor is not None and anchor_prefix_cache.key_values is not None:
            prefix_ids, image_grid, pixels = anchor
            if all(
                current.device == saved.device
                and current.dtype == saved.dtype
                and torch.equal(current, saved)
                for current, saved in zip(
                    anchor, (anchor_prefix_cache.input_ids, anchor_prefix_cache.image_grid, anchor_prefix_cache.pixels)
                )
            ):
                position_ids, self.rope_deltas = self.get_rope_index(
                    generation_ids, kwargs['image_grid_thw'], attention_mask=attention_mask
                )
                kwargs['anchor_suffix_position_ids'] = position_ids
                kwargs['past_key_values'] = DynamicCache.from_legacy_cache(anchor_prefix_cache.key_values)
                kwargs['image_grid_thw'] = kwargs['image_grid_thw'][image_grid.shape[0] :]
                kwargs['pixel_values'] = kwargs['pixel_values'][pixels.shape[0] :]
                if kwargs.get('frame_ids') is not None:
                    kwargs['frame_ids'] = kwargs['frame_ids'][image_grid.shape[0] :]
                if not kwargs['image_grid_thw'].numel():
                    kwargs['image_grid_thw'] = None
                    kwargs['pixel_values'] = None
                anchor = None

        def capture_prefill(module, args, output):
            nonlocal latent_tokens
            if latent_tokens is None:
                # Retain only the query states from the prompt pass, without keeping all decoder layers.
                latent_tokens = output[0][:, -num_queries:, :].detach().clone()
                if anchor is not None and isinstance(output.past_key_values, DynamicCache):
                    prefix_ids, image_grid, pixels = anchor
                    prefix_length = prefix_ids.shape[-1]
                    key_values = tuple(
                        (key[..., :prefix_length, :].clone(), value[..., :prefix_length, :].clone())
                        for key, value in output.past_key_values.to_legacy_cache()
                    )
                    if key_values:
                        anchor_prefix_cache.input_ids = prefix_ids.clone()
                        anchor_prefix_cache.image_grid = image_grid.clone()
                        anchor_prefix_cache.pixels = pixels.clone()
                        anchor_prefix_cache.key_values = key_values

        handle = self.get_model().register_forward_hook(capture_prefill)
        try:
            outputs = self.generate(
                input_ids=generation_ids,
                attention_mask=attention_mask,
                suppress_tokens=[*suppressed_tokens, TRAJ_TOKEN_INDEX],
                use_cache=True,
                return_dict_in_generate=True,
                **kwargs,
            )
        finally:
            handle.remove()

        # Keep the text-generation contract: callers decode after the original prompt length.
        outputs.sequences = torch.cat(
            [outputs.sequences[:, :prompt_length], outputs.sequences[:, generation_ids.shape[1]:]], dim=1
        )
        return outputs, latent_tokens

    def generate_latents(self, input_ids, pixel_values, image_grid_thw):
        input_ids.to(self.get_model().device)
        with torch.no_grad():
            text_embeds = self.get_model().embed_tokens(input_ids)
        latent_queries = self.get_model().latent_queries.repeat(text_embeds.shape[0], 1, 1)
        image_idx = input_ids == IMAGE_TOKEN_INDEX
        N_QUERY = self.get_n_query()
        input_ids = torch.cat([input_ids, torch.tensor([[TRAJ_TOKEN_INDEX] * N_QUERY]).to(input_ids.device)], dim=1)

        pixel_values = pixel_values.type(self.visual.dtype)
        image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw).unsqueeze(0)

        text_embeds[image_idx] = image_embeds.to(text_embeds.device)[: image_idx.sum(), :]

        text_embeds = torch.cat([text_embeds, latent_queries], dim=1)

        position_ids, _ = self.get_rope_index(input_ids, image_grid_thw)
        with torch.no_grad():
            outputs = self.model(
                inputs_embeds=text_embeds,
                position_ids=position_ids,
                # attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
        hidden_states = outputs.hidden_states[-1][:, -N_QUERY:, :]

        return hidden_states

    def generate_traj(
        self,
        traj_latents,
        images_dp,
        depths_dp=None,
        predict_step_nums=32,
        guidance_scale: float = 1.0,
        num_inference_steps: int = 10,
        num_sample_trajs: int = 32,
        *,
        trajectory_selector=None,
        trajectory_pose=None,
        generator=None,
        fast_path=None,
        cuda_graph=None,
    ):
        system1 = self.get_system1_type()
        risk_tokens = None
        if trajectory_selector is not None:
            if 'nextdit' not in system1 or traj_latents.shape[0] != 1:
                raise ValueError('Trajectory selection requires NextDiT and one robot per selector')
            num_sample_trajs = trajectory_selector.samples or num_sample_trajs
            num_inference_steps = trajectory_selector.steps or num_inference_steps
            if trajectory_selector.head is not None:
                if 'async' not in system1:
                    raise ValueError('STEPP risk requires async NextDiT RGB patch tokens')
                if (images_dp is None or images_dp.ndim != 5 or images_dp.shape[:2] != (1, 2)
                        or images_dp.shape[2:] != (224, 224, 3)):
                    return trajectory_selector.block('missing_or_invalid_risk_image')

        if 'nextdit' in system1:
            scheduler = FlowMatchEulerDiscreteScheduler()
            device = traj_latents.device
            dtype = traj_latents.dtype
            if cuda_graph is None:
                cuda_graph = os.getenv('INTERNVL_S1_CUDA_GRAPH', '0') == '1'

            traj_latents = self.get_model().cond_projector(traj_latents)
            if 'async' in system1:
                with torch.no_grad():
                    from .nextdit_graph import encode_rgb, replay_rgb

                    images_dp = images_dp.permute(0, 1, 4, 2, 3)
                    images_dp_norm = (images_dp - self._resnet_mean) / self._resnet_std
                    net = self.get_model()
                    if next(net.rgb_model.parameters(), traj_latents).dtype != dtype:
                        net.rgb_model.to(dtype)
                    graph_rgb = cuda_graph and os.getenv('INTERNVL_S1_RGB_GRAPH') == '1'
                    encoder = replay_rgb if graph_rgb else encode_rgb
                    memory_tokens, current_tokens = encoder(net, images_dp_norm.flatten(0, 1).to(dtype))
                    if trajectory_selector is not None and trajectory_selector.head is not None:
                        risk_tokens = current_tokens
                hidden_states = torch.cat([memory_tokens, traj_latents], dim=1)
            else:
                hidden_states = traj_latents
            if fast_path is None:
                fast_path = os.getenv('INTERNVL_S1_FAST_PATH', '0') == '1'
            # CFG at scale one is exactly the conditional vector field in real
            # arithmetic. Retain the two-branch calculation for other scales and
            # for paired finite-precision comparisons with the released model.
            conditional_only = fast_path and guidance_scale == 1.0
            hidden_states_input = hidden_states
            if not conditional_only:
                hidden_states_input = torch.cat([torch.zeros_like(hidden_states), hidden_states], 0)
            batch_size = traj_latents.shape[0]
            latent_size = predict_step_nums
            latent_channels = 3

            latents = randn_tensor(
                shape=(batch_size * num_sample_trajs, latent_size, latent_channels),
                generator=generator,
                device=device,
                dtype=dtype,
            )

            sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
            scheduler.set_timesteps(num_inference_steps, sigmas=sigmas)

            hidden_states_input = hidden_states_input.repeat_interleave(num_sample_trajs, dim=0)

            pos_ids = torch.arange(latents.shape[1], device=device).unsqueeze(0)
            pos_embed = self.get_model().pos_encoding(pos_ids)
            if cuda_graph:
                from .nextdit_graph import replay_denoising
                latents = replay_denoising(
                    self.get_model(), latents, hidden_states_input, pos_embed, scheduler,
                    None if conditional_only else guidance_scale,
                )
                if trajectory_selector is not None:
                    return trajectory_selector.select(latents, risk_tokens, trajectory_pose)
                return latents

            for t in scheduler.timesteps:
                latent_features = self.get_model().action_encoder(latents)
                latent_features += pos_embed  # [num_sample_trajs, t, 384]
                latent_model_input = latent_features if conditional_only else latent_features.repeat(2, 1, 1)
                if hasattr(scheduler, "scale_model_input"):
                    latent_model_input = scheduler.scale_model_input(latent_model_input, t)

                # predict noise model_output
                noise_pred = self.get_model().traj_dit(
                    x=latent_model_input,
                    timestep=t.unsqueeze(0)
                    .expand(latent_model_input.shape[0])
                    .to(latent_model_input.device, torch.long),
                    z_latents=hidden_states_input,
                )

                noise_pred = self.get_model().action_decoder(noise_pred)

                # perform guidance
                if not conditional_only:
                    noise_pred_uncond, noise_pred = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred - noise_pred_uncond)

                # compute previous: x_t -> x_t-1
                latents = scheduler.step(noise_pred, t, latents).prev_sample
            if trajectory_selector is not None:
                return trajectory_selector.select(latents, risk_tokens, trajectory_pose)
            return latents

        elif 'navdp' in system1:
            if 'async' in system1:
                all_trajs = self.model.navdp.predict_pointgoal_action_async(
                    traj_latents.to(self.get_model().device), images_dp, depths_dp
                )
            else:
                all_trajs = self.model.navdp.predict_pointgoal_action(traj_latents.to(self.get_model().device))
            return all_trajs
