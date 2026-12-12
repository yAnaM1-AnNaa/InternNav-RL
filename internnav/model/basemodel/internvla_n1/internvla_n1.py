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
from transformers.generation import GenerateDecoderOnlyOutput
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

    def _embed_decoder_inputs(
        self, input_ids, pixel_values=None, image_grid_thw=None, pixel_values_videos=None,
        video_grid_thw=None, frame_embedding_cache=None, frame_ids=None, plan_prefix=None,
    ):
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

        traj_idx = input_ids == TRAJ_TOKEN_INDEX
        if traj_idx.any():
            if plan_prefix is not None:
                # Soft memory slots immediately precede each row's learned trajectory queries.
                first = traj_idx.long().argmax(dim=1)
                length = plan_prefix.shape[1]
                rows = torch.arange(input_ids.shape[0], device=input_ids.device)[:, None]
                slots = first[:, None] + torch.arange(-length, 0, device=input_ids.device)
                inputs_embeds[rows, slots] = plan_prefix.to(inputs_embeds)
            latent_queries = self.get_model().latent_queries.expand(input_ids.shape[0], -1, -1)
            inputs_embeds[traj_idx] = latent_queries.to(inputs_embeds).reshape(-1, inputs_embeds.shape[-1])
        return inputs_embeds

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
        logits_to_keep: int = 0,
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
            inputs_embeds = self._embed_decoder_inputs(
                input_ids, pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw,
                frame_embedding_cache, frame_ids, plan_prefix,
            )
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
        logits_input = hidden_states
        if logits_to_keep and labels is None and not self.training and not torch.is_grad_enabled():
            logits_input = hidden_states[:, -logits_to_keep:, :]
        logits = self.lm_head(logits_input)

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
        generation_config = generation_kwargs.get('generation_config') or self.generation_config
        if (
            self.training
            or input_ids.shape[0] != 1
            or generation_kwargs.get('num_beams', generation_config.num_beams) != 1
            or generation_kwargs.get('assistant_model') is not None
            or pixels is None
            or grid is None
            or grid.shape[0] == 0
            or generation_kwargs.get('pixel_values_videos') is not None
            or generation_kwargs.get('inputs_embeds') is not None
            or generation_kwargs.get('position_ids') is not None
            or generation_kwargs.get('past_key_values') is not None
            or generation_kwargs.get('cache_implementation', generation_config.cache_implementation) is not None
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
        self, input_ids, attention_mask=None, anchor_prefix_cache=None, plan_prefix=None, *,
        answer_first=False, reuse_answer_cache=True, should_generate_latents=None, **kwargs
    ):
        """Generate waypoint text and read the learned trajectory query states.

        With answer_first, the queries follow the generated assistant answer.
        should_generate_latents(outputs), when supplied, decides whether that
        second decoder pass is needed. The default order reads the queries
        during the same prefill that starts text generation.
        """
        prompt_length = input_ids.shape[1]
        num_queries = self.get_n_query()
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        generation_config = kwargs.get('generation_config') or self.generation_config
        if answer_first:
            if plan_prefix is not None:
                raise ValueError('answer_first requires unconditioned learned trajectory queries')
            if any(kwargs.get(key) is not None for key in ('inputs_embeds', 'past_key_values', 'position_ids')):
                raise ValueError('answer_first requires the original prompt IDs and multimodal inputs')
            if kwargs.get('num_return_sequences', generation_config.num_return_sequences) != 1:
                raise ValueError('answer_first requires one generated answer per prompt')
            answer_kwargs = kwargs.copy()
        elif should_generate_latents is not None:
            raise ValueError('should_generate_latents requires answer_first=True')

        use_cache = kwargs.pop('use_cache', generation_config.use_cache if answer_first else True)
        anchor = (
            self._anchor_prefix(input_ids, attention_mask, kwargs)
            if use_cache and anchor_prefix_cache is not None else None
        )
        if answer_first and anchor is not None and anchor[0].shape[1] == prompt_length:
            # The last prompt token supplies the logits for the first answer token.
            anchor = None
        generation_ids = input_ids
        if not answer_first:
            generation_ids = self.planning_input_ids(input_ids, plan_prefix)
            suffix_mask = attention_mask.new_ones(generation_ids[:, prompt_length:].shape)
            attention_mask = torch.cat([attention_mask, suffix_mask], dim=1)
            if plan_prefix is not None:
                kwargs['plan_prefix'] = plan_prefix
        suppressed_tokens = kwargs.pop('suppress_tokens', generation_config.suppress_tokens) or []
        kwargs.pop('return_dict_in_generate', None)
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
            nonlocal anchor, latent_tokens
            if not answer_first and latent_tokens is None:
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
                anchor = None

        handle = None
        if not answer_first or anchor is not None:
            handle = self.get_model().register_forward_hook(capture_prefill)
        try:
            outputs = self.generate(
                input_ids=generation_ids,
                attention_mask=attention_mask,
                suppress_tokens=[*suppressed_tokens, TRAJ_TOKEN_INDEX],
                use_cache=use_cache,
                return_dict_in_generate=True,
                **kwargs,
            )
        finally:
            if handle is not None:
                handle.remove()

        if answer_first:
            if outputs.sequences.shape[0] != input_ids.shape[0]:
                raise ValueError('answer_first requires one generated answer per prompt')
            if should_generate_latents is None or should_generate_latents(outputs):
                latent_tokens = self._answer_first_latents(
                    input_ids, attention_mask, outputs, answer_kwargs, reuse_answer_cache,
                )
            return outputs, latent_tokens

        # Keep the text-generation contract: callers decode after the original prompt length.
        outputs.sequences = torch.cat(
            [outputs.sequences[:, :prompt_length], outputs.sequences[:, generation_ids.shape[1]:]], dim=1
        )
        return outputs, latent_tokens

    def _answer_first_latents(self, input_ids, attention_mask, outputs, kwargs, reuse_answer_cache):
        prompt_length = input_ids.shape[1]
        answer_ids = outputs.sequences[:, prompt_length:]
        suffix_ids = self.planning_input_ids(answer_ids)
        suffix_mask = attention_mask.new_ones(suffix_ids.shape)
        generation_config = kwargs.get('generation_config') or self.generation_config
        default_eos = generation_config.eos_token_id
        if default_eos is None:
            default_eos = self.generation_config.eos_token_id
        eos_token_id = kwargs.get('eos_token_id', default_eos)
        if input_ids.shape[0] > 1 and eos_token_id is not None:
            # Keep each answer's EOS and exclude padding emitted for already finished rows.
            eos = torch.isin(answer_ids, torch.as_tensor(eos_token_id, device=answer_ids.device).flatten())
            suffix_mask[:, :answer_ids.shape[1]] = (eos.cumsum(dim=-1) - eos.long()) == 0

        image_grid = kwargs.get('image_grid_thw')
        video_grid = kwargs.get('video_grid_thw')
        prompt_positions, rope_deltas = self.get_rope_index(
            input_ids, image_grid, video_grid, kwargs.get('second_per_grid_ts'), attention_mask,
        )
        multimodal = image_grid is not None or video_grid is not None
        first_suffix_position = (
            prompt_length + rope_deltas if multimodal else attention_mask.long().sum(-1, keepdim=True)
        )
        suffix_positions = suffix_mask.long().cumsum(dim=-1) - 1 + first_suffix_position
        suffix_positions = suffix_positions.unsqueeze(0).expand(3, -1, -1)
        full_mask = torch.cat([attention_mask, suffix_mask], dim=1)

        cache = outputs.past_key_values
        prefix_length = outputs.sequences.shape[1] - 1
        if (
            reuse_answer_cache
            and type(outputs) is GenerateDecoderOnlyOutput
            and type(cache) is DynamicCache
            and cache.get_seq_length() == prefix_length
            # The text-only Qwen offset can count masked slots if a row has one prompt token.
            and (
                multimodal or prompt_length == 1 or (first_suffix_position > 1).all()
            )
        ):
            # Generation returns the cache before the last sampled token.
            # DynamicCache appends by replacing tensors, so the returned text cache remains intact.
            cache = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
            suffix_start = prefix_length - prompt_length
            inputs_embeds = self._embed_decoder_inputs(suffix_ids[:, suffix_start:])
            position_ids = suffix_positions[:, :, suffix_start:]
        else:
            cache = None
            prefix_length = 0
            prompt_embeds = self._embed_decoder_inputs(
                input_ids, kwargs.get('pixel_values'), image_grid, kwargs.get('pixel_values_videos'),
                video_grid, kwargs.get('frame_embedding_cache'), kwargs.get('frame_ids'),
            )
            suffix_embeds = self._embed_decoder_inputs(suffix_ids)
            inputs_embeds = torch.cat([prompt_embeds, suffix_embeds], dim=1)
            position_ids = torch.cat([prompt_positions, suffix_positions], dim=-1)

        hidden_states = self.get_model()(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids.to(inputs_embeds.device),
            attention_mask=full_mask.to(inputs_embeds.device),
            past_key_values=cache,
            use_cache=cache is not None,
            cache_position=torch.arange(prefix_length, full_mask.shape[1], device=inputs_embeds.device),
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )[0]
        return hidden_states[:, -self.get_n_query():].clone()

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
        trajectory_source=None,
        generator=None,
        trajectory_noise=None,
        fast_path=None,
        cuda_graph=None,
    ):
        system1 = self.get_system1_type()
        risk_tokens = None
        if trajectory_selector is not None:
            plan_info = {} if trajectory_source is None else dict(plan_source=trajectory_source)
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

            if trajectory_noise is not None and batch_size != 1:
                raise ValueError('Shared or paired trajectory noise requires a single robot')
            sample_noise = randn_tensor if trajectory_noise is None else trajectory_noise.draw
            latents = sample_noise(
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
                    return trajectory_selector.select(latents, risk_tokens, trajectory_pose, **plan_info)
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
                return trajectory_selector.select(latents, risk_tokens, trajectory_pose, **plan_info)
            return latents

        elif 'navdp' in system1:
            if 'async' in system1:
                all_trajs = self.model.navdp.predict_pointgoal_action_async(
                    traj_latents.to(self.get_model().device), images_dp, depths_dp
                )
            else:
                all_trajs = self.model.navdp.predict_pointgoal_action(traj_latents.to(self.get_model().device))
            return all_trajs
