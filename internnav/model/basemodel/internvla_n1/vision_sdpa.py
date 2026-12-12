"""Opt-in vectorized window masks for the Qwen2.5-VL vision encoder."""

from types import MethodType

import torch
import torch.nn.functional as F
import transformers


def _vision_grid_on_cpu(module, args, kwargs):
    # The visual encoder builds window and rotary indices from these small grid dimensions.
    if 'grid_thw' in kwargs:
        kwargs['grid_thw'] = kwargs['grid_thw'].cpu()
    elif len(args) >= 2:
        args = (args[0], args[1].cpu(), *args[2:])
    return args, kwargs


def install_vectorized_vision_sdpa(model):
    """Install the optimization on a native Transformers 4.51.0 SDPA vision encoder."""
    if transformers.__version__ != '4.51.0':
        raise RuntimeError('Vectorized Qwen2.5-VL vision SDPA requires transformers==4.51.0')

    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as qwen

    visual = getattr(model, 'visual', None)
    if (
        type(visual) is not qwen.Qwen2_5_VisionTransformerPretrainedModel
        or getattr(visual.forward, '__func__', None) is not qwen.Qwen2_5_VisionTransformerPretrainedModel.forward
    ):
        raise RuntimeError('Vectorized vision SDPA requires the native Qwen2.5-VL visual encoder')
    if getattr(visual, '_vectorized_vision_sdpa_installed', False):
        return

    native_attention = qwen.Qwen2_5_VLVisionSdpaAttention
    attentions = [getattr(block, 'attn', None) for block in visual.blocks]
    if not attentions or any(
        type(attn) is not native_attention or getattr(attn.forward, '__func__', None) is not native_attention.forward
        for attn in attentions
    ):
        raise RuntimeError('Vectorized vision SDPA requires native SDPA attention in every Qwen2.5-VL vision block')

    def vectorized_attention(self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None):
        seq_length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        if position_embeddings is None:
            qwen.logger.warning_once(
                "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
                "through `rotary_pos_emb` (2D tensor of RoPE theta values), to using externally computed "
                "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.54 `rotary_pos_emb` will be "
                "removed and `position_embeddings` will be mandatory."
            )
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos, sin = emb.cos(), emb.sin()
        else:
            cos, sin = position_embeddings
        q, k = qwen.apply_rotary_pos_emb_vision(q, k, cos, sin)

        tokens = torch.arange(seq_length, dtype=torch.int32, device=q.device)
        window_ids = torch.bucketize(tokens, cu_seqlens[1:].to(q.device), right=True)
        attention_mask = (window_ids[:, None] == window_ids[None, :]).unsqueeze(0)
        q = q.transpose(0, 1)
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)
        output = F.scaled_dot_product_attention(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), attention_mask, dropout_p=0.0,
        )
        return self.proj(output.squeeze(0).transpose(0, 1).reshape(seq_length, -1))

    for attn in attentions:
        attn.forward = MethodType(vectorized_attention, attn)
    visual.register_forward_pre_hook(_vision_grid_on_cpu, with_kwargs=True)
    visual._vectorized_vision_sdpa_installed = True
