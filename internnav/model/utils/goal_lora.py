"""Goal-planning adapters for the Qwen language decoder."""
import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn


# A concurrent waypoint forward can see the hooks, but stays outside their activation context.
_active_call = ContextVar('goal_lora_active_call', default=None)


def load_goal_model(model_name, *, backend='internvla', device='cuda:0', attn_implementation='sdpa'):
    """Load a standalone frozen goal planner on one device."""
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if backend == 'internvla':
        from internnav.model.basemodel.internvla_n1.internvla_n1 import InternVLAN1ForCausalLM, InternVLAN1ModelConfig

        model_class = InternVLAN1ForCausalLM
        config = InternVLAN1ModelConfig.from_pretrained(model_name)
        if hasattr(config, 'system1'):
            del config.system1
        model_kwargs = {'config': config}
    elif backend == 'qwen2.5-vl':
        model_class = Qwen2_5_VLForConditionalGeneration
        model_kwargs = {}
    else:
        raise ValueError(f'Unsupported goal model backend: {backend}')

    device = torch.device(device)
    dtype = torch.float32
    if device.type == 'cuda':
        with torch.cuda.device(device):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model, loading_info = model_class.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map={'': device},
        attn_implementation=attn_implementation,
        output_loading_info=True,
        **model_kwargs,
    )
    if loading_info['missing_keys']:
        raise ValueError(f'Goal model is missing pretrained weights: {loading_info["missing_keys"]}')
    processor = AutoProcessor.from_pretrained(model_name)
    return model.eval().requires_grad_(False), processor


def _model_type(model):
    return getattr(type(getattr(model, 'config', None)), 'model_type', None)


class GoalLoRA(nn.Module):
    checkpoint_format = 'internnav-goal-v1'

    def __init__(self, model, rank):
        super().__init__()
        if rank < 1:
            raise ValueError('rank must be positive')
        self.rank = rank
        self.model_type = _model_type(model)
        # A plain list keeps the frozen backbone out of the adapter state dict.
        self.targets = []
        self.branches = nn.ModuleDict()
        decoder = model.get_model() if hasattr(model, 'get_model') else model.model
        decoder = getattr(decoder, 'language_model', decoder)
        for i, layer in enumerate(decoder.layers):
            for name in ('q_proj', 'v_proj'):
                target = getattr(layer.self_attn, name)
                residual = nn.Sequential(
                    nn.Linear(target.in_features, rank, bias=False, dtype=torch.float32),
                    nn.Linear(rank, target.out_features, bias=False, dtype=torch.float32),
                )
                nn.init.zeros_(residual[1].weight)
                self.branches[f'layer{i}_{name}'] = residual.to(target.weight.device)
                self.targets.append(target)
        if not self.targets:
            raise ValueError('No language decoder layers found')

    @staticmethod
    @contextmanager
    def activate(adapter):
        handles = []
        call = object() if adapter is not None else None
        active_token = _active_call.set(call)
        try:
            if adapter is not None:
                for target, branch in zip(adapter.targets, adapter.branches.values()):

                    def add_delta(module, inputs, output, branch=branch):
                        if _active_call.get() is call:
                            return output + branch(inputs[0].to(branch[0].weight.dtype)).to(output.dtype)

                    handles.append(target.register_forward_hook(add_delta))
            yield
        finally:
            for handle in handles:
                handle.remove()
            _active_call.reset(active_token)

    def save(self, path):
        path = Path(path)
        payload = {
            'format': self.checkpoint_format,
            'rank': self.rank,
            'model_type': self.model_type,
            'state': self.state_dict(),
        }
        with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with temporary.open('wb') as stream:
                torch.save(payload, stream)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, model, path):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload.get('format') != cls.checkpoint_format:
            raise ValueError(f'Expected an InternNav goal adapter ({cls.checkpoint_format})')
        if payload.get('model_type') is not None and payload['model_type'] != _model_type(model):
            raise ValueError(f'Goal adapter was trained on {payload["model_type"]}, got {_model_type(model)}')
        adapter = cls(model, payload['rank'])
        adapter.load_state_dict(payload['state'])
        return adapter.eval().requires_grad_(False)
