"""Switch explicitly between the original clause boundaries and action-aligned boundaries."""
from copy import deepcopy
import hashlib
from pathlib import Path

import torch

from .context_boundaries import ContextSegmenter

FORMAT = 'internnav-action-boundaries-v1'
RANK = 4
SCALE = 2.
LAYERS = ('encoder.weight_ih_l0', 'encoder.weight_hh_l0', 'encoder.weight_ih_l0_reverse',
          'encoder.weight_hh_l0_reverse', 'output.0.weight')
SCALARS = ('output.3.weight', 'output.3.bias')


def checked(tensor, dims, dtype):
    if not (isinstance(tensor, torch.Tensor) and tuple(tensor.shape) == dims and tensor.dtype == dtype
            and torch.isfinite(tensor).all()):
        raise ValueError('Invalid shape, type or values in action adapter')
    return tensor


@torch.no_grad()
def merge(base, adapter):
    """Return an ordinary GRU with the update folded into the linear maps. Leave the base intact."""
    if base.kind != 'context' or set(adapter) != set(LAYERS + SCALARS):
        raise ValueError('Missing or extra action parameters')
    net = deepcopy(base)
    for key in LAYERS:
        weight = net.get_parameter(key)
        outputs, inputs = weight.shape
        block = adapter[key]
        if set(block) != {'A', 'B'}:
            raise ValueError('Expected a low-rank update')
        a = checked(block['A'], (inputs, RANK), weight.dtype)
        b = checked(block['B'], (RANK, outputs), weight.dtype)
        weight.add_((a @ b).T*SCALE)
        if not torch.isfinite(weight).all():
            raise ValueError('Non-finite effective weights')
    for key in SCALARS:
        weight = net.get_parameter(key)
        weight.copy_(checked(adapter[key], tuple(weight.shape), weight.dtype))
    return net.eval()


class BoundaryModes:
    """Keep the original and merged weights separate. No mutable global mode or weight swapping."""

    def __init__(self, base, updates, threshold):
        if not updates or len(base.models) != len(updates):
            raise ValueError('Expected one adapter per base model')
        self.clause = base
        models = [merge(net, delta) for net, delta in zip(base.models, updates, strict=True)]
        self.action = ContextSegmenter(models, base.tables, threshold)

    @classmethod
    def load(cls, base_file, adapter_file):
        obj = torch.load(adapter_file, map_location='cpu', weights_only=True)
        if (obj['format'] != FORMAT or obj['rank'] != RANK or obj['scale'] != SCALE or
                obj['base'] != hashlib.sha256(Path(base_file).read_bytes()).hexdigest()):
            raise ValueError('Wrong base or adapter format')
        return cls(ContextSegmenter.load(base_file), obj['updates'], obj['threshold'])

    def __call__(self, text, *, mode='clause'):
        if mode not in ('clause', 'action'):
            raise ValueError('Choose clause or action')
        return (self.action if mode == 'action' else self.clause)(text)
