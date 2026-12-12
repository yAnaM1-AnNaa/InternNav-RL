"""Apply the released STEPP reconstruction MLP directly to S1 RGB patch tokens."""

from pathlib import Path

import torch
from torch import nn


_WIDTHS = (384, 256, 128, 64, 32, 64, 128, 256, 384)


class DirectSTEPP(nn.Module):
    """Map [..., patches, 384] S1 features to [..., patches, 1] normalized costs."""

    def __init__(self):
        super().__init__()
        layers = []
        for in_features, out_features in zip(_WIDTHS, _WIDTHS[1:]):
            layers.extend((nn.Linear(in_features, out_features, dtype=torch.float32), nn.ReLU()))
        # The released big_nn checkpoint uses model.0, model.2, and so on.
        self.model = nn.Sequential(*layers[:-1])

    def forward(self, tokens):
        if tokens.ndim not in (2, 3) or tokens.shape[-1] != _WIDTHS[0] or not tokens.is_floating_point():
            raise ValueError('Expected floating patch tokens [batch, patches, 384] or [patches, 384]')
        with torch.autocast(tokens.device.type, enabled=False):
            features = tokens.float()
            mse = (self.model(features) - features).square().mean(dim=-1, keepdim=True)
            return (mse / 10.0).clamp(0.0, 1.0)


def load_direct_stepp(path: str | Path, device: str | torch.device = 'cpu') -> DirectSTEPP:
    """Load frozen, FP32 STEPP all-data weights for direct patch reconstruction."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    with torch.random.fork_rng(devices=[]):
        scorer = DirectSTEPP()
    scorer.load_state_dict(state, strict=True)
    return scorer.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
