"""Prepare paired System 1 frames, reusing the unchanged goal observation."""

import numpy as np
import torch
from PIL import Image


class Sys1Inputs:
    def __init__(self, device):
        self.device = device
        self.reset()

    def reset(self):
        self._plan = None
        self._goal_rgb = None
        self._goal_depth = None

    def _rgb(self, rgb, dtype):
        pixels = np.asarray(Image.fromarray(rgb).resize((224, 224)), dtype=dtype) / 255.0
        return torch.from_numpy(pixels).to(self.device)

    def _depth(self, depth, scale, cap):
        if depth.ndim == 3:
            depth = depth[..., 0]
        pixels = np.array(Image.fromarray(depth).resize((224, 224)))
        if scale != 1.0:
            pixels = pixels * scale
        if cap is not None:
            np.minimum(pixels, cap, out=pixels)
        return torch.from_numpy(pixels).to(self.device)

    def prepare(self, plan, rgb, depth, *, nextdit, depth_scale=1.0, depth_cap=None):
        dtype = np.float32 if nextdit else np.float64
        if plan is not self._plan:
            self._goal_rgb = self._rgb(plan.rgb_memory, dtype)
            self._goal_depth = None if nextdit else self._depth(plan.depth_memory, depth_scale, depth_cap)
            self._plan = plan
        current_rgb = self._rgb(rgb, dtype)
        rgbs = torch.stack((self._goal_rgb, current_rgb)).unsqueeze(0)
        if nextdit:
            return rgbs, None
        current_depth = self._depth(depth, depth_scale, depth_cap)
        depths = torch.stack((self._goal_depth, current_depth)).unsqueeze(0).unsqueeze(-1)
        return rgbs, depths
