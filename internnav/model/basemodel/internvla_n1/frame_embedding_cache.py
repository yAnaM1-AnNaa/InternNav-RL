"""Bounded cache for deterministic, episode-local Qwen visual embeddings."""
from collections import OrderedDict

import torch


class FrameEmbeddingCache:
    def __init__(self, capacity=16):
        if capacity < 1:
            raise ValueError('capacity must be positive')
        self.capacity = capacity
        self._features = OrderedDict()

    def clear(self):
        self._features.clear()

    def encode(self, visual, pixels, grid, frame_ids):
        """Frame IDs refer to immutable images from this episode and processor."""
        shapes = grid.tolist()
        if len(frame_ids) != len(shapes):
            raise ValueError('one frame ID is required per image grid')
        sizes = [t * h * w for t, h, w in shapes]
        merge_area = visual.spatial_merge_size ** 2
        chunks = pixels.split(sizes)
        keys = [(frame_id, tuple(shape), pixels.device, pixels.dtype) for frame_id, shape in zip(frame_ids, shapes)]
        missing = {}
        features = {}
        for index, key in enumerate(keys):
            if key in self._features:
                features[key] = self._features[key]
            else:
                missing.setdefault(key, index)
        if missing:
            indices = list(missing.values())
            encoded = visual(torch.cat([chunks[i] for i in indices]), grid_thw=grid[indices])
            for key, value in zip(missing, encoded.split([sizes[i] // merge_area for i in indices])):
                # Each entry owns its storage, so eviction frees the corresponding frame.
                features[key] = value.detach().clone()
        for key in keys:
            self._features[key] = features[key]
            self._features.move_to_end(key)
            if len(self._features) > self.capacity:
                self._features.popitem(last=False)
        return torch.cat([features[key] for key in keys])
