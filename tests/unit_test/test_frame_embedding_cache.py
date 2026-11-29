import unittest

import torch

from internnav.model.basemodel.internvla_n1.frame_embedding_cache import FrameEmbeddingCache


class ReducedVisionEncoder:
    spatial_merge_size = 2

    def __init__(self):
        self.batch_sizes = []

    def __call__(self, pixels, grid_thw):
        self.batch_sizes.append(len(grid_thw))
        return pixels.reshape(-1, 4, pixels.shape[-1]).sum(dim=1)


class FrameEmbeddingCacheTests(unittest.TestCase):
    def test_reorder_repeated_hits_eviction_and_shape(self):
        encoder = ReducedVisionEncoder()
        cache = FrameEmbeddingCache(capacity=2)
        frames = torch.arange(32).float().reshape(4, 4, 2)
        grid = torch.tensor([[1, 2, 2]])

        def encode(*ids):
            pixels = torch.cat([frames[i] for i in ids])
            features = cache.encode(encoder, pixels, grid.repeat(len(ids), 1), ids)
            torch.testing.assert_close(features, torch.stack([frames[i].sum(0) for i in ids]))

        encode(0, 1)
        encode(1, 0)
        encode(0, 2, 2)
        encode(1)
        self.assertEqual(encoder.batch_sizes, [2, 1, 1])
        cache.clear()
        encode(1)
        self.assertEqual(encoder.batch_sizes, [2, 1, 1, 1])
        with self.assertRaises(ValueError):
            cache.encode(encoder, frames[0], grid, [])
