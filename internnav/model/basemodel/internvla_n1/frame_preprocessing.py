"""Optional S2-only CPU cache for immutable PIL frames owned by VisualHistory."""
import copy
import os
import weakref
from collections import OrderedDict

import torch
from PIL import Image


class FramePreprocessor:
    """Reuse normalized Qwen image patches without changing the text/template path.

    S2 captures fresh images and never mutates a captured image. Match *identity*
    with a weak reference, not a bare reused Python ID. Keep CPU tensors only.
    """
    def __init__(self, image_processor, capacity=12):
        if type(capacity) is not int or capacity < 1:
            raise ValueError('Positive cache capacity required')
        self.processor = image_processor
        self.merge_size = image_processor.merge_size
        self.capacity = capacity
        self.entries = OrderedDict()
        self.hits = self.misses = 0

    def clear(self):
        self.entries.clear()
        self.hits = self.misses = 0

    def __call__(self, images, videos=None, **options):
        # Only the immutable, unbatched S2 PIL list is eligible. Fall through
        # for video, nested images and unsupported return types.
        if (videos is not None or options.get('return_tensors') != 'pt'
                or not isinstance(images, (tuple, list)) or not images
                or not all(isinstance(img, Image.Image) for img in images)):
            return self.processor(images=images, videos=videos, **options)
        signature = repr(sorted(options.items()))
        values, grids = [], []
        for image in images:
            key = id(image), signature
            entry = self.entries.get(key)
            if entry is not None and entry[0]() is image:
                self.hits += 1
                self.entries.move_to_end(key)
                _, value, grid = entry
            else:
                self.misses += 1
                item = self.processor(images=[image], videos=None, **options)
                if set(item) != {'pixel_values', 'image_grid_thw'}:
                    return self.processor(images=images, videos=videos, **options)
                value, grid = item['pixel_values'], item['image_grid_thw']
                if not all(isinstance(t, torch.Tensor) and t.device.type == 'cpu' for t in (value, grid)):
                    return self.processor(images=images, videos=videos, **options)
                self.entries[key] = weakref.ref(image), value, grid
                self.entries.move_to_end(key)
                if len(self.entries) > self.capacity:
                    self.entries.popitem(last=False)
            values.append(value)
            grids.append(grid)
        return dict(pixel_values=torch.cat(values), image_grid_thw=torch.cat(grids))


def for_s2(processor):
    """Give S2 a separate wrapper. Goal planning and training keep the native processor."""
    mode = os.environ.get('INTERNVL_PREPROCESS_CACHE', '0')
    if mode == '0':
        return None
    if mode != '1':
        raise ValueError('INTERNVL_PREPROCESS_CACHE expects 0 or 1')
    if type(processor.image_processor).__name__ != 'Qwen2VLImageProcessor':
        raise ValueError('Frame cache requires the per-image Qwen2VLImageProcessor')
    wrapper = copy.copy(processor)
    wrapper.image_processor = FramePreprocessor(processor.image_processor)
    return wrapper
