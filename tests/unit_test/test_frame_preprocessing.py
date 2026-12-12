"""Repeated S2 image identities and reset semantics. Use the original processor for all other inputs."""
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from internnav.model.basemodel.internvla_n1.frame_preprocessing import FramePreprocessor, for_s2


class Qwen2VLImageProcessor:
    merge_size = 2

    def __init__(self):
        self.calls = 0

    def __call__(self, images, videos=None, return_tensors='pt', **kwargs):
        self.calls += 1
        if videos or return_tensors != 'pt':
            return {'original': True}
        return dict(pixel_values=torch.tensor([im.getpixel((0, 0)) for im in images]),
                    image_grid_thw=torch.tensor([[1, *im.size] for im in images]))


def test_s2_cache_is_scoped_and_bounded(monkeypatch):
    base = SimpleNamespace(image_processor=Qwen2VLImageProcessor())
    monkeypatch.setenv('INTERNVL_PREPROCESS_CACHE', '0')
    assert for_s2(base) is None
    monkeypatch.setenv('INTERNVL_PREPROCESS_CACHE', '1')
    wrapped = for_s2(base)
    cache = wrapped.image_processor
    assert cache.processor is base.image_processor and cache.processor is not cache
    a, b = Image.new('RGB', (3, 4), 'white'), Image.new('RGB', (8, 8), 'red')
    for seq in [[a, b], [b, a, a]]:
        regular = base.image_processor(seq)
        got = cache(seq, return_tensors='pt')
        assert all(torch.equal(regular[k], got[k]) for k in regular)
    assert cache.hits == 3 and cache.misses == 2
    cache([a], return_tensors='pt', do_resize=False)
    cache([b.copy()], return_tensors='pt')
    assert cache.misses == 4
    for i in range(24):
        frame = Image.new('RGB', (2, 2), (i, 0, 0))
        assert cache([frame], return_tensors='pt')['pixel_values'][0, 0] == i
    assert len(cache.entries) <= 12
    cache.clear()
    assert not cache.entries and not cache.hits and not cache.misses


def test_unsupported_inputs_fall_back_and_invalid_wrapper_is_rejected(monkeypatch):
    cache = FramePreprocessor(Qwen2VLImageProcessor())
    assert cache([], videos=[1], return_tensors='pt') == {'original': True}
    assert cache([], return_tensors='np') == {'original': True}
    with pytest.raises(ValueError):
        FramePreprocessor(Qwen2VLImageProcessor(), capacity=0)
    for mode in ('bad', '1'):
        monkeypatch.setenv('INTERNVL_PREPROCESS_CACHE', mode)
        with pytest.raises(ValueError):
            for_s2(SimpleNamespace(image_processor=object()))
