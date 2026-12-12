"""Time the genuine N1 processor and require bit-exact tensors for overlapping image histories."""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor

from internnav.model.basemodel.internvla_n1.frame_preprocessing import for_s2


def benchmark(processor, sequence):
    wrapper = for_s2(processor)
    if wrapper is None:
        raise ValueError('Enable INTERNVL_PREPROCESS_CACHE=1 for this check')
    timings = {name: [] for name in ('original', 'cached')}
    rows = 0
    for i, images in enumerate(sequence):
        content = [{'type': 'text', 'text': 'Move to the doorway.'}]
        content.extend({'type': 'image', 'image': image} for image in images)
        prompt = processor.apply_chat_template([{'role': 'user', 'content': content}],
                                               tokenize=False, add_generation_prompt=True)
        results = {}
        for name, proc in [('original', processor), ('cached', wrapper)][::1 if i%2 == 0 else -1]:
            start = time.perf_counter()
            results[name] = proc(text=[prompt], images=images, return_tensors='pt')
            if i >= 5:
                timings[name].append((time.perf_counter()-start)*1000)
        a, b = results.values()
        if set(a) != set(b) or any(a[k].dtype != b[k].dtype or not torch.equal(a[k], b[k]) for k in a):
            raise AssertionError(f'Preprocessed tensors differ at batch {i}')
        rows += 1
    cache = wrapper.image_processor
    if not cache.hits or len(cache.entries) > cache.capacity:
        raise AssertionError('Patch cache was not exercised')
    return dict(batches=rows, equal=True, hits=cache.hits, misses=cache.misses, capacity=cache.capacity,
                median_ms={k: statistics.median(v) for k, v in timings.items()})


def histories(path):
    with path.open(encoding='utf8') as f:
        episode = json.loads(next(f))
    recent = []
    for i, step in enumerate(episode['steps'][:48]):
        with Image.open(path.parent / step['image']) as im:
            raw = im.convert('RGB')
        recent = [*recent[-5:], raw.resize((384, 384))]
        yield recent
        if i%3 == 0:
            yield [*recent, raw.resize((640, 480))]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.environ['INTERNVL_PREPROCESS_CACHE'] = '1'
    result = benchmark(AutoProcessor.from_pretrained(args.model), histories(args.episodes))
    print(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf8')
