"""Generate held outlines with a permutation of start views, without opening reference labels."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

from scripts.eval.capture_route_starts import sample_hash
from scripts.eval.predict_start_outlines import digest, read_starts, rgb
from scripts.eval.run_interactive import write_record
from scripts.train.train_goal_lora import add_model_arguments

SWAPS = ('within', 'across')
BATCH = 24


def assignments(rows):
    routes, counts = {}, Counter()
    for item in rows:
        key = item['scene'], item['route']
        counts[key] += 1
        value = (item['sha256'], item['image'])
        if routes.setdefault(key, value) != value:
            raise ValueError('Inconsistent images within a route')
    if not counts or set(counts.values()) != {3} or len({r['uid'] for r in rows}) != len(rows):
        raise ValueError('Need three unique instructions per route')
    keys = sorted(routes, key=lambda k: (k[0], routes[k][0], int(k[1])))
    scenes = defaultdict(list)
    for key in keys:
        scenes[key[0]].append(key)
    maps = {name: {} for name in SWAPS}
    for name, blocks in [('across', [keys]), ('within', scenes.values())]:
        for group in blocks:
            for i, key in enumerate(group):
                other = group[(i+len(group)//2) % len(group)]
                if (key[0] == other[0]) != (name == 'within'):
                    raise ValueError('Unexpected donor scene')
                if routes[key][0] == routes[other][0] and (name == 'across' or len(group) != 1):
                    raise ValueError('Repeated start view')
                maps[name][key] = other
        if sorted(maps[name].values()) != sorted(keys):
            raise ValueError('Not a permutation')
    result = []
    for item in rows:
        k = item['scene'], item['route']
        row = dict(uid=item['uid'], scene=k[0], route=k[1], original=routes[k][0],
                   swappable=len(scenes[k[0]]) > 1)
        for name in SWAPS:
            donor = maps[name][k]
            sha, image = routes[donor]
            row[name] = dict(scene=donor[0], route=donor[1], image=image, sha256=sha)
        result.append(row)
    return result


def inputs(starts, adapter, model, backend):
    source = read_starts(starts)
    mapping = assignments(source)
    if (len(mapping) != 1332 or len({x['original'] for x in mapping}) != 313 or
            [x['scene'] for x in mapping if not x['swappable']] != ['8194nk5LbLH']*3):
        raise ValueError('Expected the locked held starts and one singleton scene')
    return source, mapping, dict(starts=digest(starts), uid_sha256=sample_hash(r['uid'] for r in source),
                                 adapter=digest(adapter), model=Path(model).name, backend=backend, batch=BATCH,
                                 seed=42, attention='sdpa', inputs=digest(Path(__file__)))


def verify(block, mapping):
    if len(block) != len(mapping):
        raise ValueError('Unexpected batch length')
    for row, spec in zip(block, mapping):
        if (set(row) != {'uid', 'within', 'across'} or row['uid'] != spec['uid']
                or any(not isinstance(row[name], str) for name in SWAPS)):
            raise ValueError('Mismatched predictions')


def generate(args):
    import torch

    from internnav.model.basemodel.internvla_n1.vision_sdpa import install_vectorized_vision_sdpa
    from internnav.model.utils.goal_lora import GoalLoRA, load_goal_model
    from internnav.model.utils.route_outline import OutlineLoRA, encode_outline
    from scripts.eval.outline_diagnostics import decode

    rows, paired, config = inputs(args.starts, args.adapter, args.model, args.backend)
    if args.attn_implementation != 'sdpa':
        raise ValueError('Require the same vision and text attention')
    work = args.output
    work.mkdir(exist_ok=True, parents=True)
    manifest = work/'assignment.json'
    expected = dict(config=config, pairs=paired)
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_bytes()) != expected:
            raise ValueError('Different donors, checkpoint or experiment config')
    elif list(work.glob('*.json')):
        raise ValueError('Existing predictions have no manifest')
    else:
        write_record(manifest, expected)
    torch.manual_seed(42)
    model, processor = load_goal_model(args.model, backend=args.backend, device=args.device,
                                       attn_implementation='sdpa')
    install_vectorized_vision_sdpa(model)
    adapter = OutlineLoRA.load(model, args.adapter)
    begin = time.monotonic()
    predictions = []
    for offset in range(0, len(rows), BATCH):
        block = rows[offset:offset+BATCH]
        specs = paired[offset:offset+BATCH]
        path = work/f'batch{offset:04d}.json'
        if path.exists():
            records = json.loads(path.read_bytes())
        else:
            records = [dict(uid=r['uid']) for r in block]
            for name in SWAPS:
                images, prompts = {}, []
                for r, pair in zip(block, specs):
                    image = pair[name]
                    label = image['image']
                    if label not in images:
                        images[label] = rgb(args.starts.parent/label, image['sha256'])
                    prompts.append(encode_outline(processor, r['instruction'], images[label], 'cpu'))
                with GoalLoRA.activate(adapter):
                    outputs = decode(model, processor, prompts)
                for record, text in zip(records, outputs, strict=True):
                    record[name] = text
            verify(records, specs)
            write_record(path, records)
        verify(records, specs)
        predictions.extend(records)
        if len(predictions) % 120 == 0:
            print('SWAPPED', len(predictions), len(rows), round(time.monotonic()-begin, 2), flush=True)
    write_record(work/'predictions.json', predictions)
    write_record(work/'run.json', dict(config=config, manifest=digest(manifest),
                                       predictions=digest(work/'predictions.json')))
    print('COMPLETE', len(predictions), digest(work/'predictions.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    for key in ('starts', 'adapter', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    generate(parser.parse_args())
