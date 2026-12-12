"""Run two frozen outline adapters with the same inputs, without access to route annotations."""
import argparse
import hashlib
import io
import json
import time
from pathlib import Path

from PIL import Image

from scripts.eval.capture_route_starts import sample_hash
from scripts.train.train_goal_lora import add_model_arguments


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_starts(path):
    rows = []
    seen, routes = set(), {}
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        if set(row) != {'uid', 'scene', 'route', 'instruction', 'image', 'sha256'}:
            raise ValueError('Unexpected input fields')
        route = (row['scene'], row['route'])
        if (row['uid'] in seen or not row['uid'].startswith(row['scene']+'/') or
                not row['scene'].isalnum() or not row['route'].isdecimal() or
                row['image'] != 'frames/%s/%s.png' % route or
                not (path.parent/row['image']).resolve().is_relative_to(path.parent.resolve())):
            raise ValueError('Invalid or duplicate task, route or image')
        if routes.setdefault(route, row['sha256']) != row['sha256']:
            raise ValueError('Inconsistent starting view')
        seen.add(row['uid'])
        rows.append(row)
    if not seen:
        raise ValueError('No starting observations')
    return rows


def rgb(path, expected):
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != expected:
        raise ValueError('Changed start frame')
    with Image.open(io.BytesIO(body)) as image:
        if image.size != (640, 480) or image.mode != 'RGB':
            raise ValueError('Unexpected input dimensions')
        return image.copy()


def verify_rows(rows, predictions, *, paired=True):
    expected = {'original', 'source', 'gray'} if paired else {'source', 'gray'}
    if len(predictions) > len(rows):
        raise ValueError('Too many predictions')
    for row, item in zip(rows, predictions):
        if (set(item) != {'uid', 'sha256', 'answers'} or set(item['answers']) != expected or
                (row['uid'], row['sha256']) != (item['uid'], item['sha256']) or
                any(not isinstance(x, str) for x in item['answers'].values())):
            raise ValueError('Unmatched predictions or image hash')


def run(args):
    import torch

    from internnav.model.basemodel.internvla_n1.vision_sdpa import install_vectorized_vision_sdpa
    from internnav.model.utils.goal_lora import GoalLoRA, load_goal_model
    from internnav.model.utils.route_outline import OutlineLoRA, encode_outline
    from scripts.eval.outline_diagnostics import decode

    rows = read_starts(args.starts)
    config = dict(starts=digest(args.starts), original=digest(args.original) if args.original else None,
                  source=digest(args.source),
                  count=len(rows), uid_sha256=sample_hash(row['uid'] for row in rows), batch_size=args.batch_size,
                  backend=args.backend, model=Path(args.model).name, seed=42, attention='sdpa', vectorized=True)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    meta, output = root/'config.json', root/'predictions.jsonl'
    if meta.exists():
        if not args.resume or json.loads(meta.read_bytes()) != config:
            raise ValueError('Output exists or experiment settings changed')
    else:
        if output.exists():
            raise ValueError('Missing config for existing predictions')
        meta.write_text(json.dumps(config, sort_keys=True), encoding='utf8')
    previous = [json.loads(s) for s in output.read_bytes().splitlines()] if output.exists() else []
    verify_rows(rows, previous, paired=args.original is not None)
    start = len(previous)
    if start < len(rows) and start % args.batch_size:
        raise ValueError('Resume requires a full batch boundary')
    if start == len(rows):
        print('Already complete', start)
        return
    torch.manual_seed(42)
    model, processor = load_goal_model(args.model, backend=args.backend, device=args.device,
                                       attn_implementation='sdpa')
    install_vectorized_vision_sdpa(model)
    first = OutlineLoRA.load(model, args.original) if args.original else None
    second = OutlineLoRA.load(model, args.source)
    blank = Image.new('RGB', (384, 384), (128,)*3)
    begin = time.monotonic()
    with output.open('a', encoding='utf8', newline='\n') as stream:
        for offset in range(start, len(rows), args.batch_size):
            block = rows[offset:offset+args.batch_size]
            images = {}
            encoded = []
            for row in block:
                name = row['image']
                if name not in images:
                    images[name] = rgb(args.starts.parent/name, row['sha256'])
                encoded.append(encode_outline(processor, row['instruction'], images[name], 'cpu'))
            gray = [encode_outline(processor, row['instruction'], blank, 'cpu') for row in block]
            answers = {}
            variants = [('source', second, encoded), ('gray', second, gray)]
            if first is not None:
                variants.insert(1, ('original', first, encoded))
            for label, adapter, inputs in variants:
                with GoalLoRA.activate(adapter):
                    answers[label] = decode(model, processor, inputs)
                if len(answers[label]) != len(block):
                    raise ValueError('Decoder changed the batch size')
            records = [dict(uid=row['uid'], sha256=row['sha256'],
                            answers={k: v[j] for k, v in answers.items()}) for j, row in enumerate(block)]
            stream.write(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records))
            stream.flush()
            print('PREDICTED', offset+len(block), len(rows), round(time.monotonic()-begin, 2), flush=True)
    print('DONE', digest(output), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument('--starts', type=Path, required=True)
    parser.add_argument('--original', type=Path, help='Optional second checkpoint for paired RGB comparison')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1 or args.attn_implementation != 'sdpa':
        parser.error('Expected a positive batch size and SDPA')
    run(args)
