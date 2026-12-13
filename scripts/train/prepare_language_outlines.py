"""Encode the registered training and development split with a single neutral gray placeholder."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

from internnav.model.utils.route_outline import OUTLINE_TOKENS, encode_outline
from scripts.eval.predict_start_outlines import digest
from scripts.eval.run_interactive import write_record
from scripts.train.fit_clause_lora import delimiter_indices
from scripts.train.fit_fgr_boundaries import metadata, registered_corpus
from scripts.train.outline_examples import steps_from_cuts


def gray_frame():
    return Image.new('RGB', (384, 384), (128,)*3)


def tokenizer_identity(folder):
    filenames = ('tokenizer_config.json', 'config.json', 'preprocessor_config.json',
                 'added_tokens.json', 'merges.txt', 'special_tokens_map.json', 'vocab.json')
    return {name: digest(Path(folder)/name) for name in filenames}


def encode_partition(rows, processor, template):
    tokenizer = processor.tokenizer
    gray = gray_frame()
    if tokenizer.eos_token_id is None:
        raise ValueError('Missing EOS')
    data, omitted = [], {}
    for j, row in enumerate(rows, 1):
        uid = '/'.join(row['key'])
        text = row['goal']
        steps, reason = steps_from_cuts(text, row['splits'])
        if reason:
            omitted[uid] = reason
            continue
        target = json.dumps(steps, ensure_ascii=False)
        ids = tokenizer.encode(target, add_special_tokens=False)+[tokenizer.eos_token_id]
        if len(ids) > OUTLINE_TOKENS:
            omitted[uid] = 'decode_budget'
            continue
        indices = delimiter_indices(target, tokenizer, ids)
        batch = encode_outline(processor, text, gray, 'cpu')
        if (not torch.all(batch['attention_mask'] == 1) or
                any(not torch.equal(batch[k], template[k]) for k in ('image_grid_thw', 'pixel_values'))):
            raise ValueError('Placeholder or mask changed across prompts')
        data.append(dict(uid=uid, goal=text, prompt=batch['input_ids'][0].tolist(), target=ids, separators=indices))
        if j % 1000 == 0:
            print('PREPARED', j, len(data), flush=True)
    if not data or len({r['uid'] for r in data}.union(omitted)) != len(rows):
        raise ValueError('Incomplete or duplicate language corpus')
    return dict(raw=metadata(rows), encoded=len(data), excluded=dict(Counter(omitted.values())),
                excluded_uids=omitted, tokens=sum(len(r['target']) for r in data),
                separators=sum(len(r['separators']) for r in data)), data


def prepare(args):
    from transformers import AutoProcessor

    train, dev = registered_corpus(args)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    template = encode_outline(processor, train[0]['goal'], gray_frame(), 'cpu')
    config = dict(version=1, processor=tokenizer_identity(args.model),
                  manifest=digest(args.manifest), source=digest(args.train),
                  image='gray128_384', grid=template['image_grid_thw'].tolist(), splits={})
    path = args.output/'config.json'
    if path.exists():
        raise FileExistsError('Prepared corpus exists')
    for name, rows in [('train', train), ('dev', dev)]:
        info, data = encode_partition(rows, processor, template)
        dest = args.output/(name+'.json')
        write_record(dest, data)
        config['splits'][name] = dict(info, sha256=digest(dest))
        print('SPLIT', name, info['encoded'], info['excluded'], info['tokens'], flush=True)
    write_record(path, config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'train', 'dev', 'starts', 'manifest', 'output'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--exclude', type=Path, required=True, nargs=2)
    prepare(parser.parse_args())
