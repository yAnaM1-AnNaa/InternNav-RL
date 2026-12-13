"""Freeze text-only n-best partitions before scoring the likelihood of valid JSON proposals."""
import argparse
import json
import math
from pathlib import Path

import torch

from internnav.model.utils.context_boundaries import ContextSegmenter, decode
from internnav.model.utils.instruction_spans import words
from internnav.model.utils.route_outline import encode_outline, OUTLINE_TOKENS
from scripts.eval.predict_start_outlines import digest
from scripts.eval.predict_text_panels import FIXED
from scripts.eval.route_panel import write_once
from scripts.eval.score_route_boundaries import HELD_INPUTS
from scripts.train.fit_fgr_boundaries import registered_corpus
from scripts.train.outline_examples import steps_from_cuts
from scripts.train.prepare_language_outlines import gray_frame, tokenizer_identity


def nbest(probabilities, threshold, *, k=8, limit=5):
    """Keep the best k prefixes separately at each cut count. No suffix can change their order."""
    if k < 1 or limit < 0 or not 0. < threshold < 1.:
        raise ValueError('Invalid decoding constraints')

    def odds(p):
        return math.log(p)-math.log1p(-p)

    def order(pair):
        value, chosen = pair
        return -value, -len(chosen), chosen

    groups = [[(0., ())]]+[[] for _ in range(limit)]
    for i, p in enumerate(probabilities, 1):
        if not 0. <= p <= 1.:
            raise ValueError('Invalid probability')
        shift = odds(min(max(p, 1.e-7), 1.-1.e-7))-odds(threshold)
        for n in range(min(i, limit), 0, -1):
            choices = [(s+shift, earlier+(i,)) for s, earlier in groups[n-1]]
            groups[n] = sorted(groups[n]+choices, key=order)[:k]
    result = sorted((pair for group in groups for pair in group), key=order)[:k]
    return [(s, list(cuts)) for s, cuts in result]


def proposals(text, probs, threshold, tokenizer):
    if len(probs)+1 != len(words(text)):
        raise ValueError('Expected one probability per gap')
    expected = decode(probs, threshold)
    best = nbest(probs, threshold)
    if best[0][1] != expected:
        raise ValueError('The highest-scoring set must reproduce the frozen decoder')
    records = []
    for log_odds, cuts in best:
        steps, reason = steps_from_cuts(text, cuts)
        ids = None
        if reason is None:
            raw = json.dumps(steps, ensure_ascii=False)
            ids = tokenizer.encode(raw, add_special_tokens=False)+[tokenizer.eos_token_id]
            if len(ids) > OUTLINE_TOKENS:
                ids, reason = None, 'decode_budget'
        records.append(dict(cuts=cuts, score=log_odds, target=ids, reason=reason))
    return records


def prepare_part(processor, rows, predictor):
    seen = set()
    result = []
    frame = gray_frame()
    for i in range(0, len(rows), 64):
        group = rows[i:i+64]
        scores = predictor.scores([r['instruction'] for r in group])
        for item, probs in zip(group, scores, strict=True):
            if set(item) != {'uid', 'scene', 'route', 'instruction'} or item['uid'] in seen:
                raise ValueError('Expected distinct label-free inputs')
            seen.add(item['uid'])
            text = item['instruction']
            candidates = proposals(text, probs, predictor.threshold, processor.tokenizer)
            template = encode_outline(processor, text, frame, 'cpu')
            if not torch.all(template['attention_mask'] == 1):
                raise ValueError('Unexpected prompt padding')
            prompt = template['input_ids'][0].tolist()
            result.append(dict(uid=item['uid'], scene=item['scene'], route=str(item['route']), goal=text,
                               prompt=prompt, candidates=candidates))
    return result


def prepare(args):
    from transformers import AutoProcessor

    root = args.root
    folder = root/'ranking'
    model = root/'context/context.pt'
    held = root/'transfer/inputs/held.json'
    if digest(model) != FIXED['context'] or digest(held) != HELD_INPUTS:
        raise ValueError('Wrong proposer or evaluation set')
    _, dev = registered_corpus(args)
    labels = {'/'.join(r['key']): r['splits'] for r in dev}
    write_once(folder/'dev_labels.json', labels)
    dev = [dict(uid='/'.join(r['key']), scene=r['key'][0], route=r['key'][1], instruction=r['goal']) for r in dev]
    predictor = ContextSegmenter.load(model)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    config = dict(model=digest(model), tokenizer=tokenizer_identity(args.model),
                  dev=digest(folder/'dev_labels.json'), code=digest(Path(__file__)), samples={})
    for panel, rows in [('dev', dev), ('held', json.loads(held.read_bytes())['rows'])]:
        result = prepare_part(processor, rows, predictor)
        path = folder/(panel+'.json')
        write_once(path, result)
        sizes = [sum(c['target'] is not None for c in r['candidates']) for r in result]
        stats = dict(instructions=len(rows), possible=sum(n > 0 for n in sizes), plans=sum(sizes),
                     multiple=sum(n > 1 for n in sizes), raw_valid=sum(
                         r['candidates'][0]['target'] is not None for r in result), sha256=digest(path))
        config['samples'][panel] = stats
        print('CANDIDATES', panel, stats, flush=True)
    write_once(folder/'manifest.json', config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('root', 'model', 'train', 'dev', 'starts', 'manifest'):
        parser.add_argument('--'+option, type=Path, required=True)
    parser.add_argument('--exclude', type=Path, nargs='+', required=True)
    torch.set_num_threads(1)
    prepare(parser.parse_args())
