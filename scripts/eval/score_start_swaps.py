"""Score held N1 view permutations separately from label-free generation."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.eval.audit_outline_learning import add_predictions, assess, gold_panel, pair_generation, summarize_method
from scripts.eval.predict_start_outlines import digest
from scripts.eval.predict_start_swaps import inputs, SWAPS, verify
from scripts.eval.run_interactive import write_record
from scripts.eval.score_clause_loss import evaluation_inputs, paired_ce
from scripts.train.fit_clause_lora import aggregate
from scripts.train.train_goal_lora import add_model_arguments


def load(p):
    return json.loads(p.read_bytes())


def valid_run(args):
    starts = args.archive/'ce_starts/held.jsonl'
    rows, mapping, config = inputs(starts, args.adapter, args.model, args.backend)
    folder = args.root/'swapped'/args.tag
    meta = load(folder/'run.json')
    desc = folder/'assignment.json'
    generated = folder/'predictions.json'
    if (not args.tag.isidentifier() or args.attn_implementation != 'sdpa' or
            meta != dict(config=config, manifest=digest(desc), predictions=digest(generated)) or
            load(desc) != dict(config=config, pairs=mapping)):
        raise ValueError('Start images or generation config changed')
    answers = load(generated)
    verify(answers, mapping)
    loss_source = args.root/'held_loss'/(args.tag+'.json')
    baseline = load(loss_source)
    if (baseline['weight'] != config['adapter'] or
            baseline['header'] != digest(args.root/'held_loss/config.json') or
            baseline['summary'] != aggregate(baseline['examples'])):
        raise ValueError('Wrong reference adapter or loss labels')
    expected = dict(adapter=config['adapter'], donors=digest(desc), loss=digest(loss_source),
                    labels=digest(args.clauses), model=str(args.model), backend=args.backend)
    return folder, rows, mapping, answers, baseline, expected


def losses(args):
    from internnav.model.utils.goal_lora import load_goal_model
    from internnav.model.utils.route_outline import OutlineLoRA
    from scripts.train.fit_clause_lora import evaluate
    from scripts.train.prepare_language_outlines import gray_frame

    folder, starts, pairs, _, base, header = valid_run(args)
    samples, ids, _ = evaluation_inputs(args.archive, args.clauses)
    if ([ids[ex.episode_line]['uid'] for ex in samples] != [r['uid'] for r in base['examples']]
            or any(ex.goal != starts[ex.episode_line-1]['instruction'] for ex in samples)):
        raise ValueError('Different evaluation order')
    model, processor = load_goal_model(args.model, backend=args.backend, device=args.device,
                                       attn_implementation='sdpa')
    adapter = OutlineLoRA.load(model, args.adapter)
    # The identity keys refer to the recipient. Observed view hashes are separate.
    probe = samples[:4]
    original = evaluate(model, processor, adapter, probe, ids)
    if original['examples'] != base['examples'][:len(probe)]:
        raise ValueError('Unperturbed NLL probe changed')
    with TemporaryDirectory(dir=folder) as tmp:
        blank = Path(tmp)/'gray.png'
        gray_frame().save(blank)
        for name in (*SWAPS, 'gray'):
            out = folder/(name+'_loss.json')
            if out.exists():
                if load(out)['config'] != header:
                    raise ValueError('Stale input')
                continue
            views, copied = {}, []
            for ex in samples:
                pair = pairs[ex.episode_line-1]
                frame = blank if name == 'gray' else args.archive/'ce_starts'/pair[name]['image']
                image_hash = digest(frame)
                if name != 'gray' and image_hash != pair[name]['sha256']:
                    raise ValueError('Changed substitute view')
                copied.append(ex._replace(image=frame))
                views[pair['uid']] = image_hash
            scores = evaluate(model, processor, adapter, copied, ids)
            for r in scores['examples']:
                r['observed'] = views[r['uid']]
            scores['config'] = header
            paired_ce(base, scores)
            write_record(out, scores)
            print('LOSS', name, scores['summary'], flush=True)


def statistics(rows, base, variant):
    x, y = (dict(examples=[r['nll'][name] for r in rows if not r['excluded']]) for name in (base, variant))
    images = Counter()
    for item in rows:
        a, b = (item['scores'][name] for name in (base, variant))
        images['changed_output'] += int(item['text'][base] != item['text'][variant])
        images['changed_cuts'] += int(a['cuts'] != b['cuts'])
        images['changed_outcome'] += int(a['outcome'] != b['outcome'])
    methods = {name: summarize_method(rows, name) for name in (base, variant)}
    counts = {name: aggregate(m['examples']) for name, m in zip((base, variant), (x, y))}
    return dict(n=len(rows), scenes=len({r['scene'] for r in rows}), changes=dict(images), methods=methods,
                scores=counts, ce=paired_ce(x, y), contrast=pair_generation(rows, base, variant))


def score(args):
    from scripts.train.prepare_language_outlines import gray_frame

    folder, starts, pairs, predicted, base, header = valid_run(args)
    records, held, _ = gold_panel(args.root, args.archive, args.clauses)
    sha, expected = add_predictions(args.root, args.archive, records, held, args.tag)
    if starts != held or sha != header['adapter']:
        raise ValueError('Primary benchmark mismatch')
    raw_path = args.root/'predict'/args.tag/'fgr_predict/predictions.jsonl'
    old = [json.loads(line) for line in raw_path.read_bytes().splitlines()]
    arrays = dict(real=base)
    with TemporaryDirectory(dir=folder) as tmp:
        blank = Path(tmp)/'gray.png'
        gray_frame().save(blank)
        blank_sha = digest(blank)
    for name in (*SWAPS, 'gray'):
        raw = load(folder/(name+'_loss.json'))
        if raw['config'] != header or raw['summary'] != aggregate(raw['examples']):
            raise ValueError('Inconsistent shifted loss')
        paired_ce(base, raw)
        arrays[name] = raw
    values = {key: {r['uid']: r for r in d['examples']} for key, d in arrays.items()}
    for r, pair, row, pred in zip(records, pairs, old, predicted, strict=True):
        uid = r['uid']
        if (uid != row['uid'] or pred['uid'] != uid or pair['uid'] != uid or
                r['answers'][args.tag] != row['answers']['source'] or r['image'] != pair['original']):
            raise ValueError('Predictions do not correspond to the selected route')
        r['swappable'] = pair['swappable']
        r['text'] = dict(real=row['answers']['source'], gray=row['answers']['gray'],
                         within=pred['within'], across=pred['across'])
        r['scores'] = {k: assess(r['goal'], text, r['target']) for k, text in r['text'].items()}
        if not r['excluded']:
            r['nll'] = {name: table[uid] for name, table in values.items()}
            if (any(r['nll'][k]['observed'] != pair[k]['sha256'] for k in SWAPS)
                    or r['nll']['gray']['observed'] != blank_sha or r['nll']['real']['image'] != r['image']):
                raise ValueError('Recorded NLL has a different observed view')
    checks = [('within', 'real'), ('across', 'real'), ('gray', 'real'), ('across', 'within')]
    primary = [r for r in records if r['swappable']]
    results = {}
    for a, b in checks:
        group = primary if 'within' in (a, b) else records
        key = b+'_minus_'+a
        out = results[key] = statistics(group, a, b)
        d = out['contrast']['paired']['complete']
        print(key, out['n'], out['changes']['changed_output'], out['contrast']['gained'],
              out['contrast']['lost'], round(d['delta'], 6), [round(x, 6) for x in d['ci95']])
    real = results['real_minus_gray']['methods']['real']['means']
    if any(abs(real[k]-expected[k]) > 1e-10 for k in ('complete', 'boundary_f1', 'word_sequence', 'valid')):
        raise ValueError('Source score changed')
    for r in records:
        r['changes'] = {b+'_minus_'+a: r['text'][b] != r['text'][a] for a, b in checks}
        for k in ('text', 'answers', 'goal'):
            del r[k]
    write_record(folder/'pairs.json', records)
    write_record(folder/'summary.json', dict(tag=args.tag, config=header, run=digest(folder/'run.json'),
                                             pairs=digest(folder/'pairs.json'), results=results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    for key in ('root', 'archive', 'adapter', 'clauses'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--losses', action='store_true')
    args = parser.parse_args()
    if args.losses:
        losses(args)
    score(args)
