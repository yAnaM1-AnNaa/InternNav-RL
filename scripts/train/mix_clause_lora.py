"""Select a convex mixture of N1 outline LoRA residuals from the development set only."""
import argparse
import json
import math
from pathlib import Path

import torch

from internnav.model.utils.goal_lora import load_goal_model
from internnav.model.utils.route_outline import OutlineLoRA
from scripts.eval.predict_start_outlines import digest
from scripts.eval.run_interactive import write_record
from scripts.train.fit_clause_lora import evaluate, load_partition
from scripts.train.train_goal_lora import add_model_arguments

GRID = {
    'reference': (1., 0., 0.), 'seed42_e2': (0., 1., 0.), 'seed314_e2': (0., 0., 1.),
    'seeds': (0., .5, .5),
    **{f'new{int(t*100)}': (1-t, t, 0.) for t in (.25, .5, .75)},
    **{f'seeds{int(t*100)}': (1-t, t/2, t/2) for t in (.25, .5, .75)},
}


@torch.no_grad()
def blend(model, adapters, weights):
    """Stack first maps, concatenate weighted second maps. Never mix unpaired factors."""
    if (len(adapters) != len(weights) or any(not 0 <= w <= 1 for w in weights)
            or not math.isclose(math.fsum(weights), 1., abs_tol=1.e-12, rel_tol=0.)):
        raise ValueError('Expected one convex coefficient per adapter')
    pairs = [(a, w) for a, w in zip(adapters, weights) if w]
    result = OutlineLoRA(model, sum(a.rank for a, _ in pairs))
    for adapter, _ in pairs:
        if (not isinstance(adapter, OutlineLoRA) or len(result.targets) != len(adapter.targets)
                or any(a is not b for a, b in zip(result.targets, adapter.targets))):
            raise ValueError('Adapters must target the same outline backbone')
    for key, branch in result.branches.items():
        branch[0].weight.copy_(torch.cat([a.branches[key][0].weight for a, _ in pairs], dim=0))
        branch[1].weight.copy_(torch.cat([w*a.branches[key][1].weight for a, w in pairs], dim=1))
    if any(not torch.isfinite(p).all() for p in result.parameters()):
        raise ValueError('Non-finite blend')
    return result.eval().requires_grad_(False)


def pick(rows):
    if not rows or any(not math.isfinite(x['dev']['token_ce']) or x['dev']['token_ce'] < 0 for x in rows):
        raise ValueError('Expected finite development CE')
    return min(rows, key=lambda x: (x['dev']['token_ce'], x['rank']))


def read(path):
    return json.loads(path.read_bytes())


def inputs(args):
    dev, identities, _, meta = load_partition(args.dev, 'dev', args.clauses)
    paths = [args.reference]
    baseline = {}
    metadata = []
    for seed in (42, 314):
        directory = args.train/f'seed{seed}'
        config, stats = read(directory/'config.json'), read(directory/'metrics.json')
        if (config.pop('seed') != seed or config['dev'] != meta or config['rank'] != 8 or
                config['model'] != str(args.model) or config['clauses'] != digest(args.clauses)
                or config['reference'] != digest(args.reference) or config['backend'] != args.backend
                or config['attention'] != args.attn_implementation or stats['primary'] != 2):
            raise ValueError('Unexpected data, model or training conditions')
        m = stats['epochs'][1]
        path = directory/m['file']
        if m['epoch'] != 2 or path.name != 'epoch2.pt' or digest(path) != m['sha256']:
            raise ValueError('Expected second epoch adapter')
        paths.append(path)
        metadata.append(config)
        baseline[f'seed{seed}_e2'] = m['dev']
        if seed == 42:
            baseline['reference'] = stats['reference']['dev']
        elif baseline['reference'] != stats['reference']['dev']:
            raise ValueError('Reference adapter score changed on the development set')
    if metadata[0] != metadata[1] or len(dev) != 49 or meta['scenes'] != 4:
        raise ValueError('Training seeds are not aligned')
    return dev, identities, metadata[0], baseline, paths


def run(args):
    dev, ids, config, baseline, paths = inputs(args)
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'summary.json').exists():
        raise FileExistsError('Choose a fresh output directory')
    model, processor = load_goal_model(args.model, backend=args.backend, device=args.device,
                                       attn_implementation=args.attn_implementation)
    sources = [OutlineLoRA.load(model, p) for p in paths]
    if any(a.rank != 8 for a in sources):
        raise ValueError('Expected three rank-8 inputs')
    rows = []
    for tag, weights in GRID.items():
        adapter = blend(model, sources, weights)
        out = evaluate(model, processor, adapter, dev, ids)
        stats = out['summary']
        if (stats['samples'], stats['tokens'], stats['delimiters']) != (49, 1373, 99):
            raise ValueError('Different dev targets')
        if tag in baseline:
            for name in ('token_ce', 'delimiter_ce', 'token_accuracy', 'eos_ce'):
                if not math.isclose(stats[name], baseline[tag][name], abs_tol=1e-8, rel_tol=0):
                    raise ValueError(f'Different baseline for {tag} {name}')
        write_record(folder/(tag+'.json'), out)
        rows.append(dict(tag=tag, weights=weights, rank=adapter.rank, dev=stats))
        print('DEV', tag, adapter.rank, stats['token_ce'], stats['delimiter_ce'], flush=True)
    best = pick(rows)
    adapter = blend(model, sources, best['weights'])
    path = folder/'selected.pt'
    adapter.save(path)
    check = evaluate(model, processor, OutlineLoRA.load(model, path), dev, ids)
    if check['summary'] != best['dev']:
        raise ValueError('Re-loaded adapter changed predictions')
    write_record(folder/'summary.json', dict(config=config, inputs=[digest(p) for p in paths],
                                            grid=rows, selected=best['tag'], sha256=digest(path)))
    print('SELECTED', best['tag'], digest(path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    for field in ('train', 'reference', 'dev', 'clauses', 'output'):
        parser.add_argument('--'+field, type=Path, required=True)
    run(parser.parse_args())
