"""Teacher-forced NLL on held R2R starts, independent of the all-instruction generation benchmark."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from internnav.model.utils.goal_lora import load_goal_model
from internnav.model.utils.route_outline import OutlineLoRA
from scripts.eval.capture_route_starts import sample_hash
from scripts.eval.predict_start_outlines import digest, rgb
from scripts.eval.run_interactive import write_record
from scripts.eval.score_clause_adapter import cohort
from scripts.eval.score_clause_transfer import references, FROZEN
from scripts.train.fit_clause_lora import evaluate, aggregate
from scripts.train.outline_examples import fgr_steps
from scripts.train.train_goal_lora import GoalExample, add_model_arguments


def evaluation_inputs(archive, clauses):
    held, starts, tasks = cohort(archive)
    if digest(clauses) != FROZEN['clauses']:
        raise ValueError('Expected the original evaluation clauses')
    ref = references(starts, tasks, json.loads(clauses.read_bytes()))
    samples, identities, reasons = [], {}, {}
    images = {}
    for line, row in enumerate(held, 1):
        uid = row['uid']
        path = archive / 'ce_starts' / row['image']
        if path not in images:
            rgb(path, row['sha256'])
            images[path] = row['sha256']
        if images[path] != row['sha256']:
            raise ValueError('Different hashes for the same starting image')
        goal = row['instruction']
        target, reason = fgr_steps(goal, ref[uid])
        if reason:
            reasons[uid] = reason
            continue
        identities[line] = dict(uid=uid, image=row['sha256'], scene=row['scene'], route=row['route'])
        samples.append(GoalExample(goal, [], path, json.dumps(target, ensure_ascii=False), line, 0))
    selection = dict(total=len(held), scored=len(samples), excluded=dict(Counter(reasons.values())),
                     uid_sha256=sample_hash(v['uid'] for v in identities.values()),
                     all_uid_sha256=sample_hash(row['uid'] for row in held), excluded_uids=reasons)
    if not samples or len(samples)+len(reasons) != len(held):
        raise ValueError('Incomplete training-protocol loss panel')
    return samples, identities, selection


def paired_ce(reference, candidate, draws=5000, seed=42):
    """Resample paired scenes, then recompute corpus loss per token on the resampled panel."""
    a, b = reference['examples'], candidate['examples']
    stats = defaultdict(lambda: np.zeros(6, dtype=float))
    seen = set()
    for x, y in zip(a, b, strict=True):
        if x['uid'] in seen or any(x[k] != y[k] for k in ('scene', 'route', 'uid', 'image', 'tokens', 'separators')):
            raise ValueError('Unequal evaluation sequences')
        seen.add(x['uid'])
        stats[x['scene']] += [x['nll'], y['nll'], x['tokens'],
                              x['delimiter_nll'], y['delimiter_nll'], x['separators']]
    if not stats or draws < 1:
        raise ValueError('Empty evaluation or resampling distribution')
    data = np.stack([stats[sc] for sc in sorted(stats)])
    count = len(data)
    sample = np.random.default_rng(seed).integers(0, count, size=(draws, count))
    output = dict(scenes=count, instructions=len(seen), seed=seed, draws=draws)
    for offset, name in [(0, 'token_ce'), (3, 'delimiter_ce')]:
        values = data[:, offset:offset+3]
        if np.any(values[:, 2] <= 0) or not np.isfinite(values).all():
            raise ValueError('Missing or nonfinite token group')
        sa, sb, denom = values.sum(0)
        boot = values[sample].sum(axis=1)
        intervals = np.quantile((boot[:, 1]-boot[:, 0])/boot[:, 2], [.025, .975])
        output[name] = dict(delta=float((sb-sa)/denom), ci95=intervals.tolist(), tokens=int(denom),
                            lower_scenes=int((values[:, 1] < values[:, 0]).sum()))
    return output


def score(args):
    samples, identities, selected = evaluation_inputs(args.archive, args.clauses)
    print('ELIGIBLE', selected['scored'], selected['excluded'], flush=True)
    if args.audit_only:
        return
    paths = dict(base=None, reference=args.archive/'source_outline.pt')
    for name in args.adapter:
        label, sep, path = name.partition('=')
        if not sep or label in paths or not label.isidentifier() or not label.isascii():
            raise ValueError('Use a distinct ASCII name=path for each adapter')
        paths[label] = Path(path)
    if digest(paths['reference']) != FROZEN['source']:
        raise ValueError('Wrong frozen adapter')
    config = dict(model=str(args.model), backend=args.backend, attn=args.attn_implementation,
                  sample=selected, labels=digest(args.clauses))
    args.output.mkdir(exist_ok=True, parents=True)
    header = args.output/'config.json'
    if header.exists() and json.loads(header.read_bytes()) != config:
        raise ValueError('Evaluation inputs changed')
    if not header.exists():
        write_record(header, config)
    model = processor = None
    results = {}
    for tag, path in paths.items():
        sha = digest(path) if path else None
        log = args.output / (tag+'.json')
        if log.exists():
            row = json.loads(log.read_bytes())
            if row['weight'] != sha or row['header'] != digest(header) or row['summary'] != aggregate(row['examples']):
                raise ValueError('Mismatched cached NLL')
        else:
            if model is None:
                model, processor = load_goal_model(args.model, backend=args.backend, device=args.device,
                                                   attn_implementation=args.attn_implementation)
            adapter = OutlineLoRA.load(model, path) if path else None
            row = evaluate(model, processor, adapter, samples, identities)
            row.update(weight=sha, header=digest(header))
            write_record(log, row)
        if not math.isfinite(row['summary']['token_ce']):
            raise ValueError('Invalid CE')
        print('HELD_CE', tag, row['summary'], flush=True)
        results[tag] = row
    compared = {k: paired_ce(results['reference'], v) for k, v in results.items() if k != 'reference'}
    report = dict(sample={k: v for k, v in selected.items() if k != 'excluded_uids'},
                  scores={k: v['summary'] for k, v in results.items()}, minus_reference=compared,
                  weights={k: v['weight'] for k, v in results.items()})
    write_record(args.output/'summary.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    for name in ('archive', 'output', 'clauses'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--adapter', nargs='+', required=True)
    parser.add_argument('--audit-only', action='store_true')
    score(parser.parse_args())
