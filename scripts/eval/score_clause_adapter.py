"""Freeze the previously reserved inputs, then compare independently trained outline adapters."""
import argparse
import json
from pathlib import Path

from internnav.model.utils.instruction_spans import BoundaryModel
from scripts.eval.capture_route_starts import sample_hash
from scripts.eval.interactive_vln import route_episodes
from scripts.eval.predict_start_outlines import digest, read_starts, verify_rows
from scripts.eval.run_interactive import write_record
from scripts.eval.score_clause_transfer import FROZEN, estimate, excluded_routes, references, summarize


def cohort(root):
    raw = root/'raw/val_unseen.json.gz'
    tasks = {t.uid: t for t in route_episodes(raw)}
    views = read_starts(root/'ce_starts/starts.jsonl')
    folders = [root/p for p in ('ce_main/direct', 'ce_extra/direct', 'ce_distant_prior/stationary')]
    ignore = excluded_routes(folders, tasks)
    chosen = [v for v in views if (v['scene'], v['route']) not in ignore]
    if digest(raw) != FROZEN['raw'] or sample_hash(v['uid'] for v in chosen) != FROZEN['held']:
        raise ValueError('The reserved camera cohort has changed')
    return chosen, views, tasks


def prepare(root):
    """Use identity and camera records only. No clause annotation or generated answer needed."""
    chosen, _, _ = cohort(root)
    dest = root/'ce_starts/held.jsonl'
    body = ''.join(json.dumps(v, ensure_ascii=False)+'\n' for v in chosen).encode()
    if dest.exists() and dest.read_bytes() != body:
        raise ValueError('Different held input manifest already exists')
    dest.write_bytes(body)
    print('HELD', len(chosen), digest(dest))


def compare(root, clauses):
    chosen, views, tasks = cohort(root)
    held = root/'ce_starts/held.jsonl'
    second = root/'fgr_predict'
    prior = json.loads((root/'transfer.json').read_bytes())
    fit = json.loads((root/'fgr_split/training.json').read_bytes())
    metadata = json.loads((second/'config.json').read_bytes())
    first = root/'ce_predict/predictions.jsonl'
    classifier = root/'fgr_split/large.json'
    if (chosen != read_starts(held) or digest(held) != metadata['starts'] or
            digest(clauses) != FROZEN['clauses'] or prior['fingerprints'] != FROZEN or
            digest(root/'fgr_outline.pt') != metadata['source'] or digest(first) != prior['predictions']
            or metadata['count'] != len(chosen) or metadata['uid_sha256'] != FROZEN['held']
            or metadata['original'] is not None or digest(classifier) != fit['settings']['large']['weights']):
        raise ValueError('Wrong prediction run, adapter, split, or annotation file')
    target = references(views, tasks, json.loads(clauses.read_bytes()))
    old = [json.loads(line) for line in first.read_bytes().splitlines()]
    verify_rows(views, old)
    baseline = {v['uid']: v['answers']['source'] for v in old}
    new = [json.loads(line) for line in (second/'predictions.jsonl').read_bytes().splitlines()]
    verify_rows(chosen, new, paired=False)
    model = BoundaryModel.load(classifier)
    items = []
    for row, pred in zip(chosen, new, strict=True):
        answers = dict(original=baseline[row['uid']], **pred['answers'])
        items.append(estimate(row, target[row['uid']], answers, model))
    result = summarize(items)
    for key in ('complete', 'boundary_f1', 'word_sequence'):
        if abs(result['route_macro']['original'][key]-prior['held']['route_macro']['source'][key]) > 1e-12:
            raise ValueError('Previous reference changed')
    result.update(adapter=metadata['source'], prior_adapter=FROZEN['source'], lexical=digest(classifier),
                  predictions=digest(second/'predictions.jsonl'), batch=metadata['batch_size'])
    write_record(second/'summary.json', result)
    print('SCORED', result['instructions'], result['paired']['source_minus_original']['complete'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument('--prepare', action='store_true')
    command.add_argument('--clauses', type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.root)
    else:
        compare(args.root, args.clauses)
