"""Join per-instruction teacher-forced loss and full autoregressive outcomes, including failures."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from internnav.model.utils.instruction_spans import project
from internnav.model.utils.route_outline import parse_outline
from scripts.eval.goal_diagnostics import macro, paired_bootstrap
from scripts.eval.predict_start_outlines import digest, read_starts, verify_rows
from scripts.eval.route_boundaries import measures
from scripts.eval.run_interactive import write_record
from scripts.eval.score_clause_adapter import cohort
from scripts.eval.score_clause_loss import paired_ce
from scripts.eval.score_clause_transfer import FROZEN, references, sample_hash
from scripts.eval.source_retention import retention
from scripts.train.fit_clause_lora import aggregate

OUTCOMES = ('exact', 'wrong_boundary', 'changed_words', 'over_six', 'invalid_json', 'invalid_command')


def parse_for_audit(raw):
    """Relax only the count cap in the diagnostic column. Never execute these extra commands."""
    try:
        return parse_outline(raw), None
    except ValueError:
        pass
    try:
        items = json.loads(raw)
    except (ValueError, RecursionError):
        return [], 'invalid_json'
    if isinstance(items, list) and len(items) > 6 and len(raw) <= 2048 and all(isinstance(s, str) for s in items):
        try:
            steps = [parse_outline(json.dumps([item], ensure_ascii=False))[0] for item in items]
        except ValueError:
            return [], 'invalid_command'
        if sum(map(len, steps))+len(steps)-1 <= 1000:
            return steps, 'over_six'
    return [], 'invalid_command'


def assess(goal, raw, target):
    steps, reason = parse_for_audit(raw)
    valid = reason is None
    same = bool(steps) and bool(retention(goal, steps)['verbatim_words'])
    cuts = project(goal, steps)
    flags = measures(target, cuts, valid=valid)
    exact = same and cuts == target and None not in target
    category = reason or ('exact' if exact else ('wrong_boundary' if same else 'changed_words'))
    return dict(outcome=category, complete=float(valid and exact), relaxed=float(exact),
                word_sequence=float(valid and same), boundary_f1=flags['boundary_f1'], valid=float(valid),
                count=len(steps), cuts=cuts)


def gold_panel(root, archive, clauses):
    held, all_rows, tasks = cohort(archive)
    starts = archive/'ce_starts/held.jsonl'
    full = archive/'ce_starts/starts.jsonl'
    first = archive/'ce_predict/predictions.jsonl'
    prior = json.loads((archive/'transfer.json').read_bytes())
    header = root/'held_loss/config.json'
    loss = json.loads(header.read_bytes())
    if (held != read_starts(starts) or digest(clauses) != FROZEN['clauses'] or
            prior['fingerprints'] != FROZEN or digest(full) != prior['camera'] or
            digest(first) != prior['predictions'] or loss['labels'] != FROZEN['clauses'] or
            loss['sample']['all_uid_sha256'] != FROZEN['held']):
        raise ValueError('Inputs or cohort changed')
    lookup = references(all_rows, tasks, json.loads(clauses.read_bytes()))
    old = [json.loads(line) for line in first.read_bytes().splitlines()]
    if len(old) != len(all_rows):
        raise ValueError('Missing original answers')
    verify_rows(all_rows, old)
    previous = {row['uid']: row['answers']['source'] for row in old}
    held_uids = {r['uid'] for r in held}
    blocked = {r['sha256'] for r in all_rows if r['uid'] not in held_uids}
    rows = []
    for r in held:
        uid = r['uid']
        target = project(r['instruction'], lookup[uid])
        rows.append(dict(uid=uid, scene=r['scene'], route=r['route'], goal=r['instruction'], target=target,
                         image=r['sha256'], excluded=loss['sample']['excluded_uids'].get(uid),
                         strict=r['sha256'] not in blocked, answers=dict(reference=previous[uid])))
    if (sample_hash(r['uid'] for r in rows if r['strict']) != FROZEN['new_start'] or
            sample_hash(r['uid'] for r in rows if not r['excluded']) != loss['sample']['uid_sha256']):
        raise ValueError('Membership mismatch in the shared-image or loss panel')
    return rows, held, prior['held']['route_macro']['source']


def add_predictions(root, archive, rows, held, label):
    folder = root/'predict'/label/'fgr_predict'
    summary = json.loads((folder/'summary.json').read_bytes())
    meta = json.loads((folder/'config.json').read_bytes())
    source = folder/'predictions.jsonl'
    new = [json.loads(line) for line in source.read_bytes().splitlines()]
    if (len(new) != len(rows) or digest(source) != summary['predictions'] or summary['adapter'] != meta['source']
            or summary['uid_sha256'] != FROZEN['held'] or summary['prior_adapter'] != FROZEN['source']
            or digest(archive/'ce_starts/held.jsonl') != meta['starts'] or meta['uid_sha256'] != FROZEN['held']
            or digest(folder.parent/'fgr_outline.pt') != meta['source']):
        raise ValueError('Incomplete or changed generation files')
    verify_rows(held, new, paired=False)
    for item, pred in zip(rows, new, strict=True):
        item['answers'][label] = pred['answers']['source']
    return summary['adapter'], summary['route_macro']['source']


def load_losses(root, rows, weights):
    eligible = {r['uid']: r for r in rows if not r['excluded']}
    header = digest(root/'held_loss/config.json')
    result = {}
    for name, sha in weights.items():
        snapshot = json.loads((root/'held_loss'/(name+'.json')).read_bytes())
        records = snapshot['examples']
        if (snapshot['header'] != header or snapshot['weight'] != sha or
                [x['uid'] for x in records] != list(eligible) or snapshot['summary'] != aggregate(records)):
            raise ValueError('Different or incomplete loss checkpoint')
        for r in records:
            item = eligible[r['uid']]
            if (any(r[k] != item[k] for k in ('scene', 'route', 'image')) or
                    r['separators'] != len(item['target'])):
                raise ValueError('Loss and generation targets differ')
            item.setdefault('nll', {})[name] = r
        result[name] = snapshot
    return result


def summarize_method(rows, name):
    by_outcome = defaultdict(list)
    by_length = defaultdict(Counter)
    total = Counter({k: 0 for k in OUTCOMES})
    for r in rows:
        pred = r['scores'][name]
        total[pred['outcome']] += 1
        if not r['excluded']:
            by_outcome[pred['outcome']].append(r['nll'][name])
        bucket = str(len(r['target'])+1) if len(r['target']) < 6 else '7+'
        by_length[bucket].update(n=1, correct=int(pred['complete']), relaxed=int(pred['relaxed']))
    if set(total) != set(OUTCOMES) or sum(total.values()) != len(rows):
        raise ValueError('Failure categories do not partition predictions')
    scores = [r['scores'][name] for r in rows]
    quality = {k: math.fsum(r[k] for r in scores)/len(scores) for k in
               ['complete', 'relaxed', 'word_sequence', 'boundary_f1', 'valid']}
    return dict(counts=dict(total), means=quality, by_reference_length={k: dict(v) for k, v in by_length.items()},
                relaxed_correct=int(sum(r['relaxed'] for r in scores)),
                eligible_correct=int(sum(r['scores'][name]['complete'] for r in rows if not r['excluded'])),
                nll_by_outcome={k: aggregate(v) for k, v in by_outcome.items() if v})


def pair_generation(rows, base, variant, draws=5000):
    route_stats = {}
    for name in (base, variant):
        groups = defaultdict(list)
        for item in rows:
            pred = item['scores'][name]
            groups[(item['scene'], item['route'])].append(
                {k: pred[k] for k in ('complete', 'relaxed', 'word_sequence', 'boundary_f1', 'valid')})
        if any(len(group) != 3 for group in groups.values()):
            raise ValueError('Missing paired paraphrases')
        route_stats[name] = {k: macro(v) for k, v in groups.items()}
    boot = paired_bootstrap(route_stats[base], route_stats[variant], draws, 42)
    shift = Counter((r['scores'][base]['outcome'], r['scores'][variant]['outcome']) for r in rows)
    changes = {a: {b: shift[a, b] for b in OUTCOMES} for a in OUTCOMES}
    improved = Counter()
    for r in rows:
        if r['excluded']:
            continue
        a, b = r['nll'][base], r['nll'][variant]
        change = r['scores'][variant]['complete']-r['scores'][base]['complete']
        axis = 'gained' if change > 0 else 'lost' if change < 0 else 'unchanged'
        direction = 'lower' if b['nll'] < a['nll'] else 'higher' if b['nll'] > a['nll'] else 'equal'
        improved[direction+'_'+axis] += 1
    return dict(gained=sum(shift[a, 'exact'] for a in OUTCOMES if a != 'exact'),
                lost=sum(shift['exact', a] for a in OUTCOMES if a != 'exact'),
                paired=boot, transitions=changes, eligible_only=dict(improved))


def audit(root, archive, clauses, labels):
    if (len(set(labels)) != len(labels) or 'reference' in labels or 'base' in labels or not labels
            or any(not x.isidentifier() or not x.isascii() for x in labels)):
        raise ValueError('Invalid checkpoint names')
    rows, held, ref = gold_panel(root, archive, clauses)
    weights, controls = dict(reference=FROZEN['source']), dict(reference=ref)
    for name in labels:
        weights[name], controls[name] = add_predictions(root, archive, rows, held, name)
    losses = load_losses(root, rows, weights)
    for r in rows:
        r['scores'] = {k: assess(r['goal'], answer, r['target']) for k, answer in r.pop('answers').items()}
        del r['goal']
    results = dict(weights=weights, exclusions=dict(Counter(r['excluded'] for r in rows if r['excluded'])),
                   paired_ce={}, cohorts={})
    contrasts = [(a, b) for i, b in enumerate(weights) for a in list(weights)[:i]]
    for a, b in contrasts:
        results['paired_ce'][b+'_minus_'+a] = paired_ce(losses[a], losses[b])
    for group, items in [('held', rows), ('new_start', [r for r in rows if r['strict']])]:
        summary = {name: summarize_method(items, name) for name in weights}
        if group == 'held':
            for name, outcome in summary.items():
                for key in ['complete', 'boundary_f1', 'word_sequence', 'valid']:
                    if abs(outcome['means'][key]-controls[name][key]) > 1e-10:
                        raise ValueError('Classification differs from original benchmark')
                print('OUTCOMES', name, outcome['counts'], 'relaxed', outcome['relaxed_correct'], flush=True)
        results['cohorts'][group] = dict(n=len(items), methods=summary, paired={
            b+'_minus_'+a: pair_generation(items, a, b) for a, b in contrasts})
    dest = root/'outline_audit'
    write_record(dest/'values.json', rows)
    results['values_sha256'] = digest(dest/'values.json')
    write_record(dest/'summary.json', results)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'archive', 'clauses'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--tags', nargs='+', required=True)
    args = parser.parse_args()
    audit(args.root, args.archive, args.clauses, args.tags)
