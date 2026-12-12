"""Audit only the shared action prefix of two direct R2R policies with different query order."""
import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from scripts.eval.record_irostraj import reply_kind
from scripts.eval.run_interactive import write_record
from scripts.eval.summarize_interactive import read_arm, summarize


def kind(text):
    return 'down' if text.strip() == '↓' else reply_kind(text)


def answers(q):
    return [q['reply'], *q.get('down_replies', [q['down_reply']] if 'down_reply' in q else [])]


def check_config(first, second):
    if (first['switches'].get('QUERY_ORDER'), second['switches'].get('QUERY_ORDER')) != ('prefill', 'answer_first'):
        raise ValueError('Expected prefill and answer_first, respectively')
    candidate = dict(first, switches=dict(first['switches'], QUERY_ORDER='answer_first'))
    if candidate != second:
        raise ValueError('Other navigation settings changed')


def fork(first, second, preview=None):
    """Identify the first logged difference. Paths and latent tensors are not matched after this point."""
    checked = saved = 0
    phase = 'same'
    transition = None
    initial = None
    for i, (x, y) in enumerate(zip(first, second)):
        if x['index'] != i or y['index'] != i or math.dist(x['pose'], y['pose']) > 1e-5:
            raise ValueError('Unmatched pose before the first decision difference')
        if preview is not None and 'rgb' in x and 'rgb' in y:
            filename = f'{i:04d}.jpg'
            if x['rgb'] != filename or y['rgb'] != filename or not preview(filename):
                raise ValueError('Unmatched camera preview')
            saved += 1
        queries = [event['info'].get('queries', []) for event in (x, y)]
        if max(map(len, queries)) > 1 or (i == 0 and min(map(len, queries)) != 1):
            raise ValueError('Use direct single-query policies')
        if len(queries[0]) != len(queries[1]):
            phase = 'request_time'
        elif queries[0]:
            a, b = (v[0] for v in queries)
            if (a['instruction'], a['frames']) != (b['instruction'], b['frames']):
                raise ValueError('Different instruction or history before a reply difference')
            if i == 0:
                initial = kind(a['reply']) + '_to_' + kind(b['reply'])
            checked += 1
            aa, bb = answers(a), answers(b)
            for j, (u, v) in enumerate(zip(aa, bb)):
                if u.strip() != v.strip():
                    transition = kind(u) + '_to_' + kind(v)
                    phase = ('down_' if j else 'level_') + ('type' if kind(u) != kind(v) else 'text')
                    break
            if phase == 'same' and len(aa) != len(bb):
                phase = 'look_count'
        if phase == 'same' and x['action'] != y['action']:
            phase = 'action_only'
        if phase != 'same':
            return dict(index=i, phase=phase, initial=initial, transition=transition, queries=checked, saved=saved)
        if x.get('collided') != y.get('collided') or abs(x.get('moved_m', 0)-y.get('moved_m', 0)) > 1e-5:
            raise ValueError('Identical controls gave different motion')
    if len(first) != len(second) or not first:
        raise ValueError('Unexplained episode length')
    return dict(index=None, phase=phase, initial=initial, transition=transition, queries=checked, saved=saved)


def sensitivity(arms):
    """Drop a scene at a time, recomputing the same equal-scene estimate."""
    one, two = (r['by_scene'] for r in arms.values())
    rows = list(one)
    if len(rows) < 2:
        raise ValueError('Need more than one scene')
    out = {}
    for metric in ('success', 'spl', 'ne_m', 'strict_1m', 'oracle_success', 's2'):
        delta = [two[s][metric]-one[s][metric] for s in rows]
        reduced = [mean(delta[:i]+delta[i+1:]) for i in range(len(rows))]
        out[metric] = dict(mean=mean(delta), minimum=min(reduced), maximum=max(reduced))
    return out


def audit(root, ordered, *, skip, limit, scenes):
    arms = {k: read_arm(d/'direct', skip=skip, limit=limit) for k, d in [('base', root), ('answer', ordered)]}
    report = summarize(arms, expected_scenes=scenes, draws=1)
    forks = []
    grouped = defaultdict(Counter)
    for uid, left in arms['base'].items():
        right = arms['answer'][uid]
        check_config(left['config'], right['config'])
        a, b = root/'direct'/uid, ordered/'direct'/uid

        def same_preview(name):
            return (a/name).read_bytes() == (b/name).read_bytes()

        if not all(row['events'][0].get('rgb') for row in (left, right)):
            raise ValueError('A saved preview is required at time zero')
        divergence = fork(left['events'], right['events'], same_preview)
        forks.append(divergence)
        status = left['stats']['status']
        before, after = left['stats']['success'], right['stats']['success']
        counts = dict(n=1, gained=int(after and not before), lost=int(before and not after),
                      before=int(before), after=int(after))
        grouped['terminal/'+status].update(counts)
        grouped['difference/'+divergence['phase']].update(counts)
    changed = [r['index'] for r in forks if r['index'] is not None]
    transitions = Counter(r['transition'] for r in forks if r['transition'])
    return dict(episodes=report['episodes'], scenes=report['scenes'], uid_sha256=report['uid_sha256'],
                initial=dict(Counter(r['initial'] for r in forks)), first_reply_change=dict(transitions),
                checked_queries=sum(r['queries'] for r in forks), checked_previews=sum(r['saved'] for r in forks),
                at_start=changed.count(0), median_first_difference=median(changed) if changed else None,
                changes={k: dict(v) for k, v in grouped.items()}, drop_one_scene=sensitivity(report['arms']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    reports = {}
    for key, first, second, skip, count in [('first', 'ce_main', 'ce_answer', 0, 11),
                                            ('replication', 'ce_extra', 'ce_extra_answer', 6, 10)]:
        item = audit(args.root/first, args.root/second, skip=skip, limit=skip+6, scenes=count)
        if item['episodes'] != count*6:
            raise ValueError('Expected six paired episodes per scene')
        reports[key] = item
        print(key, item['episodes'], item['checked_queries'], item['checked_previews'])
    write_record(args.output, reports)
