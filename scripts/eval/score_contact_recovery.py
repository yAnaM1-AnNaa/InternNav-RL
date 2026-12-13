"""Audit actions, odometry, command changes and outcomes for matched contact-recovery branches."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from internnav.model.utils.route_outline import parse_outline
from scripts.eval.recover_contact import check_prefix, triggered_prefix
from scripts.eval.reference_paths import ReferencePaths
from scripts.eval.route_progress import progress
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_route_panel import CachedReference
from scripts.eval.summarize_interactive import metrics, read_arm, summarize

# Numbers fixed in round4_recovery.md, prior to running any of the recovery policies.
GROUPS = dict(first=('ce_answer', 0, 6, 66, 20), second=('ce_extra_answer', 6, 12, 60, 14))
ARMS = ('restart', 'resume', 'matched', 'tagger', 'tracker')


def clean_events(events):
    return [{k: v for k, v in event.items() if k != 'rgb'} for event in events]


def audit_branch(before, after, name, lengths, *, tracker=None):
    if (name not in ARMS or after['arm'] != name or after['timing_available'] is not False or
            any(before[k] != after[k] for k in ('uid', 'seed', 'rank', 'task'))):
        raise ValueError('Branch identity changed')
    events = after['events']
    prefix = triggered_prefix(before['events'])
    if after['intervened'] != (prefix is not None):
        raise ValueError('Trigger selection depends on the branch')
    if prefix is None:
        if (clean_events(before['events']) != clean_events(events) or
                any(before[k] != after[k] for k in ('positions', 'distances', 'stats'))):
            raise ValueError('A non-triggered episode was modified')
        return None
    index = len(prefix)
    check_prefix(before, after, index)
    if any(a['info'] != b['info'] for a, b in zip(before['events'][:index], events[:index], strict=True)):
        raise ValueError('Incorrect model-call counts in the common prefix')
    details = [i for i, e in enumerate(events) if 'recovery' in e['info']]
    if details != [index]:
        raise ValueError('Missing or misplaced recovery')
    rotation = next((a for a in reversed(prefix) if a in ('turn_left', 'turn_right')), 'turn_left')
    turns = [i for i, e in enumerate(events) if e['info'].get('recovery_turn')]
    if (turns != list(range(index, min(index+3, before['config']['budget']))) or
            any(events[i]['action'] != rotation for i in turns)):
        raise ValueError('Incorrect initial recovery rotation')
    traveled = math.fsum(e['moved_m'] for e in events[:index] if e['action'] == 'move_forward')
    info = events[index]['info']
    rec = info['recovery']
    invalid = bool(info.get('outline_error'))
    has_outline = 'outline' in info
    if int(has_outline)+int(invalid) != int(name != 'restart'):
        raise ValueError('Missing or extra outline attempt')
    raw = before['task']['instruction']
    command = raw
    skip = 0
    if has_outline:
        steps = parse_outline(json.dumps(info['outline'], ensure_ascii=False))
        if name == 'tracker':
            if tracker is None or tracker.mode != 'history' or tracker.lengths != lengths:
                raise ValueError('Missing or incorrect progress tracker')
            tracker.reset()
            for event in events[:index+1]:
                tracker.observe(event['pose'])
            predicted = tracker.predict(steps)
            values = rec.get('step_probabilities', ())
            if len(values) != len(steps) or any(
                    not math.isclose(p, q, abs_tol=1e-6) for p, q in zip(predicted['probabilities'], values)):
                raise ValueError('Step probabilities changed')
            skip = predicted['index']
        else:
            skip = progress(steps, lengths, traveled)
        command = ' '.join(steps[skip:])
    if ('step_probabilities' in rec) != (name == 'tracker' and has_outline):
        raise ValueError('Unexpected probability record')
    if (rec['direction'] != rotation or not math.isclose(rec['moved_m'], traveled, abs_tol=1e-5)
            or rec['skipped'] != skip or command != rec['instruction']):
        raise ValueError('Command suffix changed or progress mismatch')
    for e in events[index:]:
        if any(q['instruction'] != command for q in e['info'].get('queries', ())):
            raise ValueError('A later query used another instruction')
    # The next blocked translation, before any successful movement, remains the third strike.
    nxt = next((i for i in range(index, len(events)) if events[i]['action'] == 'move_forward'), None)
    if (nxt is not None and events[nxt]['collided'] and nxt+1 < before['config']['budget']
            and (len(events) != nxt+2 or events[nxt+1]['action'] != 'blocked')):
        raise ValueError('Recovery reset the collision budget')
    return dict(index=index, turns=len(turns), moved_m=traveled, skipped=skip, invalid=invalid,
                changed=' '.join(command.split()) != ' '.join(raw.split()), direction=rotation,
                source_success=bool(before['stats']['success']), success=bool(after['stats']['success']),
                s2_change=metrics(after)['s2']-metrics(before)['s2'])


def compare_tracker(tagger, tracker, ids):
    """Check the same tagger, suffix choice and exact post-trigger action repeatability."""
    rows = {}
    for key in sorted(ids):
        a, b = tagger[key]['events'], tracker[key]['events']
        i, j = (next(e['info'] for e in seq if 'recovery' in e['info']) for seq in (a, b))
        if i.get('outline') != j.get('outline') or i.get('outline_error') != j.get('outline_error'):
            raise ValueError('Mismatched tagger outputs in progress comparison')
        different = i['recovery']['instruction'] != j['recovery']['instruction']
        same = [e['action'] for e in a] == [e['action'] for e in b]
        rows[key] = dict(changed=different, actions_identical=same,
                         tagger_skipped=i['recovery']['skipped'], tracker_skipped=j['recovery']['skipped'],
                         tagger_success=tagger[key]['stats']['success'], tracker_success=tracker[key]['stats']['success'])
    return dict(changed=sum(r['changed'] for r in rows.values()),
                different_actions=sum(not r['actions_identical'] for r in rows.values()),
                unexpected=sum(not r['changed'] and not r['actions_identical'] for r in rows.values()), cases=rows)


def after_contact(rows, cuts):
    """Describe motion opportunities after contact, including episodes with no translation left."""
    summary = dict(near_at_trigger=0, post_contact_visit=0, new_visit=0, no_forward=0,
                   collided=0, free=0, reached_after_free=0, queried=0, done=0, blocked=0,
                   timeout=0, success=0, other=0)
    for uid, index in cuts.items():
        row = rows[uid]
        distances, radius = row['distances'], row['task']['radius']
        if not 0 <= index < len(distances) or len(distances) != row['stats']['moves']+1:
            raise ValueError('Missing distance at contact')
        near = distances[index] < radius
        visited = min(distances[index:]) < radius
        events = row['events'][index:]
        advance = next((e for e in events if e['action'] == 'move_forward'), None)
        first = 'no_forward' if advance is None else 'collided' if advance['collided'] else 'free'
        status = row['stats']['status']
        summary[first] += 1
        summary[status if status in ('done', 'blocked', 'timeout') else 'other'] += 1
        summary['success'] += int(row['stats']['success'])
        summary['queried'] += int(any(e['info'].get('queries') for e in events))
        summary['near_at_trigger'] += int(near)
        summary['post_contact_visit'] += int(visited)
        summary['new_visit'] += int(not near and visited)
        summary['reached_after_free'] += int(first == 'free' and not near and visited)
    return summary


def signature(folder, group):
    h = hashlib.sha256()
    for uid in sorted(group):
        h.update(fingerprint(folder/(uid+'.json')).encode())
    return h.hexdigest()


def batch(root, archive, label, refs, *, inputs_only=False):
    group, skip, limit, n, expected = GROUPS[label]
    direct = archive/group/'direct'
    base = read_arm(direct, skip=skip, limit=limit)
    identities = {r['uid'] for r in base.values() if triggered_prefix(r['events']) is not None}
    scenario = next(iter(base.values()))['config']
    if (len(base) != n or len(identities) != expected or scenario['budget'] != 120
            or scenario['switches']['QUERY_ORDER'] != 'answer_first' or scenario['seed'] != 42):
        raise ValueError('Wrong original direct control')
    original = signature(direct, base)
    paths = {'resume': ('outline_adapter', archive/'outline.pt'),
             'matched': ('outline_adapter', root/'train/seed42/epoch2.pt'),
             'tagger': ('context_tagger', root/'context/context.pt')}
    progress_file = archive/'progress.json'
    training = json.loads(progress_file.read_bytes())['training']
    if set(training['scenes']) & {v['task']['scene'] for v in base.values()}:
        raise ValueError('Training and recovery scenes overlap')
    from internnav.model.utils.step_progress import StepTracker
    weights = root/'progress/history.pt'
    fitted = json.loads((root/'progress/training.json').read_bytes())
    if fitted['methods']['history']['sha256'] != fingerprint(weights) or training != fitted['prior']:
        raise ValueError('Changed tracker training or distance model')
    tracker = StepTracker.load(weights)
    configs = {}
    for name in ARMS:
        config = dict(scenario, recovery=name, derived_from='direct', direct_sha256=original)
        if name in paths:
            key, path = paths[name]
            config.update({key: fingerprint(path), 'progress': fingerprint(progress_file)})
        if name == 'tracker':
            config.update(context_tagger=fingerprint(root/'context/context.pt'), step_tracker=fingerprint(weights),
                          progress=fingerprint(progress_file))
        configs[name] = config
    if inputs_only:
        print(label, len(base), len(identities), original)
        return {'direct': base}, None
    arms = {'direct': base}
    details = {}
    hashes = dict(direct=original)
    for name in ARMS:
        folder = root/'contact'/label/name
        comparison = read_arm(folder, skip=skip, limit=limit)
        if (base.keys() != comparison.keys() or set(folder.glob('*/*.json')) !=
                {folder/(uid+'.json') for uid in base}):
            raise ValueError('Missing or extra recovery episodes')
        details[name] = {}
        for uid, record in comparison.items():
            if record['config'] != configs[name]:
                raise ValueError('Controller, adapter or original rollout changed')
            detail = audit_branch(base[uid], record, name, training['distances'], tracker=tracker)
            if detail is not None:
                details[name][uid] = detail
        if details[name].keys() != identities:
            raise ValueError('Branch trigger membership changed')
        hashes[name] = signature(folder, comparison)
        arms[name] = comparison
    report = summarize(arms, references=refs)
    restart = summarize({name: arms[name] for name in ARMS}, references=refs)
    if 'elapsed_s' in report['arms']['direct']['micro']:
        raise ValueError('Timing is not measurable for shared prefixes')
    for name, arm in report['arms'].items():
        arm['config']['model'] = Path(arm['config']['model']).name
        if name == 'direct':
            continue
        triggered = list(details[name].values())
        arm['recovery'].update(
            changed=sum(v['changed'] for v in triggered), s2_change=sum(v['s2_change'] for v in triggered),
            retained=sum(v['source_success'] and v['success'] for v in triggered),
            failed_over=sum(v['source_success'] and not v['success'] for v in triggered))
    contrast = summarize({k: arms[k] for k in ('tagger', 'tracker')}, references=refs)
    cuts = {k: v['index'] for k, v in details['restart'].items()}
    report['after_contact'] = {a: after_contact(g, cuts) for a, g in arms.items()}
    if len({r['near_at_trigger'] for r in report['after_contact'].values()}) != 1:
        raise ValueError('Trigger positions disagree across arms')
    report.update(paired_vs_restart=restart['paired'], hashes=hashes, paired_vs_tagger=contrast['paired'],
                  tracker_check=compare_tracker(arms['tagger'], arms['tracker'], identities),
                  triggered=len(identities), triggered_base_success=sum(int(base[k]['stats']['success']) for k in identities))
    write_record(root/'contact'/label/'details.json', details)
    print('CONTACT', label, n, report['triggered'], {m: v['successes'] for m, v in report['arms'].items()})
    return arms, report


def score(root, archive, inputs_only):
    refs = CachedReference(ReferencePaths(archive/'raw/val_unseen.json.gz', archive/'reference/val_unseen'))
    routes = set()
    result = {}
    for label in GROUPS:
        arms, report = batch(root, archive, label, refs, inputs_only=inputs_only)
        selected = {(r['task']['scene'], r['task']['route']) for r in arms['direct'].values()}
        if selected & routes or len(selected) != len(arms['direct']):
            raise ValueError('Repeated recovery route')
        routes.update(selected)
        result[label] = report
    if not inputs_only:
        write_record(root/'contact/summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('root', 'archive'):
        parser.add_argument('--'+option, type=Path, required=True)
    parser.add_argument('--inputs-only', action='store_true')
    args = parser.parse_args()
    score(args.root, args.archive, args.inputs_only)
