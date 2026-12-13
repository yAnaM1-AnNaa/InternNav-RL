"""Create a self-contained private review of matched navigation and segmentation outcomes."""

import argparse
import base64
from collections import Counter
import json
import math
from pathlib import Path

from internnav.model.utils.instruction_spans import partition
from scripts.eval.analyze_stop_opportunities import examples
from scripts.eval.audit_outline_learning import add_predictions, assess, gold_panel
from scripts.eval.predict_start_outlines import digest
from scripts.eval.run_interactive import write_record
from scripts.eval.score_route_panel import MODES, load, load_run, panel_file

TEMPLATE = Path(__file__).with_name('navigation_viewer.html')
PROGRAM = Path(__file__).with_name('navigation_viewer.js')
ACTIONS = ('move_forward', 'turn_left', 'turn_right', 'done', 'blocked', 'timeout',
           'invalid_plan', 'repeated_plan', 'step_limit')


def checked(folder, field='values_sha256', *, file='values.json', header=None):
    reference = load(folder/'summary.json') if header is None else header
    if digest(folder/file) != reference[field]:
        raise ValueError(f'Checksum mismatch {folder/file}')
    rows = load(folder/file)
    result = {r['uid']: r for r in rows}
    if not rows or len(result) != len(rows):
        raise ValueError('Empty or duplicate rollouts')
    return result


def fragments(text, cuts):
    spans = [p['text'] for p in partition(text, cuts)]
    if ''.join(spans) != text:
        raise ValueError('Lost original content')
    return spans


def outlines(root, archive, clauses, tags):
    annotated, held, _ = gold_panel(root, archive, clauses)
    for tag in tags:
        add_predictions(root, archive, annotated, held, tag)
    audited = checked(root/'outline_audit')
    boundaries = checked(root/'partial/held/clean', 'values')
    result = {}
    for entry in annotated:
        uid = entry['uid']
        r, text = audited[uid], boundaries[uid]
        if (r['target'] != entry['target'] or text['reference'] != r['target']
                or r['image'] != entry['image'] or r['excluded'] != entry['excluded']):
            raise ValueError('Label identity changed')
        generated = []
        for key in ('reference', *tags):
            raw = entry['answers'][key]
            rec = r['scores'][key]
            if rec != assess(entry['goal'], raw, r['target']):
                raise ValueError('Predicted outline integrity mismatch')
            loss = r.get('nll', {}).get(key)
            if (loss is None) != bool(r['excluded']):
                raise ValueError('Wrong loss coverage')
            item = dict(text=raw, category=rec['outcome'], valid=bool(rec['valid']), ok=bool(rec['complete']))
            if loss:
                item.update(ce=loss['nll']/loss['tokens'], tokens=loss['tokens'],
                            separators=loss['separators'], sep=loss['delimiter_nll']/max(1, loss['separators']))
            generated.append(item)
        other = []
        for key in ('context', 'augment'):
            scores = text['scores'][key]
            other.append(dict(spans=fragments(entry['goal'], text['cuts'][key]), valid=bool(scores['valid']),
                              ok=bool(scores['complete']), ce=scores['mean_instruction_bce'], gaps=scores['gaps']))
        result[uid] = dict(text=entry['goal'], gold=fragments(entry['goal'], r['target']), reason=r['excluded'],
                           unshared=entry['strict'], outputs=generated+other)
    return result


def relative(task, position):
    """Plot lateral (right), forward, and vertical offset in the start frame."""
    x, y, z = [a-b for a, b in zip(position, task['start'], strict=True)]
    c, s = math.cos(task['yaw']), math.sin(task['yaw'])
    return [round(v, 4) for v in (x*c-z*s, -z*c-x*s, y)]


def reduced_path(row, folder=None):
    path, requests, photos = [], {}, {}
    for i, (position, distance) in enumerate(zip(row['positions'], row['distances'], strict=True)):
        action, hit, yaw = 'timeout', False, None
        point = relative(row['task'], position)
        if i < len(row['events']):
            event = row['events'][i]
            x, y, theta = event['pose']
            if abs(x-point[1]) > .0001 or abs(y+point[0]) > .0001:
                raise ValueError('Projection inconsistent with recorded odometry')
            yaw = round(math.degrees(theta), 2)
            hit, action = event.get('collided', False), event['action']
            q = event['info'].get('queries', [])
            if q:
                query, = q
                requests[str(i)] = [query['frames'], [query['reply'], *query.get('down_replies', [])]]
            if folder is not None and 'rgb' in event:
                frame = folder/row['uid']/event['rgb']
                if frame.name != f'{i:04d}.jpg' or frame.parent != folder/row['uid']:
                    raise ValueError('Unexpected photograph path')
                buf = frame.read_bytes()
                if not buf.startswith(b'\xff\xd8') or not buf.endswith(b'\xff\xd9'):
                    raise ValueError('Expected a complete JPEG')
                photos[str(i)] = base64.b64encode(buf).decode('ascii')
        path.append([*point, round(distance, 5), yaw, ACTIONS.index(action), int(hit), int(distance < 3.)])
    if folder is not None and '0' not in photos:
        raise ValueError('Missing first review photograph')
    if len(path) != len(row['events'])+int(row['stats']['status'] == 'timeout'):
        raise ValueError('Missing terminal observation')
    return path, requests, photos


def replay_checks(directory, key, hashes, policy, threshold):
    """Allow the selector to mark a stop only after matching the physical replay record."""
    folder = directory/(threshold+'replay_'+key)
    report = load(folder/'summary.json')
    if report['sha256'] != hashes or report['policy'] != policy:
        raise ValueError('Different policy or source for stop replay')
    return {k: checked(folder, 'values', file=k+'.json', header=report['arms'][k]) for k in MODES}


def stop_marker(gate, replay, method, log):
    trial, cut = gate['scores'][method], gate['cuts'][method]
    if (gate['uid'] != replay['uid'] or log['uid'] != gate['uid']
            or cut != replay['cut'] or replay['success'] != bool(trial['success'])
            or bool(trial['false_stop']) != (replay['status'] == 'done' and not replay['success'])
            or any(abs(replay[k]) > 1.e-5 for k in ('geodesic_error', 'position_error', 'metric_error'))):
        raise ValueError('Stop prediction and replay disagree')
    if cut is None:
        if replay['status'] != log['stats']['status'] or replay['success'] != log['stats']['success']:
            raise ValueError('Ungated outcome changed')
    elif (not 0 <= cut < len(log['events']) or replay['status'] != 'done'
          or (log['distances'][cut] < 3.) != replay['success']):
        raise ValueError('Stop location differs from trace')
    return dict(cut=cut, gated=bool(trial['success']), falseStop=bool(trial['false_stop']),
                stopReason=gate['first'] if method == 'joint' else ('history_gain' if cut is not None else 'neither'))


def merge(root, archive, clauses, through, tags):
    directory = root/'scores'
    key = f'held_{through}'
    base = directory/key
    nav = load(base/'summary.json')
    stats = nav['reports']['main']
    logs = root/'nav/held'
    source, _, hashes = load_run(logs, panel_file(root/'protocol/panels', 'held'),
                                 archive/'raw/val_unseen.json.gz', through=through)
    history, stop = directory/('history_'+key), directory/('stopping_'+key)
    early = directory/('early_stop_'+key)
    replay = load(directory/('replay_'+key)/'summary.json')
    details = load(stop/'summary.json')
    gates = load(early/'summary.json')
    if any(v != hashes for v in [nav['component_sha256']['held'], details['sha256']['held'],
                                  load(history/'summary.json')['sha256'], gates['sha256'], replay['sha256']]):
        raise ValueError('Analysis inputs do not match')
    results, histories, attempts = checked(base), checked(history), checked(stop)
    predicted = {k: checked(early, 'values', file=k+'.json', header=gates['reports'][k]) for k in MODES}
    if any(set(x) != set(results) for x in [*source.values(), *predicted.values(), histories, attempts]):
        raise ValueError('Incomplete joins')
    verified = replay_checks(directory, key, hashes, gates['policy'], '')
    combined = rerun = None
    if through == 3:
        joint = directory/('joint_'+key)
        extra = load(joint/'summary.json')
        if extra['sha256'] != hashes or extra['policy'] != gates['policy']:
            raise ValueError('Different joint stop controller')
        combined = {k: checked(joint, 'values', file=k+'.json', header=extra['reports'][k]) for k in MODES}
        rerun = replay_checks(directory, key, hashes, gates['policy'], 'joint_')
        if any(set(x) != set(results) for x in [*combined.values(), *rerun.values()]):
            raise ValueError('Unmatched joint predictions')
    if any(set(x) != set(results) for x in verified.values()):
        raise ValueError('Unmatched replay rows')
    splits = outlines(root, archive, clauses, tags)
    review = details['review']
    if examples(list(attempts.values())) != review or len(results) != 444*through:
        raise ValueError('Case review failed deterministic selection check')
    selected = {uid for item in review.values() for uid in item['examples']}
    rows = []
    for uid, scores in sorted(results.items()):
        log = source[MODES[0]][uid]
        task, text = log['task'], splits[uid]
        if text['text'] != task['instruction']:
            raise ValueError('Inconsistent instruction')
        pair = []
        for mode in MODES:
            raw = source[mode][uid]
            record = scores['scores'][mode]
            gate = predicted[mode][uid]
            marked = stop_marker(gate, verified[mode][uid], 'history_gain', raw)
            if combined is not None:
                joint_gate = combined[mode][uid]
                if joint_gate['cuts']['history_gain'] != marked['cut']:
                    raise ValueError('Individual stop changed under combination')
                marked['joint'] = stop_marker(joint_gate, rerun[mode][uid], 'joint', raw)
            path, requests, photos = reduced_path(raw, logs/mode if uid in selected else None)
            if raw['stats']['success'] != record['success'] or raw['stats']['status'] != record['status']:
                raise ValueError('Episode status mismatch')
            detail = attempts[uid]['details'][mode]
            pair.append(dict(ok=bool(record['success']), status=record['status'], s=round(record['spl'], 6),
                             n=round(record['ndtw'], 6), ne=round(record['ne_m'], 5), state=detail['outcome'],
                             path=path, q=requests, photos=photos, first=detail['first_entry'],
                             opportunity=detail['first_request'], **marked))
        rows.append(dict(uid=uid, scene=task['scene'], route=task['route'], part=log['part'], goal=relative(task, task['goal']),
                         first=histories[uid]['first'], photo=uid in selected, pair=pair,
                         category=''.join(str(int(v['ok'])) for v in pair), **text))
    if Counter(r['category'] for r in rows) != Counter({k: v['count'] for k, v in review.items()}):
        raise ValueError('Contingency table does not match cases')
    for i, mode in enumerate(MODES):
        if (stats['arms'][mode]['successes'] != sum(r['pair'][i]['ok'] for r in rows)
                or replay['arms'][mode]['successes'] != sum(r['pair'][i]['gated'] for r in rows)):
            raise ValueError('Aggregate success does not match logs')
    contrast = stats['paired'][MODES[1]]
    return dict(through=through, joint=combined is not None, review=review, rows=rows,
                scenes=stats['scenes'], routes=stats['routes'],
                tags=['reference', *tags, 'context', 'augment'], delta=contrast['difference']['success'],
                ci=contrast['ci95']['success'], checksums=hashes)


def render(data, out):
    template, script = TEMPLATE.read_text(encoding='utf8'), PROGRAM.read_text(encoding='utf8')
    if template.count('__DATA__') != 1 or template.count('__PROGRAM__') != 1 or '</script' in script.lower():
        raise ValueError('Invalid viewer template')
    encoded = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(',', ':'))
    encoded = encoded.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace('__PROGRAM__', script).replace('__DATA__', encoded), encoding='utf8')
    meta = dict(sha256=digest(out), template=digest(TEMPLATE), script=digest(PROGRAM), bytes=out.stat().st_size,
                through=data['through'], n=len(data['rows']), tags=data['tags'], checksums=data['checksums'],
                images=sum(len(m['photos']) for r in data['rows'] for m in r['pair']))
    write_record(out.with_suffix('.json'), meta)
    print('VIEWER', meta['through'], meta['n'], meta['images'], meta['bytes'], meta['sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'archive', 'clauses', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--through', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--tags', nargs='+', default=['seed42_e2'])
    args = parser.parse_args()
    if (args.tags[0] != 'seed42_e2' or len(set(args.tags)) != len(args.tags)
            or any(not t.replace('_', '').isalnum() for t in args.tags)):
        parser.error('Expected distinct tags beginning with the primary comparison')
    render(merge(args.root, args.archive, args.clauses, args.through, args.tags), args.output)
