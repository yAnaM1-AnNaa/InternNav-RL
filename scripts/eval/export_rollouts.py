"""Export a local review file with paired trajectories, decisions and sampled camera images."""
import argparse
import base64
import json
from pathlib import Path

from scripts.eval.summarize_interactive import read_arm, summarize


def serialize(record, directory, *, images):
    events = []
    for e in record['events']:
        info = e['info']
        queries = []
        for q in info.get('queries', []):
            answers = [q['reply'], *q.get('down_replies', [q['down_reply']] if 'down_reply' in q else [])]
            queries.append(dict(instruction=q['instruction'], replies=[a.strip() for a in answers],
                                frames=q.get('frames', []), ms=round(q['ms']), dit='dit_ms' in q))
        step = dict(action=e['action'], blocked=e.get('collided', False), pose=e['pose'],
                    plans=[p['answer'] for p in info.get('plans', [])], queries=queries,
                    feedback=info.get('feedback', ''), local_stop=any(
                        a['outcome'] == 'stop' for a in info.get('ends', [])),
                    tracking=[c['source'] for c in info.get('continuations', [])],
                    check=info.get('verify_route', False), heading=info.get('turn_remaining_deg'),
                    outline=info.get('outline', []))
        if info.get('recovery_turn'):
            step['turn'] = True
        if 'recovery' in info:
            step['recovery'] = info['recovery']
            step['invalid_outline'] = bool(info.get('outline_error'))
        if images and 'rgb' in e:
            name = e['rgb']
            if name != f"{e['index']:04d}.jpg":
                raise ValueError('Invalid frame name')
            path = directory / record['uid'] / name
            if path.is_file():
                body = path.read_bytes()
                if len(body) > 200000 or not body.startswith(b'\xff\xd8'):
                    raise ValueError('Expected small JPEG images')
                step['jpeg'] = base64.b64encode(body).decode('ascii')
        events.append(step)
    status = dict(record['stats'], timeout_done=events[-1]['action'] == 'done' and
                  events[-1]['feedback'] == 'step_timeout' and not events[-1]['local_stop'])
    return dict(status=status, points=[[x, z] for x, _, z in record['positions']],
                distances=record['distances'], events=events, yaw=record['task']['yaw'])


def _share_unchanged_frames(records, previews):
    """Reference the original frames only when a recovery trial copied the entire rollout."""
    sources = [i for i, row in enumerate(records) if row['arm'] == 'direct']
    if len(sources) != 1:
        return
    original, = sources
    base = records[original]
    events = [{k: v for k, v in e.items() if k != 'rgb'} for e in base['events']]
    for row, target in zip(records, previews, strict=True):
        if row.get('intervened') is not False or row['config'].get('derived_from') != 'direct':
            continue
        if row['events'] != events or row['positions'] != base['positions'] or row['task'] != base['task']:
            raise ValueError('Cannot reuse images from a different trajectory')
        target['shared_frames'] = original


def render(folders, dest, *, images=True, skip=0, limit=None):
    arms = {name: read_arm(path, skip=skip, limit=limit) for name, path in folders.items()}
    report = summarize(arms)
    base = arms[report['reference']]
    routes = []
    for uid in sorted(base, key=lambda k: (base[k]['task']['scene'], base[k]['rank'])):
        task = base[uid]['task']
        recs = [serialize(arm[uid], folders[name], images=images) for name, arm in arms.items()]
        if images:
            _share_unchanged_frames([arm[uid] for arm in arms.values()], recs)
        x, _, z = task['goal']
        routes.append(dict(id=uid, instruction=task['instruction'], goal=[x, z], radius=task['radius'],
                           rank=base[uid]['rank'], records=recs))
    values = [dict(name=name, success=arm['macro']['success'], spl=arm['macro']['spl'],
                   reached=arm['macro']['oracle_success'], correct=arm['successes'])
              for name, arm in report['arms'].items()]
    payload = json.dumps(dict(scenes=report['scenes'], arms=values, routes=routes), ensure_ascii=False,
                         allow_nan=False, separators=(',', ':'))
    # Prevent injected instruction text from closing the inline JSON script element.
    payload = payload.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
    page = Path(__file__).with_name('rollout_review.html').read_text(encoding='utf8')
    if page.count('__VLN_DATA__') != 1:
        raise ValueError('Expected one dataset slot')
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(page.replace('__VLN_DATA__', payload), encoding='utf8')
    print(len(routes), 'routes,', len(arms), 'policies,', dest.stat().st_size, 'bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arms', nargs='+', help='alias=folder, reference arm first')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--no-images', action='store_true')
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    folders = {}
    for argument in args.arms:
        label, _, path = argument.partition('=')
        if not label or not path or label in folders:
            parser.error('Specify distinct names as alias=folder')
        folders[label] = Path(path)
    render(folders, args.output, images=not args.no_images, skip=args.skip, limit=args.limit)
