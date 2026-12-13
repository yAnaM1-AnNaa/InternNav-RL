"""Render actual direct-policy trajectories into the thumbnail inputs used by landmark memory."""
import argparse
import base64
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image

from scripts.eval.history_audit import inspect_history
from scripts.eval.interactive_vln import Episode, World, run_episode
from scripts.eval.probe_memory_age import new_bank
from scripts.eval.replay_early_stop import movement_difference
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_route_panel import MODES, load_run, panel_file

FORMAT = 'retrieval-rgb-v1'
FRAME = (6, 8, 3)


def rgb(frame, down=False):
    image = Image.fromarray(frame).convert('RGB')
    if not down:
        image = image.resize((384, 384))
    thumb = image.resize((8, 6), Image.Resampling.BILINEAR)
    return thumb.tobytes()


def jpeg(frame):
    output = io.BytesIO()
    Image.fromarray(frame).resize((288, 216)).save(output, format='JPEG', quality=80)
    return hashlib.sha256(output.getvalue()).hexdigest()


def image_map(row, folder):
    digest = {}
    for event in row['events']:
        i = event['index']
        required = i % 12 == 0 or event['action'] in ('done', 'blocked') or 'plans' in event['info']
        if ((event.get('rgb') is not None) != required or
                (required and event['rgb'] != f'{i:04d}.jpg')):
            raise ValueError('Missing or inconsistent image schedule')
        if required:
            digest[i] = fingerprint(folder/event['rgb'])
    return digest


class RenderTape:
    needs_rgb = True

    def __init__(self, row, jpg):
        self.row = row
        self.expected = jpg
        self.seen = set()
        self.position = 0
        self.thumbnail = bytearray()
        self.tilted = 0
        self.worst_pose = 0.

    def reset(self, text, seed, *, guide=''):
        if (self.position or self.row['seed'] != seed or text != self.row['task']['instruction'] or guide):
            raise ValueError('Unexpected instruction, seed or task type')

    def act(self, obs, down_view):
        i = self.position
        event = self.row['events'][i]
        if i != obs.index or i != event['index']:
            raise ValueError('Unexpected decision count')
        error = float(np.max(np.abs(np.array(obs.pose)-event['pose'])))
        if not np.isfinite(error) or error > 1.e-6:
            raise ValueError(f'Pose at {i} differs by {error}')
        self.worst_pose = max(error, self.worst_pose)
        if i in self.expected:
            if jpeg(obs.rgb) != self.expected[i]:
                raise ValueError(f'Changed saved RGB at {self.row["uid"]}/{i}')
            self.seen.add(i)
        self.thumbnail.extend(rgb(obs.rgb))
        for q in event['info'].get('queries', []):
            for level in range(1, len(q.get('down_replies', []))+1):
                self.thumbnail.extend(rgb(down_view(level), down=True))
                self.tilted += 1
        self.position += 1
        return event['action'], {}


def render(world, row, images):
    tape = RenderTape(row, images)
    actual = run_episode(world, Episode(**row['task']), tape, seed=row['config']['seed'], budget=120)
    if (actual['uid'] != row['uid'] or tape.position != len(row['events']) or
            tape.seen != set(images) or actual['stats']['status'] != row['stats']['status']):
        raise ValueError('Incomplete or otherwise different trajectory')
    for e, other in zip(row['events'], actual['events'], strict=True):
        if any(e.get(k) != other.get(k) for k in ('action', 'collided', 'off_mesh')):
            raise ValueError('Contact, mesh or primitive action changed')
    errors = dict(position=movement_difference(row['positions'], actual['positions']),
                  geodesic=movement_difference(row['distances'], actual['distances']), pose=tape.worst_pose)
    if not all(np.isfinite(v) and v <= 1.e-6 for v in errors.values()):
        raise ValueError(f'Movement is not reproducible: {errors}')
    return dict(frames=tape.position, tilted=tape.tilted, jpeg=len(images), errors=errors,
                sha256=hashlib.sha256(tape.thumbnail).hexdigest(),
                thumbnails=base64.b64encode(tape.thumbnail).decode('ascii'))


def unpack(data):
    raw = base64.b64decode(data['thumbnails'], validate=True)
    if hashlib.sha256(raw).hexdigest() != data['sha256']:
        raise ValueError('Changed thumbnail bytes')
    return np.frombuffer(raw, dtype=np.uint8).reshape(data['frames']+data['tilted'], *FRAME)


def selections(row, data, names):
    """Yield each ordinary query before reading its outcome. Only the first waypoint can set the pin."""
    if row['arm'] not in names or len(set(names)) != len(names):
        raise ValueError('Include the original sampler exactly once')
    checks = {q['index']: q for q in inspect_history(row, 5, bounded=row['arm'] == 'bounded')}
    banks = {name: new_bank(name) for name in names}
    frames = unpack(data)
    captures, normal = {}, []
    if data['frames'] != len(row['events']):
        raise ValueError('Wrong number of ordinary observations')
    for i, event in enumerate(row['events']):
        current = len(captures)
        captures[current] = (i, False)
        image = Image.fromarray(frames[current])
        samples = {m: b.capture(image, pose=event['pose']) for m, b in banks.items()}
        if i in checks:
            q = event['info']['queries'][0]
            check = checks[i]
            selected = {}
            for m, bank in banks.items():
                pin = None if bank.anchor is None else bank.anchor.frame_id
                if pin != check['anchor'] or current != check['current'] or samples[m].frame_id != current:
                    raise ValueError('Inconsistent anchor, capture or decision count')
                ids = [f.frame_id for f in bank.select(samples[m], 5)]
                if (ids != sorted(set(ids)) or any(k >= current or (captures[k][1] and k != pin) for k in ids)
                        or (pin is not None and pin not in ids) or len(ids) > 5):
                    raise ValueError('Invalid retrieval')
                selected[m] = ids
            if selected[row['arm']] != check['frames']:
                raise ValueError(f'Rendered retrieval differs at {row["uid"]}/{i}: '
                                 f'{selected[row["arm"]]} vs {check["frames"]}')
            yield i, selected, captures, normal, check['anchor']
            for level, text in enumerate([q['reply'], *q.get('down_replies', [])]):
                if level:
                    idx = len(captures)
                    captures[idx] = (i, True)
                    image = Image.fromarray(frames[idx])
                    samples = {m: b.capture(image, look_down=True, pose=event['pose'])
                               for m, b in banks.items()}
                if re.fullmatch(r'\d+\s+\d+', text):
                    for m, b in banks.items():
                        b.set_anchor(samples[m])
        normal.append(current)
    if len(captures) != len(frames):
        raise ValueError('Count of tilted frames differs')


def source_meta(row, folder):
    images = image_map(row, folder/row['uid'])
    path = folder/(row['uid']+'.json')
    if json.loads(path.read_bytes()) != row:
        raise ValueError('Episode changed during rendering')
    return dict(format=FORMAT, source=fingerprint(path), images={str(k): v for k, v in images.items()}), images


def collect(args):
    root, panel = args.root, args.panel
    original = root/'nav'/panel
    arms, runtime, hashes = load_run(original, panel_file(root/'protocol/panels', panel),
                                    args.archive/'raw/val_unseen.json.gz', through=args.through)
    work = root/'memory_tape'/panel
    grouped = defaultdict(list)
    for m in MODES:
        for row in arms[m].values():
            grouped[row['task']['scene']].append((m, row))
    totals = {m: Counter() for m in MODES}
    values = []
    start = time.monotonic()
    for scene, tasks in sorted(grouped.items()):
        for kind, suffix in [('scenes', '.glb'), ('navmeshes', '.navmesh')]:
            f = args.maps/(scene+suffix)
            if fingerprint(f) != runtime[kind][f.name]:
                raise ValueError('Different map file')
        with World(args.sim_python, args.maps, scene, graphics=True) as world:
            for mode, row in tasks:
                meta, images = source_meta(row, original/mode)
                f = work/mode/(row['uid']+'.json')
                if f.is_file():
                    blob = json.loads(f.read_bytes())
                    if blob['identity'] != meta:
                        raise ValueError('Changed source for cached replay')
                    data = blob['data']
                else:
                    data = render(world, row, images)
                requests = sum(1 for _ in selections(row, data, [mode]))
                if not f.is_file():
                    write_once(f, dict(identity=meta, data=data))
                counts = dict(frames=data['frames'], tilted=data['tilted'], jpeg=data['jpeg'],
                              requests=requests, episodes=1)
                totals[mode].update(counts)
                values.append(dict(uid=row['uid'], mode=mode, sha256=fingerprint(f), errors=data['errors'], **counts))
                if len(values) % 25 == 0 or len(values) <= 2:
                    print('VERIFIED', len(values), 2*len(arms[mode]), round(time.monotonic()-start, 2), flush=True)
        print('SCENE', scene, len(tasks))
    out = root/'scores'/f'render_{panel}_{args.through}'
    write_record(out/'values.json', values)
    summary = dict(through=args.through, panel=panel, totals=totals, sha256=hashes,
                   worst={k: max(r['errors'][k] for r in values) for k in ('position', 'geodesic', 'pose')},
                   values=fingerprint(out/'values.json'))
    write_record(out/'summary.json', summary)
    print('DONE', totals, summary['worst'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--panel', choices=['pilot', 'held'], required=True)
    parser.add_argument('--through', choices=(1, 2, 3), type=int, required=True)
    parser.add_argument('--maps', type=Path, required=True)
    parser.add_argument('--sim-python', type=Path, required=True)
    collect(parser.parse_args())
