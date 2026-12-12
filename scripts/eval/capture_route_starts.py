"""Render just the official initial camera for every distinct R2R-CE validation route."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from PIL import Image

from scripts.eval.interactive_vln import World, route_episodes


def sample_hash(uids):
    return hashlib.sha256(''.join(uid+'\n' for uid in sorted(uids)).encode()).hexdigest()


def group_starts(episodes):
    groups = defaultdict(lambda: defaultdict(list))
    uids = set()
    for task in episodes:
        if task.uid in uids or not task.route.isdecimal():
            raise ValueError('Expected distinct tasks with integer trajectory IDs')
        uids.add(task.uid)
        groups[task.scene][task.route].append(task)
    if not groups:
        raise ValueError('No tasks')
    for folder in groups.values():
        for tasks in folder.values():
            if len(tasks) != 3 or len({(t.start, t.yaw) for t in tasks}) != 1:
                raise ValueError('R2R evaluation requires three descriptions of the same start')
    return groups


def capture(episodes, root, sim_python, dest, *, world_factory=World):
    groups = group_starts(episodes)
    output = dest/'starts.jsonl'
    if output.exists():
        raise FileExistsError(output)
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for scene in sorted(groups):
        folder = dest/'frames'/scene
        folder.mkdir(parents=True, exist_ok=True)
        with world_factory(sim_python, root, scene) as world:
            for route, tasks in sorted(groups[scene].items()):
                task = tasks[0]
                state = world.sim.reset(task.start, task.yaw)
                if (math.dist(state['position'], task.start) > 1e-4 or
                        abs(math.remainder(state['yaw'] - task.yaw, math.tau)) > 1e-4):
                    raise ValueError('Camera start changed at reset')
                image = Image.fromarray(world.image(state))
                if image.mode != 'RGB' or image.size != (640, 480):
                    raise ValueError('Expected a 640 by 480 RGB camera')
                path = folder/f'{route}.png'
                image.save(path, compress_level=2)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                for t in sorted(tasks, key=lambda a: a.uid):
                    rows.append(dict(uid=t.uid, scene=scene, route=route, instruction=t.instruction,
                                     image=path.relative_to(dest).as_posix(), sha256=digest))
        print('SCENE', scene, len(groups[scene]), flush=True)
    body = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows)
    temp = output.with_suffix('.partial')
    temp.write_text(body, encoding='utf8', newline='\n')
    temp.replace(output)
    print('DONE', len(rows), sample_hash(r['uid'] for r in rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--sim-python', type=Path, default=Path('cache/sim/env/bin/python'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    capture(route_episodes(args.episodes), args.root, args.sim_python, args.output)
