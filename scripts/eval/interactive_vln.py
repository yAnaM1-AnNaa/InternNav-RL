"""Fixed tasks, causal observations and post-episode scoring for Habitat-Sim and Habitat-GS.

The simulator and reference coordinates belong to the evaluator. A policy sees
only text, a camera, relative odometry and feedback from its previous command.
"""
import gzip
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from scripts.eval.hab_bridge import HabitatBridge


@dataclass(frozen=True)
class Episode:
    scene: str
    key: str
    start: tuple
    yaw: float
    goal: tuple
    instruction: str
    radius: float
    guide: str = ''
    other_goal: tuple | None = None
    pair: str = ''
    route: str = ''

    def __post_init__(self):
        if not re.fullmatch(r'[\w-]+', self.scene) or not re.fullmatch(r'[\w-]+', self.key):
            raise ValueError('Invalid scene or episode key')
        for point in (self.start, self.goal, self.other_goal):
            if point is not None and (len(point) != 3 or not all(map(math.isfinite, point))):
                raise ValueError('Expected a 3D position')
        if not math.isfinite(self.yaw) or not 0 < self.radius < math.inf:
            raise ValueError('Invalid yaw or radius')
        if not self.instruction.strip() or '<|' in self.instruction:
            raise ValueError('Invalid instruction')

    @property
    def uid(self):
        return f'{self.scene}/{self.key}'

    @property
    def rank(self):
        return hashlib.sha256(f'v1/{self.uid}'.encode()).hexdigest()

    def seed(self, base):
        text = f'{base}/{self.pair or self.uid}'
        return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def landmarks(path):
    tasks = json.loads(Path(path).read_bytes())
    seen = set()
    for item in tasks:
        pair = item['pair']
        targets = item['targets']
        if len(targets) != 2 or pair in seen or targets[0]['instruction'] == targets[1]['instruction']:
            raise ValueError('Each unique pair needs two distinct instructions')
        seen.add(pair)
        for i, target in enumerate(targets):
            yield Episode(
                item['scene'], f'{pair}-{i}', tuple(item['start']), math.radians(item['yaw_deg']),
                tuple(target['position']), target['instruction'], item['radius'], target['guide'],
                tuple(targets[1-i]['position']), pair,
            )


def route_episodes(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        data = json.load(stream)
    seen = set()
    for row in data['episodes']:
        scene = Path(row['scene_id']).parent.name
        x, y, z, w = row['start_rotation']
        if abs(x) + abs(z) > 1e-5 or abs(y*y + w*w - 1) > 1e-4:
            raise ValueError('Expected upright agent and unit xyzw rotation')
        if len(row['goals']) != 1:
            raise ValueError('Expected one navigation goal')
        task = Episode(
            scene, str(row['episode_id']), tuple(row['start_position']), 2 * math.atan2(y, w),
            tuple(row['goals'][0]['position']), row['instruction']['instruction_text'].strip(), 3.,
            route=str(row['trajectory_id']),
        )
        if task.uid in seen:
            raise ValueError(f'Duplicate ID {task.uid}')
        seen.add(task.uid)
        yield task


def select_tasks(sim, tasks, *, keep_near=False, limit=None, unique_routes=False,
                 after_rank=0, min_start_m=0.):
    """Fix the eligible set before running any arm, keeping e.g. IDs 0 in different scenes."""
    if after_rank < 0 or not 0 <= min_start_m < math.inf:
        raise ValueError('Invalid holdout boundary or distance threshold')
    if unique_routes:
        by_route = {}
        for task in sorted(tasks, key=lambda t: int(t.key)):
            by_route.setdefault((task.scene, task.route), task)
        tasks = by_route.values()
    selected = []
    eligible = 0
    for task in sorted(tasks, key=lambda t: t.rank):
        distance = sim.geodesic(task.start, task.goal)
        if not math.isfinite(distance):
            raise ValueError(f'Unreachable task {task.uid}')
        if task.other_goal is not None:
            gap = sim.geodesic(task.goal, task.other_goal)
            if distance < task.radius or not math.isfinite(gap) or gap < 2 * task.radius:
                raise ValueError(f'Ill-posed paired task {task.uid}')
        if distance >= task.radius or keep_near:
            # Exclude both earlier batches before applying the long-distance criterion.
            eligible += 1
            if eligible > after_rank and distance >= min_start_m:
                selected.append(task)
        elif unique_routes:
            raise ValueError(f'Unexpected initial success in R2R {task.uid}')
    return selected[:limit]


class World:
    """Y-up simulation with a level camera. Looking down is an extra view, never a teleport."""
    def __init__(self, python, root, scene, *, gaussian=False, graphics=True, height=1.25, device='cuda:0'):
        self.height = height
        self.renderer = None
        glb = None
        if gaussian and graphics:
            from scripts.eval.gs_camera import GaussianRenderer
            self.renderer = GaussianRenderer(root / f'{scene}.gs.ply', render_depth=False, device=device)
        elif graphics:
            glb = root / f'{scene}.glb'
        self.sim = HabitatBridge(python, root / f'{scene}.navmesh', glb, width=640, height=480,
                                 hfov=79, sensor_height=height, gpu_device_id=int(device.split(':')[-1]))

    def image(self, state):
        if self.renderer is None:
            return self.sim.observe()['rgb']
        q = state['rotation']
        half = state['pitch'] / 2
        # Agent yaw times local camera pitch, both in Habitat's Y-up basis.
        a, b = math.cos(half), math.sin(half)
        rotation = (q[3] * b, q[1] * a, -q[1] * b, q[3] * a)
        position = np.asarray(state['position']) + [0., self.height, 0.]
        return self.renderer.render(position, rotation)[0]

    def down_view(self, level=1):
        if type(level) is not int or not 1 <= level <= 3:
            raise ValueError('Expected a 30, 60 or 90 degree downward view')
        applied = 0
        try:
            for _ in range(2*level):
                state = self.sim.step('look_down')
                applied += 1
            return self.image(state)
        finally:
            for _ in range(applied):
                self.sim.step('look_up')

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.sim.close()
        self.renderer = None


def relative_pose(initial, current):
    x, _, z = np.subtract(current['position'], initial['position'])
    c, s = math.cos(initial['yaw']), math.sin(initial['yaw'])
    return -z*c - x*s, z*s - x*c, math.remainder(current['yaw'] - initial['yaw'], math.tau)


@dataclass(frozen=True)
class Observation:
    rgb: np.ndarray | None
    pose: tuple
    index: int
    collided: bool
    distance: float


MOVES = ('move_forward', 'turn_left', 'turn_right')


def score(distances, traveled, status, radius):
    """STOP is mandatory. An oracle hit counts a transient visit even on timeout."""
    if not distances or not all(0 <= d < math.inf for d in distances) or not 0 <= traveled < math.inf:
        raise ValueError('Scoring needs a complete reachable path')
    start, end = distances[0], distances[-1]
    declared = status == 'done'
    success = declared and end < radius
    efficiency = start / max(start, traveled) if max(start, traveled) else 1.
    return dict(initial_m=start, ne_m=end, progress_m=start-end, closest_m=min(distances),
                path_m=traveled, success=success, spl=float(success) * efficiency,
                strict_1m=declared and end < 1., oracle_success=min(distances) < radius,
                false_stop=declared and not success, missed_stop=min(distances) < radius and not success)


def run_episode(world, task, policy, *, seed, budget, human=False, capture=None):
    """Execute primitive commands and only then query the evaluator's distance function."""
    if budget < 1:
        raise ValueError('Positive action budget required')
    sim = world.sim
    initial = state = sim.reset(task.start, task.yaw)
    policy.reset(task.instruction, task.seed(seed), guide=task.guide if human else '')
    positions = [initial['position']]
    events = []
    traveled = 0.
    for i in range(budget):
        rgb = world.image(state) if policy.needs_rgb else None
        obs = Observation(rgb, relative_pose(initial, state), i, state.get('collided', False),
                          state.get('distance', 0.))
        action, info = policy.act(obs, world.down_view)
        item = dict(index=i, pose=obs.pose, action=action, info=info)
        events.append(item)
        if capture is not None:
            capture(obs, item)
        if action not in MOVES:
            if action not in ('done', 'blocked', 'invalid_plan', 'repeated_plan', 'step_limit'):
                raise ValueError(f'Unrecognized action {action!r}')
            status = action
            break
        state = sim.step(action)
        traveled += state['distance']
        positions.append(state['position'])
        item.update(collided=state['collided'], moved_m=state['distance'])
        if state.get('off_mesh'):
            item['off_mesh'] = True
    else:
        status = 'timeout'
    distances = [sim.geodesic(p, task.goal) for p in positions]
    result = score(distances, traveled, status, task.radius)
    result.update(status=status, moves=len(positions)-1, blocked_moves=sum(e.get('collided', False) for e in events),
                  forward_moves=sum(e['action'] == 'move_forward' for e in events))
    if task.other_goal is not None:
        result['swapped_success'] = status == 'done' and sim.geodesic(positions[-1], task.other_goal) < task.radius
    return dict(task=asdict(task), uid=task.uid, seed=task.seed(seed), stats=result, events=events,
                positions=positions, distances=distances)
