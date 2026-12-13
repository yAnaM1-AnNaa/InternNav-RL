import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.eval.habitat_lab_bridge import LabLimit, image, proprioception
from scripts.eval.interactive_vln import Episode
from scripts.eval.run_lab_panel import NATIVE, TrackingPolicy, rollout, verify_catalog, verify_measures
from scripts.eval.summarize_interactive import check


class FakeLab:
    """An auditable straight corridor. Only the evaluator can read the trace."""

    def __init__(self, start=3.2):
        self.start = start

    def sense(self):
        return dict(rgb=np.zeros((2, 3, 3), dtype=np.uint8), pose=(self.meters, 0., 0.),
                    distance=.25, collided=False, over=False)

    def reset(self, uid):
        self.uid = uid
        self.meters = 0.
        self.history = [0.]
        self.stopped = False
        self.cameras = 0
        return self.sense()

    def step(self, action):
        if action == 'stop':
            self.stopped = True
            return
        assert action == 'move_forward'
        self.meters += .25
        self.history.append(self.meters)
        return self.sense()

    def down_view(self, level):
        self.cameras += 4*level
        return self.sense()['rgb']

    def trace(self):
        ne = self.start-self.meters
        success = float(self.stopped and ne < 3.)
        return dict(uid=self.uid, positions=[[0., 0., -x] for x in self.history],
                    distances=[self.start-x for x in self.history],
                    native=dict(stopped=self.stopped, over=self.stopped or self.cameras == 4999,
                                steps=len(self.history)-1+int(self.stopped), camera=self.cameras,
                                success=success, spl=success, distance_to_goal=ne))


class Policy:
    def __init__(self, actions):
        self.actions = iter(actions)

    def reset(self, goal, seed):
        assert goal == 'Go straight.'

    def act(self, obs, down):
        assert set(vars(obs)) == {'rgb', 'pose', 'index', 'collided', 'distance'}
        down(1)
        return next(self.actions), {}


def episode(distance):
    return Episode('s', '2', (0., 0., 0.), 0., (0., 0., -distance), 'Go straight.', 3., route='a')


@pytest.mark.parametrize('distance,actions,success', [
    (3.2, ['move_forward', 'done'], True), (3.25, ['move_forward', 'done'], False),
    (3.2, ['move_forward', 'move_forward'], False), (3.2, ['move_forward', 'invalid_plan'], False),
    (3.2, ['blocked'], False), (3.2, ['done'], False),
])
def test_native_uses_explicit_stop_and_native_scores(distance, actions, success):
    row = rollout(FakeLab(distance), episode(distance), Policy(actions), budget=len(actions))
    assert row['stats']['success'] == success
    assert row['native']['camera'] == 4*len(actions)
    assert row['native']['stopped'] == ('done' in actions)
    row.update(config=dict(seed=42, budget=len(actions)), elapsed_s=0.)
    check(row)
    row['native']['spl'] = 1.-float(success)
    with pytest.raises(ValueError, match='SPL'):
        verify_measures(row)


def test_native_max_steps_is_a_failure_even_inside_success_radius():
    lab = FakeLab()

    def act(obs, down):
        if obs.index == 0:
            return 'move_forward', {}
        lab.cameras = 4999
        raise LabLimit()

    actor = Policy([])
    actor.act = act
    row = rollout(lab, episode(3.2), actor, budget=500)
    row.update(config=dict(seed=42, budget=500, protocol=2), elapsed_s=0.)
    check(row)
    assert row['stats']['missed_stop'] and row['stats']['status'] == 'timeout'
    row['native']['camera'] -= 1
    with pytest.raises(ValueError, match='Premature'):
        check(row)


def test_data_identity_and_sensor_conventions(tmp_path):
    task = episode(3.2)
    scene = tmp_path/'mp3d/s'
    scene.mkdir(parents=True)
    for suffix in ['.glb', '.navmesh']:
        p = tmp_path/('s'+suffix)
        p.touch()
        (scene/p.name).symlink_to(p)
    entry = dict(uid=task.uid, instruction=task.instruction, start=list(task.start), rotation=[0., 0., 0., 1.],
                 goal=list(task.goal), route=task.route)
    table = dict(configuration=copy.deepcopy(NATIVE), episodes=[entry])
    verify_catalog(table, [task], tmp_path, tmp_path)
    with pytest.raises(ValueError):
        verify_catalog(dict(table, episodes=[]), [task], tmp_path, tmp_path)
    table['configuration']['sliding'] = False
    with pytest.raises(ValueError):
        verify_catalog(table, [task], tmp_path, tmp_path)
    assert proprioception(dict(gps=[.5, .3], compass=[-1.])) == (.5, -.3, -1.)
    with pytest.raises(ValueError):
        proprioception(dict(gps=[math.inf, 0.], compass=[0.]))
    with pytest.raises(ValueError):
        image(dict(rgb=np.zeros((3, 480, 640), dtype=np.uint8)))


def test_tracking_policy_only_converts_an_explicit_stop():
    nav = SimpleNamespace(agent=SimpleNamespace(num_history=8), reset=lambda seed: None, move=lambda *x: 'stop')
    policy = TrackingPolicy(nav)
    policy.reset('Go straight.', 42)
    assert nav.agent._visual_history.bounded_limit == 8
    assert policy.act(None, None) == ('done', {})
    policy.nav.move = lambda *x: 'move_forward'
    assert policy.act(None, None) == ('move_forward', {})
