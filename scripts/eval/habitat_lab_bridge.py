"""Habitat-Lab v0.3.3 adapter. Keep the native task and its metrics in the Python 3.9 worker."""

import hashlib
import math
import os
from pathlib import Path
import sys

import numpy as np

from scripts.eval.hab_bridge import _WorkerPipe, _serve


class LabLimit(Exception):
    """The native environment terminated before an agent STOP."""


class LabBridge(_WorkerPipe):
    """The policy receives level RGB, relative odometry and contact information only."""

    def __init__(self, python, library, episodes, scenes, *, sliding=True):
        source = Path(__file__).resolve().parents[2]
        paths = os.pathsep.join([str(source), str(Path(library).resolve())])
        command = [str(python), '-u', '-m', 'scripts.eval.habitat_lab_bridge', '--worker']
        env = dict(os.environ, PYTHONPATH=paths, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
        super().__init__(command, (str(Path(episodes).resolve()), str(Path(scenes).resolve()), sliding), env=env)

    def catalog(self):
        return self._call('catalog')

    def reset(self, uid):
        return self._call('reset', uid)

    def step(self, action):
        return self._call('step', action)

    def down_view(self, level=1):
        rgb = self._call('down_view', level)
        if rgb is None:
            raise LabLimit()
        return rgb

    def trace(self):
        return self._call('trace')


def build_dataset(episodes, scenes, *, sliding=True):
    import habitat
    from habitat.config import read_write
    from habitat.config.default_structured_configs import (
        CompassSensorConfig, GPSSensorConfig, LookDownActionConfig, LookUpActionConfig,
    )

    if habitat.__version__ != '0.3.3':
        raise ValueError('Use the registered Habitat-Lab release')
    cfg = habitat.get_config('benchmark/nav/vln_r2r.yaml').habitat
    with read_write(cfg):
        cfg.dataset.scenes_dir = str(Path(scenes).resolve())
        cfg.dataset.data_path = str(Path(episodes).resolve())
        cfg.dataset.split = 'val_unseen'
        cfg.environment.max_episode_steps = 5000
        cfg.environment.iterator_options.shuffle = False
        sim = cfg.simulator
        sim.forward_step_size = .25
        sim.turn_angle = 15
        sim.habitat_sim_v0.allow_sliding = sliding
        sim.habitat_sim_v0.gpu_device_id = 0
        sensors = sim.agents.main_agent.sim_sensors
        for sensor in (sensors.rgb_sensor, sensors.depth_sensor):
            sensor.width, sensor.height, sensor.hfov = 640, 480, 79
            sensor.position = [0., 1.25, 0.]
        sensors.depth_sensor.min_depth = 0.
        sensors.depth_sensor.max_depth = 10.
        cfg.task.measurements.success.success_distance = 3.
        cfg.task.measurements.distance_to_goal.distance_to = 'POINT'
        cfg.task.actions.look_down = LookDownActionConfig(tilt_angle=15)
        cfg.task.actions.look_up = LookUpActionConfig(tilt_angle=15)
        cfg.task.lab_sensors.gps_sensor = GPSSensorConfig()
        cfg.task.lab_sensors.compass_sensor = CompassSensorConfig()
    dataset = habitat.make_dataset(cfg.dataset.type, config=cfg.dataset)
    return cfg, dataset


def key(episode):
    return Path(episode.scene_id).parent.name+'/'+str(episode.episode_id)


def describe_episode(e):
    if len(e.goals) != 1:
        raise ValueError('Expected a single R2R goal')
    return dict(uid=key(e), route=str(e.trajectory_id), instruction=e.instruction.instruction_text.strip(),
                start=list(e.start_position), rotation=list(e.start_rotation), goal=list(e.goals[0].position))


def image(observation):
    frame = observation['rgb']
    if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
        raise ValueError('Wrong RGB sensor type or dimensions')
    return np.ascontiguousarray(frame).copy()


def proprioception(observation):
    # GPS gives forward and right relative to the starting frame. The policy uses forward and left.
    forward, right = observation['gps']
    yaw = float(np.asarray(observation['compass']).item())
    result = float(forward), -float(right), yaw
    if not all(math.isfinite(x) for x in result):
        raise ValueError('Invalid GPS or compass')
    return result


class LabWorker:
    def __init__(self, episodes, scenes, sliding):
        self.cfg, self.dataset = build_dataset(episodes, scenes, sliding=sliding)
        self.entries = {key(e): e for e in self.dataset.episodes}
        if not self.entries or len(self.entries) != len(self.dataset.episodes):
            raise ValueError('Unexpected repeated or empty episode list')
        self.env = None
        self.scene = None

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
            self.scene = None

    def catalog(self):
        import habitat
        import habitat_sim

        cfg = self.cfg
        rgb = cfg.simulator.agents.main_agent.sim_sensors.rgb_sensor
        description = dict(lab=habitat.__version__, simulator=getattr(habitat_sim, '__version__', None),
                           sliding=cfg.simulator.habitat_sim_v0.allow_sliding, shape=[rgb.height, rgb.width],
                           hfov=rgb.hfov, height=rgb.position[1], forward=cfg.simulator.forward_step_size,
                           turn=cfg.simulator.turn_angle, tilt=cfg.task.actions.look_down.tilt_angle,
                           env_steps=cfg.environment.max_episode_steps,
                           success_m=cfg.task.measurements.success.success_distance,
                           sensors=list(cfg.task.lab_sensors), measures=list(cfg.task.measurements),
                           actions=list(cfg.task.actions))
        return dict(configuration=description, episodes=[describe_episode(e) for e in self.entries.values()])

    def _position(self):
        state = self.env.sim.get_agent_state()
        return [float(x) for x in state.position]

    def _distance(self):
        d = float(self.env.get_metrics()['distance_to_goal'])
        if not math.isfinite(d) or d < 0:
            raise ValueError('Invalid Habitat-Lab goal distance')
        return d

    def reset(self, uid):
        import habitat

        entry = self.entries[uid]
        if self.scene != entry.scene_id:
            # A fresh environment per scene avoids Simulator.close(destroy=False) during reset.
            self.close()
            self.dataset.episodes = [e for e in self.entries.values() if e.scene_id == entry.scene_id]
            self.env = habitat.Env(config=self.cfg, dataset=self.dataset)
            self.scene = entry.scene_id
        self.env.current_episode = entry
        obs = self.env.reset()
        if key(self.env.current_episode) != uid:
            raise ValueError('Native reset advanced to the wrong instruction')
        self.steps = self.camera = 0
        self.stopped = False
        self.positions = [self._position()]
        self.distances = [self._distance()]
        if math.dist(self.positions[0], entry.start_position) > 1e-4:
            raise ValueError('Native start location changed')
        first = image(obs)
        self.initial = hashlib.sha256(first.tobytes()).hexdigest()
        return dict(rgb=first, pose=proprioception(obs), collided=False, distance=0., over=False)

    def step(self, action):
        if action not in ('move_forward', 'turn_left', 'turn_right', 'stop') or self.env.episode_over:
            raise ValueError('Invalid native action')
        obs = self.env.step(action)
        self.steps += 1
        if action == 'stop':
            self.stopped = True
            if not self.env.episode_over:
                raise ValueError('Native task did not terminate on STOP')
            return None
        xyz = self._position()
        moved = math.dist(self.positions[-1], xyz)
        self.positions.append(xyz)
        self.distances.append(self._distance())
        return dict(rgb=image(obs), pose=proprioception(obs), distance=moved,
                    collided=bool(self.env.sim.previous_step_collided) if action == 'move_forward' else False,
                    over=bool(self.env.episode_over))

    def down_view(self, level):
        if type(level) is not int or level not in (1, 2, 3):
            raise ValueError('Invalid look-down level')
        if self.env.episode_over:
            return None
        rgb = None
        for action in ('look_down', 'look_up'):
            for _ in range(2*level):
                obs = self.env.step(action)
                self.camera += 1
                if self.env.episode_over:
                    return None
            if action == 'look_down':
                rgb = image(obs)
        if math.dist(self.positions[-1], self._position()) > 1e-6:
            raise ValueError('Looking down translated the agent')
        return rgb

    def trace(self):
        values = self.env.get_metrics()
        return dict(uid=key(self.env.current_episode), positions=self.positions, distances=self.distances,
                    native=dict(steps=self.steps, camera=self.camera, stopped=self.stopped,
                                over=bool(self.env.episode_over), initial_rgb=self.initial,
                                distance_to_goal=self._distance(), success=float(values['success']),
                                spl=float(values['spl'])))


if __name__ == '__main__' and sys.argv[1:] == ['--worker']:
    _serve(LabWorker)
