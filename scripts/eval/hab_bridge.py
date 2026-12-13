"""Private subprocess interface for Habitat-Sim rendering and navigation.

Positions are in meters in Habitat's Y-up frame. Yaw and pitch use radians,
with zero yaw facing -Z and positive yaw turning left. Quaternions use xyzw.
"""
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
from threading import Lock
import traceback

import numpy as np


class _WorkerPipe:
    """A private child process with an initialization handshake and explicit lifetime."""

    def __init__(self, command, init_args, *, env=None):
        self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self._lock = Lock()
        try:
            self._call("init", *init_args)
        except BaseException:
            self.close()
            raise

    def _call(self, operation, *args):
        with self._lock:
            process = self._process
            if process.stdin.closed:
                raise RuntimeError("Habitat bridge is closed")
            try:
                pickle.dump((operation, args), process.stdin, protocol=4)
                process.stdin.flush()
                ok, payload = pickle.load(process.stdout)
            except (EOFError, BrokenPipeError) as exc:
                raise RuntimeError(
                    f"Habitat worker exited during {operation} (status {process.poll()})"
                ) from exc
        if not ok:
            raise RuntimeError(f"Habitat worker failed during {operation}\n{payload}")
        return payload

    def close(self):
        with self._lock:
            process = self._process
            if not process.stdin.closed:
                process.stdin.close()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class HabitatBridge(_WorkerPipe):
    """Run Habitat-Sim under another Python interpreter using private pipes."""

    def __init__(self, python, navmesh, scene=None, *, width=640, height=480,
                 hfov=90, sensor_height=1.25, seed=0, gpu_device_id=0):
        command = [os.fspath(python), "-u", str(Path(__file__).resolve()), "--worker"]
        super().__init__(command, (
            str(Path(navmesh).resolve()),
            None if scene is None else str(Path(scene).resolve()),
            width, height, hfov, sensor_height, seed, gpu_device_id,
        ))

    def reset(self, position, yaw=0, pitch=0):
        return self._call("reset", _point(position), float(yaw), float(pitch))

    def state(self):
        return self._call("state")

    def observe(self):
        frames = self._call("observe")
        return {
            name: np.frombuffer(data, dtype=dtype).reshape(shape).copy()
            for name, (data, dtype, shape) in frames.items()
        }

    def step(self, action):
        return self._call("step", action)

    def move(self, distance, yaw_delta=0, step_size=0.25):
        """Rotate in place, then travel in increments of at most step_size."""
        return self._call("move", float(distance), float(yaw_delta), float(step_size))

    def geodesic(self, start, goal):
        return self._call("geodesic", _point(start), _point(goal))

    def shortest_path(self, start, goal):
        """Return distance and waypoints for evaluation-only consumers."""
        return self._call("shortest_path", _point(start), _point(goal))

    def sample_pair(self, seed, min_distance=0, max_distance=math.inf, max_attempts=1000):
        return self._call(
            "sample_pair", int(seed), float(min_distance), float(max_distance),
            int(max_attempts),
        )

    def is_navigable(self, position):
        return self._call("is_navigable", _point(position))


def _point(position):
    values = tuple(float(value) for value in position)
    if len(values) != 3 or not all(map(math.isfinite, values)):
        raise ValueError("Expected a finite 3D position")
    return values


class _Controller:
    _angle = math.radians(15)

    def __init__(self, pathfinder, sim=None, sensor_height=1.25):
        self.pathfinder = pathfinder
        self.sim = sim
        self.sensor_height = sensor_height
        self.position = None

    def close(self):
        if self.sim is not None:
            self.sim.close()

    def _require_reset(self):
        if self.position is None:
            raise RuntimeError("Call reset before accessing the agent")

    def is_navigable(self, position):
        return bool(self.pathfinder.is_navigable(position))

    def reset(self, position, yaw, pitch):
        if not math.isfinite(yaw) or not math.isfinite(pitch):
            raise ValueError("Yaw and pitch must be finite")
        if not self.is_navigable(position):
            raise ValueError(f"Position is outside the navmesh: {position}")
        self.position = _point(self.pathfinder.snap_point(position))
        self.yaw = math.remainder(yaw, math.tau)
        self.pitch = self._clamp_pitch(pitch)
        return self.state()

    @staticmethod
    def _clamp_pitch(pitch):
        return max(-math.pi / 2, min(math.pi / 2, pitch))

    def state(self):
        self._require_reset()
        half_yaw = self.yaw / 2
        return {
            "position": self.position,
            "rotation": (0., math.sin(half_yaw), 0., math.cos(half_yaw)),
            "yaw": self.yaw,
            "pitch": self.pitch,
        }

    def _movement(self, start, collided=False, distance=0., trajectory=None):
        return {
            **self.state(),
            "collided": collided,
            "distance": distance,
            "trajectory": [start] if trajectory is None else trajectory,
        }

    def step(self, action):
        self._require_reset()
        if action == "move_forward" or action == "forward":
            return self.move(0.25, 0., 0.25)
        if action == "turn_left":
            return self.move(0., self._angle, 0.25)
        if action == "turn_right":
            return self.move(0., -self._angle, 0.25)
        if action == "look_up" or action == "look_down":
            sign = 1 if action == "look_up" else -1
            self.pitch = self._clamp_pitch(self.pitch + sign * self._angle)
        elif action != "stop":
            raise ValueError(f"Unknown action: {action}")
        return self._movement(self.position)

    def move(self, distance, yaw_delta, step_size):
        self._require_reset()
        if (
            not all(map(math.isfinite, (distance, yaw_delta, step_size)))
            or distance < 0 or step_size <= 0
        ):
            raise ValueError("Expected finite angles, nonnegative distance and positive step size")
        self.yaw = math.remainder(self.yaw + math.remainder(yaw_delta, math.tau), math.tau)
        start = self.position
        trajectory = [start]
        traveled = 0.
        collided = False
        off_mesh = False
        forward_x, forward_z = -math.sin(self.yaw), -math.cos(self.yaw)
        increments = math.ceil(distance / step_size)
        for index in range(increments):
            length = min(step_size, distance - step_size * index)
            x, y, z = self.position
            desired = (x + length * forward_x, y, z + length * forward_z)
            actual = _point(self.pathfinder.try_step_no_sliding(self.position, desired))
            # Habitat can return a point on a polygon edge that its own path
            # queries reject. Do not snap across a wall or lose the episode.
            if not self.is_navigable(actual):
                off_mesh = collided = True
                trajectory.append(self.position)
                break
            traveled += math.dist(self.position, actual)
            self.position = actual
            trajectory.append(actual)
            # A change in elevation alone is normal on ramps and stairs.
            if math.hypot(actual[0] - desired[0], actual[2] - desired[2]) > 1e-4:
                collided = True
                break
        return dict(self._movement(start, collided, traveled, trajectory), off_mesh=off_mesh)

    def _path(self, start, goal):
        import habitat_sim

        if not all(self.is_navigable(point) for point in (start, goal)):
            return None
        query = habitat_sim.ShortestPath()
        query.requested_start = start
        query.requested_end = goal
        return query if self.pathfinder.find_path(query) else None

    def shortest_path(self, start, goal):
        path = self._path(start, goal)
        if path is None:
            return {"distance": math.inf, "points": []}
        return {
            "distance": float(path.geodesic_distance),
            "points": [_point(point) for point in path.points],
        }

    def geodesic(self, start, goal):
        path = self._path(start, goal)
        return math.inf if path is None else float(path.geodesic_distance)

    def sample_pair(self, seed, min_distance, max_distance, max_attempts):
        if not 0 <= min_distance <= max_distance or max_attempts <= 0:
            raise ValueError("Invalid geodesic distance range or attempt count")
        self.pathfinder.seed(seed)
        for _ in range(max_attempts):
            start = tuple(float(v) for v in self.pathfinder.get_random_navigable_point())
            goal = tuple(float(v) for v in self.pathfinder.get_random_navigable_point())
            if not all(map(math.isfinite, start + goal)):
                continue
            distance = self.geodesic(start, goal)
            if math.isfinite(distance) and min_distance <= distance <= max_distance:
                return {"start": start, "goal": goal, "distance": distance}
        raise ValueError("No reachable pair found within distance bounds and attempt budget")

    def observe(self):
        self._require_reset()
        if self.sim is None:
            raise RuntimeError("Observation requires a GLB scene")
        import habitat_sim

        # Rotate each camera about its local X axis while keeping the sensor
        # offset vertical in the world. Agent yaw stays independent of pitch.
        state = habitat_sim.agent.AgentState()
        state.position = np.asarray(self.position, dtype=np.float32)
        state.rotation = habitat_sim.utils.common.quat_from_coeffs(
            np.asarray(self.state()["rotation"], dtype=np.float64)
        )
        pitch_quat = habitat_sim.utils.common.quat_from_angle_axis(
            self.pitch, np.array([1., 0., 0.])
        )
        for name in ("rgb", "depth"):
            sensor = habitat_sim.agent.SixDOFPose()
            sensor.position = state.position + np.array([0., self.sensor_height, 0.])
            sensor.rotation = state.rotation * pitch_quat
            state.sensor_states[name] = sensor
        self.sim.get_agent(0).set_state(state, infer_sensor_states=False)
        observations = self.sim.get_sensor_observations()
        frames = {
            "rgb": np.asarray(observations["rgb"])[:, :, :3],
            "depth": np.asarray(observations["depth"]),
        }
        return {
            name: (image.tobytes(), image.dtype.str, image.shape)
            for name, image in frames.items()
        }


def _make_controller(navmesh, scene, width, height, hfov, sensor_height, seed,
                     gpu_device_id):
    import habitat_sim

    if scene is None:
        pathfinder = habitat_sim.PathFinder()
        sim = None
    else:
        import magnum

        settings = habitat_sim.SimulatorConfiguration()
        settings.scene_id = scene
        settings.gpu_device_id = gpu_device_id
        agent = habitat_sim.agent.AgentConfiguration()
        specs = []
        for name, sensor_type in (
            ("rgb", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH),
        ):
            spec = habitat_sim.CameraSensorSpec()
            spec.uuid = name
            spec.sensor_type = sensor_type
            spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
            spec.resolution = [height, width]
            spec.position = [0., sensor_height, 0.]
            spec.hfov = magnum.Deg(hfov)
            specs.append(spec)
        agent.sensor_specifications = specs
        sim = habitat_sim.Simulator(habitat_sim.Configuration(settings, [agent]))
        pathfinder = sim.pathfinder

    try:
        if not pathfinder.load_nav_mesh(navmesh):
            raise ValueError(f"Cannot load navmesh: {navmesh}")
        pathfinder.seed(seed)
    except BaseException:
        if sim is not None:
            sim.close()
        raise
    return _Controller(pathfinder, sim, sensor_height)


def _serve(factory=_make_controller):
    # Keep the transport on its own descriptor before native libraries load.
    # Redirect file descriptor 1 too, so C++ logging cannot corrupt frames.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as replies:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        controller = None
        try:
            while True:
                try:
                    operation, args = pickle.load(sys.stdin.buffer)
                except EOFError:
                    break
                try:
                    if operation == "init":
                        controller = factory(*args)
                        value = None
                    else:
                        value = getattr(controller, operation)(*args)
                    response = (True, value)
                except Exception:
                    response = (False, traceback.format_exc())
                pickle.dump(response, replies, protocol=4)
                replies.flush()
        finally:
            if controller is not None:
                controller.close()


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _serve()
