import math
import sys

import numpy as np
import pytest

from scripts.eval.hab_bridge import HabitatBridge, _Controller


class FlatPathfinder:
    def is_navigable(self, position):
        return position[2] >= -0.4

    def snap_point(self, position):
        return (position[0], 0, position[2])

    def try_step_no_sliding(self, start, goal):
        if goal[2] < -0.4:
            return start
        return goal


def test_discrete_pose_and_stop():
    controller = _Controller(FlatPathfinder())
    assert controller.reset((0, 0, 0), 0, 0)["rotation"] == (0, 0, 0, 1)
    result = controller.step("move_forward")
    assert result["position"] == (0, 0, -0.25)
    assert result["distance"] == 0.25
    result = controller.step("turn_left")
    assert result["yaw"] == math.radians(15)
    result = controller.step("look_up")
    assert result["pitch"] == math.radians(15)
    assert controller.step("stop")["distance"] == 0


def test_continuous_motion_stops_at_collision():
    controller = _Controller(FlatPathfinder())
    controller.reset((0, 0, 0), 0, 0)
    result = controller.move(1, 0, 0.25)
    assert result["collided"]
    assert result["trajectory"] == [(0, 0, 0), (0, 0, -0.25), (0, 0, -0.25)]
    assert result["distance"] == 0.25

    result = controller.move(0.3, math.pi / 2, 0.1)
    assert not result["collided"]
    assert result["distance"] == pytest.approx(0.3)
    np.testing.assert_allclose(result["position"], (-0.3, 0, -0.25))
    np.testing.assert_allclose(result["rotation"], (0, 2**-0.5, 0, 2**-0.5))


def test_off_mesh_contact_keeps_last_valid_pose_and_counts_stall():
    pathfinder = FlatPathfinder()
    pathfinder.try_step_no_sliding = lambda origin, goal: goal
    controller = _Controller(pathfinder)
    controller.reset((0, 0, 0), 0, 0)
    result = controller.move(1, 0, 0.25)
    assert result['off_mesh'] and result['collided']
    assert result['distance'] == .25
    assert result['position'] == (0., 0., -.25)
    assert controller.step('move_forward')['distance'] == 0.
    assert not controller.step('turn_left')['off_mesh']


def test_worker_transport_and_queries(tmp_path, monkeypatch):
    # Exercise the real subprocess protocol with a deterministic Habitat stand-in.
    (tmp_path / "habitat_sim.py").write_text(
        """
import math
import os
import random

os.write(1, b"native log on stdout\\n")
print("python log on stdout", flush=True)


class ShortestPath:
    pass


class PathFinder:
    def load_nav_mesh(self, path):
        return path.endswith("fake.navmesh")

    def seed(self, seed):
        self.rng = random.Random(seed)

    def get_random_navigable_point(self):
        return (self.rng.random(), 0, 0)

    def is_navigable(self, position):
        return position[1] == 0

    def snap_point(self, position):
        return position

    def find_path(self, path):
        path.points = [path.requested_start, path.requested_end]
        path.geodesic_distance = math.dist(*path.points)
        return True
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    with HabitatBridge(sys.executable, tmp_path / "fake.navmesh") as bridge:
        assert bridge.sample_pair(123) == bridge.sample_pair(123)
        assert bridge.reset((0, 0, 1))["position"] == (0, 0, 1)
        assert bridge.is_navigable((0, 0, 1))
        assert not bridge.is_navigable((0, 1, 1))
        assert bridge.geodesic((0, 0, 0), (0, 0, 2)) == 2
        assert bridge.geodesic((0, 0, 0), (0, 1, 2)) == math.inf
        assert bridge.shortest_path((0, 0, 0), (0, 0, 2)) == {
            "distance": 2,
            "points": [(0, 0, 0), (0, 0, 2)],
        }
        with pytest.raises(RuntimeError, match="Observation requires a GLB scene"):
            bridge.observe()
        assert bridge.state()["position"] == (0, 0, 1)
    with pytest.raises(RuntimeError, match="bridge is closed"):
        bridge.state()
