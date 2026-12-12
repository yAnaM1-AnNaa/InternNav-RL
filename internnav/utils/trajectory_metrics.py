"""Pose-compensated continuity of consecutive executable planar plans."""

import math
from bisect import bisect_right
from statistics import fmean


def _world_path(points, pose):
    x, y, yaw = map(float, pose)
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    path = []
    arc = []
    for forward, left in points:
        point = (x + cos_yaw * forward - sin_yaw * left, y + sin_yaw * forward + cos_yaw * left)
        if not all(map(math.isfinite, point)):
            raise ValueError('Expected finite planar trajectory coordinates')
        distance = math.dist(path[-1], point) if path else 0.0
        if not path or distance > 1e-9:
            path.append(point)
            arc.append((arc[-1] if arc else 0.0) + distance)
    return path, arc


def _project(path, arc, origin):
    best_distance = math.inf
    best_cursor = 0.0
    for i, (start, end) in enumerate(zip(path, path[1:])):
        dx, dy = end[0] - start[0], end[1] - start[1]
        dot = (origin[0] - start[0]) * dx + (origin[1] - start[1]) * dy
        fraction = min(1.0, max(0.0, dot / (dx * dx + dy * dy)))
        point = (start[0] + fraction * dx, start[1] + fraction * dy)
        distance = math.dist(point, origin)
        if distance < best_distance:
            best_distance = distance
            best_cursor = arc[i] + fraction * (arc[i + 1] - arc[i])
    return best_distance, best_cursor


def _sample(path, arc, distance):
    index = min(bisect_right(arc, distance) - 1, len(path) - 2)
    fraction = min(1.0, (distance - arc[index]) / (arc[index + 1] - arc[index]))
    return tuple(start + fraction * (end - start) for start, end in zip(path[index], path[index + 1]))


def trajectory_prefix_error(previous_points, previous_pose, current_points, current_pose):
    """Return mean prefix disagreement in metres, or None without useful overlap.

    Points are (forward, left) displacements in metres, including the origin. Poses
    are (x, y, yaw) with yaw in radians in one right-handed frame. Compare equal
    arclengths after projection and re-anchoring, over up to one metre of shared
    lookahead. Ignore projections more than 0.4 m from the current plan origin.
    """
    old, old_arc = _world_path(previous_points, previous_pose)
    new, new_arc = _world_path(current_points, current_pose)
    if len(old) < 2 or len(new) < 2:
        return None
    offset, cursor = _project(old, old_arc, new[0])
    length = min(old_arc[-1] - cursor, new_arc[-1], 1.0)
    if offset > 0.4 or length < 0.1 - 1e-9:
        return None
    old_anchor = _sample(old, old_arc, cursor)
    count = max(1, math.ceil(length / 0.1 - 1e-9))
    errors = []
    for step in range(1, count + 1):
        distance = length * step / count
        old_point = _sample(old, old_arc, cursor + distance)
        new_point = _sample(new, new_arc, distance)
        old_displacement = (old_point[0] - old_anchor[0], old_point[1] - old_anchor[1])
        new_displacement = (new_point[0] - new[0][0], new_point[1] - new[0][1])
        errors.append(math.dist(old_displacement, new_displacement))
    return fmean(errors)
