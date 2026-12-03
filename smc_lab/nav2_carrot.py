"""Reference geometry for Nav2 RPP lookahead (no ROS dependency).

Models two published Nav2 selections:
- Jazzy: first forward pose outside the robot-centered Euclidean circle;
  interpolate the first inside/outside segment at the circle boundary.
- Rolling (current): travel lookahead metres along the pruned path;
  interpolate by accumulated segment length.

Scope: geometry only. This does NOT implement Nav2's RPP speed regulation,
rotation-to-heading, reversing/cusps, collision checking, or TF/costmap server.
The input path is already expressed as Cartesian sampled poses; to compare
traces on a local synthetic track, closest-pose pruning is approximated here.

Reference:
https://api.nav2.org/nav2-jazzy/html/regulated__pure__pursuit__controller_8cpp_source.html
https://api.nav2.org/nav2-rolling/html/controller__utils_8cpp_source.html
"""
from __future__ import annotations

from dataclasses import dataclass
import math


MODES = ("legacy", "nav2_jazzy", "nav2_rolling")


@dataclass(frozen=True)
class LookaheadPoint:
    s: float                      # arc position (may exceed one lap for cyclic paths)
    x: float                      # world coordinates
    y: float
    x_robot: float                # robot-frame target x
    y_robot: float                # robot-frame target y
    radius: float                 # effective lookahead parameter [m]
    nearest_index: int            # virtual path sample index after pruning
    status: str                   # interpolation / endpoint / etc.

    @property
    def curvature(self) -> float:
        """RPP steering curvature from the carrot chord (not path curvature)."""
        chord2 = self.x_robot ** 2 + self.y_robot ** 2
        return 2.0 * self.y_robot / chord2 if chord2 > 0.001 else 0.0

    @property
    def radial_distance(self) -> float:
        return math.hypot(self.x_robot, self.y_robot)


def lookahead_distance(
    commanded_fixed: float, measured_linear_speed: float = 0.0,
    velocity_scaled: bool = False, lookahead_time: float = 1.5,
    min_dist: float = 0.3, max_dist: float = 0.9,
) -> float:
    """Nav2's fixed or speed-scaled lookahead selection."""
    if commanded_fixed < 0 or min_dist < 0 or max_dist < min_dist or lookahead_time < 0:
        raise ValueError("Invalid lookahead parameters")
    if not velocity_scaled:
        return float(commanded_fixed)
    return max(min_dist, min(max_dist, abs(measured_linear_speed) * lookahead_time))


def _virtual_pose(path, index: int) -> tuple[float, float, float]:
    """Read x/y/arc coordinate at a path sample, repeating closed paths."""
    if not path.closed:
        j = min(index, len(path.s) - 1)
        return float(path.x[j]), float(path.y[j]), float(path.s[j])
    nseg = len(path.s) - 1
    lap, j = divmod(index, nseg)
    return float(path.x[j]), float(path.y[j]), float(path.s[j] + lap * path.length)


def _to_robot(x: float, y: float, pose: tuple[float, float, float]) -> tuple[float, float]:
    px, py, th = pose
    dx, dy = x - px, y - py
    c, s = math.cos(th), math.sin(th)
    return c * dx + s * dy, -s * dx + c * dy


def _closest_forward_sample(path, pose, last_index: int, max_search_distance: float) -> int:
    """Approximate Nav2 PathHandler nearest-pose search from pruned path start."""
    n = len(path.s)
    if n < 2:
        raise ValueError("Need a path of at least two samples")
    start = max(0, int(last_index))
    if not path.closed:
        start = min(start, n - 2)
    sx, sy, ss = _virtual_pose(path, start)
    nearest, dist2_best = start, math.inf
    idx = start
    # bounded search like Nav2's max_robot_pose_search_dist; for a closed
    # path, at most one lap avoids selecting a future identical point.
    end_limit = start + n - 1 if path.closed else n - 1
    while idx <= end_limit:
        x, y, s = _virtual_pose(path, idx)
        if idx > start and s - ss > max_search_distance:
            break
        d2 = (x - pose[0]) ** 2 + (y - pose[1]) ** 2
        if d2 < dist2_best:
            nearest, dist2_best = idx, d2
        idx += 1
    if not path.closed:
        nearest = min(nearest, n - 2)  # preserve two terminal poses
    return nearest


def _circle_exit_intersection(p1, p2, radius: float) -> float:
    """Segment interpolation parameter for the inside-to-outside circle exit."""
    x1, y1 = p1
    dx, dy = p2[0] - x1, p2[1] - y1
    a = dx * dx + dy * dy
    if a < 1e-24:
        return 1.0
    b = 2 * (x1 * dx + y1 * dy)
    c = x1 * x1 + y1 * y1 - radius * radius
    disc = max(0.0, b * b - 4 * a * c)
    t1 = (-b - math.sqrt(disc)) / (2 * a)
    t2 = (-b + math.sqrt(disc)) / (2 * a)
    # For an inside -> outside bracket, the exit root is the larger root.
    return max(0.0, min(1.0, max(t1, t2)))


def nav2_lookahead_point(
    path, pose: tuple[float, float, float],
    radius: float, mode: str = "nav2_jazzy", last_index: int = 0,
    max_search_distance: float = 10.0, local_extent: float = 10.0,
) -> LookaheadPoint:
    """Select a Nav2-inspired carrot on a sampled global path.

    Return a world-frame and robot-frame carrot. The *first* nearest pose
    within the path search window is used as the start of a pruned local
    plan; local_extent approximates the local costmap horizon. An actual Nav2
    node additionally accounts for TF, detailed costmap bounds and pruning.
    """
    if mode not in ("nav2_jazzy", "nav2_rolling"):
        raise ValueError(f"Unsupported Nav2 carrot mode: {mode}")
    if radius < 0 or max_search_distance <= 0 or local_extent <= 0:
        raise ValueError("Invalid radius or pruning extent")
    pose = tuple(float(v) for v in pose)
    nearest = _closest_forward_sample(path, pose, last_index, max_search_distance)
    local = []
    i = nearest
    if path.closed:
        # One lap is plenty for a local lookahead; don't fall into an infinite cycle.
        end = nearest + len(path.s) - 1
    else:
        end = len(path.s) - 1
    while i <= end:
        x, y, ss = _virtual_pose(path, i)
        xr, yr = _to_robot(x, y, pose)
        if i > nearest and math.hypot(xr, yr) > local_extent:
            break
        local.append((x, y, ss, xr, yr))
        i += 1
    if not local:
        raise ValueError("Empty local path")

    selected = local[-1]
    status = "end_pose"
    if mode == "nav2_jazzy":
        for i, p in enumerate(local):
            if math.hypot(p[3], p[4]) >= radius:
                if i == 0:
                    selected = p
                    status = "first_pose"
                else:
                    prev = local[i - 1]
                    t = _circle_exit_intersection((prev[3], prev[4]), (p[3], p[4]), radius)
                    selected = tuple(prev[j] + t * (p[j] - prev[j]) for j in range(5))
                    status = "circle_intersection"
                break
    else:
        distance = 0.0
        for i in range(1, len(local)):
            a, b = local[i-1], local[i]
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            if distance + seg >= radius and seg > 1e-12:
                t = max(0.0, min(1.0, (radius-distance)/seg))
                selected = tuple(a[j] + t * (b[j] - a[j]) for j in range(5))
                status = "arc_interpolation"
                break
            distance += seg
    return LookaheadPoint(selected[2], selected[0], selected[1], selected[3], selected[4], radius, nearest, status)