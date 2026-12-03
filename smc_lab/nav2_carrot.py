"""Nav2-style carrot geometry for sampled paths (no ROS dependency).

The input is a list of planner poses, NOT a continuous curve. Nav2 Jazzy
searches the first discrete pose outside a robot-centered lookahead circle,
then interpolates with the previous discrete pose. Current Nav2 Rolling
accumulates Euclidean segment lengths from the pruned path start instead.

'sampled_waypoint' is a deliberately NON-Nav2 diagnostic that snaps the carrot
to a discrete path pose to illustrate the effect of sample spacing.

Scope: carrot geometry only. Closest-pose pruning and the local window are
approximations; no TF, costmap, reverse cusps, collision checks, or RPP speed
regulation are implemented.

References:
https://api.nav2.org/nav2-jazzy/html/regulated__pure__pursuit__controller_8cpp_source.html
https://api.nav2.org/nav2-rolling/html/controller__utils_8cpp_source.html
"""
from __future__ import annotations

from dataclasses import dataclass
import math


MODES = ('legacy', 'nav2_jazzy', 'nav2_rolling', 'sampled_waypoint')


@dataclass(frozen=True)
class LookaheadPoint:
    s: float
    x: float
    y: float
    x_robot: float
    y_robot: float
    lookahead: float
    nearest_index: int
    segment_start_index: int
    segment_end_index: int
    fraction: float
    status: str

    @property
    def curvature(self) -> float:
        d2 = self.x_robot * self.x_robot + self.y_robot * self.y_robot
        return 2.0 * self.y_robot / d2 if d2 > 0.001 else 0.0

    @property
    def radial_distance(self) -> float:
        return math.hypot(self.x_robot, self.y_robot)


def lookahead_distance(fixed: float, applied_v: float = 0.0,
                       velocity_scaled: bool = False, lookahead_time: float = 1.5,
                       min_dist: float = 0.3, max_dist: float = 0.9) -> float:
    if fixed < 0 or min_dist < 0 or max_dist < min_dist or lookahead_time <= 0:
        raise ValueError('Invalid lookahead parameters')
    if not velocity_scaled:
        return float(fixed)
    return min(max_dist, max(min_dist, abs(applied_v) * lookahead_time))


def _virtual_pose(path, index: int) -> tuple[float, float, float]:
    if not path.closed:
        j = min(index, len(path.s) - 1)
        return float(path.x[j]), float(path.y[j]), float(path.s[j])
    nseg = len(path.s) - 1
    laps, j = divmod(index, nseg)
    return float(path.x[j]), float(path.y[j]), float(path.s[j] + laps * path.length)


def _to_robot(x: float, y: float, pose) -> tuple[float, float]:
    px, py, th = pose
    dx, dy = x - px, y - py
    c, s = math.cos(th), math.sin(th)
    return c * dx + s * dy, -s * dx + c * dy


def _closest_forward_sample(path, pose, last_index: int, search_dist: float) -> int:
    if len(path.s) < 2:
        raise ValueError('Path must contain at least two poses')
    begin = max(0, int(last_index))
    if not path.closed:
        begin = min(begin, len(path.s) - 1)
        last = len(path.s) - 1
    else:
        last = begin + len(path.s) - 1
    _, _, s0 = _virtual_pose(path, begin)
    best = begin
    best_d2 = math.inf
    for idx in range(begin, last + 1):
        px, py, ss = _virtual_pose(path, idx)
        if idx > begin and ss - s0 > search_dist:
            break
        d2 = (px - pose[0]) ** 2 + (py - pose[1]) ** 2
        if d2 < best_d2:
            best, best_d2 = idx, d2
    return best


def _exit_fraction(a, b, radius: float) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    qa = dx * dx + dy * dy
    if qa < 1e-20:
        return 1.0
    qb = 2.0 * (a[0] * dx + a[1] * dy)
    qc = a[0] ** 2 + a[1] ** 2 - radius ** 2
    disc = max(0.0, qb * qb - 4.0 * qa * qc)
    return min(1.0, max(0.0, (-qb + math.sqrt(disc)) / (2.0 * qa)))


def nav2_lookahead_point(path, pose, lookahead: float,
                          mode: str = 'nav2_jazzy', last_index: int = 0,
                          max_search_distance: float = 10.0,
                          local_extent: float = 10.0) -> LookaheadPoint:
    """Return carrot and segment provenance for a discrete sampled path.

    The local window starts at a monotonically pruned *sampled pose* (Nav2
    PathHandler-inspired). Unlike true Nav2, local_extent approximates the
    costmap by a robot-centered radial cutoff.
    """
    if mode not in ('nav2_jazzy', 'nav2_rolling', 'sampled_waypoint'):
        raise ValueError('Unknown sampled carrot selector')
    if lookahead < 0 or max_search_distance <= 0 or local_extent <= 0:
        raise ValueError('Invalid lookahead or search bounds')
    pose = tuple(float(v) for v in pose)
    nearest = _closest_forward_sample(path, pose, last_index, max_search_distance)
    stop = nearest + len(path.s) - 1 if path.closed else len(path.s) - 1
    samples = []
    for idx in range(nearest, stop + 1):
        x, y, s = _virtual_pose(path, idx)
        xr, yr = _to_robot(x, y, pose)
        if idx > nearest and math.hypot(xr, yr) > local_extent:
            break
        samples.append((idx, x, y, s, xr, yr))
    if not samples:
        raise ValueError('No path sample in local window')

    selected = samples[-1]
    a_index = b_index = selected[0]
    fraction, status = 0.0, 'end_pose'
    if mode in ('nav2_jazzy', 'sampled_waypoint'):
        for j, point in enumerate(samples):
            if math.hypot(point[4], point[5]) >= lookahead:
                selected = point
                a_index = b_index = point[0]
                status = 'first_pose' if j == 0 else 'sampled_waypoint'
                if j > 0 and mode == 'nav2_jazzy':
                    prev = samples[j - 1]
                    fraction = _exit_fraction((prev[4], prev[5]), (point[4], point[5]), lookahead)
                    selected = (point[0],) + tuple(prev[k] + fraction * (point[k] - prev[k]) for k in range(1, 6))
                    a_index, b_index = prev[0], point[0]
                    status = 'circle_intersection'
                break
    else:
        accumulated = 0.0
        for j in range(1, len(samples)):
            a, b = samples[j - 1], samples[j]
            seg = math.hypot(b[1] - a[1], b[2] - a[2])
            if accumulated + seg >= lookahead and seg > 1e-12:
                fraction = min(1.0, max(0.0, (lookahead - accumulated) / seg))
                selected = (b[0],) + tuple(a[k] + fraction * (b[k] - a[k]) for k in range(1, 6))
                a_index, b_index = a[0], b[0]
                status = 'arc_interpolation'
                break
            accumulated += seg
    return LookaheadPoint(selected[3], selected[1], selected[2],
                          selected[4], selected[5], lookahead, nearest,
                          a_index, b_index, fraction, status)