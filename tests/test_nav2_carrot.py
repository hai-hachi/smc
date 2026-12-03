"""Tests for sampled path RPP carrot selection, including sparse path inputs."""
import math
import unittest
import numpy as np
from smc_lab.nav2_carrot import lookahead_distance, nav2_lookahead_point


class Polyline:
    def __init__(self, coords, closed=False):
        points = np.asarray(coords, dtype=float)
        self.x, self.y = points[:, 0], points[:, 1]
        self.s = np.r_[0., np.cumsum(np.hypot(np.diff(self.x), np.diff(self.y)))]
        self.closed = closed
        self.length = float(self.s[-1])


class TestNav2Carrot(unittest.TestCase):
    def test_jazzy_interpolates_between_discrete_points(self):
        p = Polyline([(0, 0), (.5, 0), (1., 0), (2., 0)])
        c = nav2_lookahead_point(p, (0, 0, 0), .6)
        self.assertAlmostEqual(c.x, .6)
        self.assertEqual((c.segment_start_index, c.segment_end_index), (1, 2))
        self.assertAlmostEqual(c.fraction, .2)
        self.assertEqual(c.status, 'circle_intersection')

    def test_jazzy_first_pose_already_outside_circle(self):
        p = Polyline([(0, 0), (.5, 0), (1., 0)])
        c = nav2_lookahead_point(p, (0, 2, 0), .6)
        self.assertEqual(c.status, 'first_pose')
        self.assertAlmostEqual(c.radial_distance, 2)
        self.assertEqual(c.segment_start_index, c.segment_end_index)

    def test_raw_waypoint_mode_is_sensitive_to_resolution(self):
        coarse = Polyline([(0, 0), (.5, 0), (1, 0), (1.5, 0)])
        fine = Polyline([(0, 0), (.1, 0), (.2, 0), (.3, 0), (.4, 0), (.5, 0), (.6, 0), (.7, 0), (.8, 0)])
        coarse_c = nav2_lookahead_point(coarse, (0, 0, 0), .65, mode='sampled_waypoint')
        fine_c = nav2_lookahead_point(fine, (0, 0, 0), .65, mode='sampled_waypoint')
        self.assertAlmostEqual(coarse_c.x, 1.0)
        self.assertAlmostEqual(fine_c.x, .7)
        self.assertNotEqual(coarse_c.x, fine_c.x)
        self.assertAlmostEqual(nav2_lookahead_point(coarse, (0, 0, 0), .65).x, .65)
        self.assertAlmostEqual(nav2_lookahead_point(fine, (0, 0, 0), .65).x, .65)

    def test_rolling_uses_path_chord_length(self):
        p = Polyline([(0, 0), (1, 0), (1, 1), (2, 1)])
        c = nav2_lookahead_point(p, (0, 0, 0), 1.5, mode='nav2_rolling')
        self.assertAlmostEqual(c.x, 1)
        self.assertAlmostEqual(c.y, .5)
        self.assertAlmostEqual(c.radial_distance, math.sqrt(1.25))
        self.assertEqual((c.segment_start_index, c.segment_end_index), (1, 2))

    def test_rolling_starts_from_pruned_discrete_sample(self):
        p = Polyline([(0, 0), (.5, 0), (1, 0), (1.5, 0)])
        c = nav2_lookahead_point(p, (.55, 0, 0), .6, mode='nav2_rolling')
        self.assertAlmostEqual(c.x, 1.1)
        self.assertEqual(c.nearest_index, 1)

    def test_endpoint_fallback(self):
        p = Polyline([(0, 0), (.25, 0), (.5, 0)])
        for mode in ('nav2_jazzy', 'nav2_rolling', 'sampled_waypoint'):
            c = nav2_lookahead_point(p, (0, 0, 0), 2.0, mode=mode)
            self.assertEqual(c.status, 'end_pose')
            self.assertAlmostEqual(c.x, .5)

    def test_lookahead_speed_scaling(self):
        self.assertAlmostEqual(lookahead_distance(.6, .4, True, 1.5, .3, .9), .6)
        self.assertAlmostEqual(lookahead_distance(.6, 0, True, 1.5, .3, .9), .3)
        self.assertAlmostEqual(lookahead_distance(.6, 2., True, 1.5, .3, .9), .9)
        self.assertAlmostEqual(lookahead_distance(.6, 2., False, 1.5, .3, .9), .6)

    def test_curvature_sign_in_robot_frame(self):
        p = Polyline([(0, 0), (.5, 0), (1., 0)])
        c = nav2_lookahead_point(p, (0, 0, -math.pi/2), .6)
        self.assertGreater(c.curvature, 0)

    def test_progress_never_rewinds_without_replan(self):
        p = Polyline([(0, 0), (.5, 0), (1, 0), (1.5, 0), (2, 0)])
        c = nav2_lookahead_point(p, (1.1, 0, 0), .6, last_index=2)
        c2 = nav2_lookahead_point(p, (.1, 0, 0), .6, last_index=c.nearest_index)
        self.assertGreaterEqual(c2.nearest_index, c.nearest_index)

    def test_closed_path_across_seam(self):
        p = Polyline([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)], closed=True)
        c = nav2_lookahead_point(p, (0, .1, -math.pi/2), .5, last_index=3)
        self.assertTrue(math.isfinite(c.s))
        self.assertGreaterEqual(c.nearest_index, 3)

    def test_bad_inputs(self):
        p = Polyline([(0, 0), (1, 0)])
        with self.assertRaises(ValueError):
            nav2_lookahead_point(p, (0, 0, 0), -.1)
        with self.assertRaises(ValueError):
            lookahead_distance(.5, .2, True, 1.5, 1., .5)


if __name__ == '__main__':
    unittest.main()