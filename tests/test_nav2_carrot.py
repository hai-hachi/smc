"""Geometry regression tests for the Nav2-inspired lookahead selectors."""
import math
import unittest
import numpy as np
from smc_lab.nav2_carrot import lookahead_distance, nav2_lookahead_point

class Polyline:
    def __init__(self, coords, closed=False):
        points = np.asarray(coords, dtype=float)
        self.x,self.y=points[:,0],points[:,1]
        self.s=np.r_[0.,np.cumsum(np.hypot(np.diff(self.x),np.diff(self.y)))]
        self.closed=closed
        self.length=float(self.s[-1])

class TestNav2Carrot(unittest.TestCase):
    def test_straight_jazzy_circle_intersection(self):
        p=Polyline([(0,0),(.5,0),(1,0),(2,0)])
        carrot=nav2_lookahead_point(p,(0,0,0),.6)
        self.assertEqual(carrot.status,'circle_intersection')
        self.assertAlmostEqual(carrot.x,.6)
        self.assertAlmostEqual(carrot.radial_distance,.6)
        self.assertAlmostEqual(carrot.curvature,0)

    def test_jazzy_first_pose_if_outside_circle(self):
        p=Polyline([(0,0),(.5,0),(1,0)])
        carrot=nav2_lookahead_point(p,(0,2,0),.6)
        self.assertEqual(carrot.status,'first_pose')
        self.assertAlmostEqual(carrot.x,0)
        self.assertAlmostEqual(carrot.radial_distance,2)

    def test_rolling_path_arc_differs_from_radial(self):
        p=Polyline([(0,0),(1,0),(1,1),(2,1)])
        carrot=nav2_lookahead_point(p,(0,0,0),1.5,mode='nav2_rolling')
        self.assertEqual(carrot.status,'arc_interpolation')
        self.assertAlmostEqual(carrot.x,1)
        self.assertAlmostEqual(carrot.y,.5)
        self.assertAlmostEqual(carrot.radial_distance,math.sqrt(1.25))
        self.assertAlmostEqual(carrot.curvature,2*.5/1.25)

    def test_rolling_radial_distance_can_exceed_lookahead(self):
        p=Polyline([(0,0),(.5,0),(1,0)])
        carrot=nav2_lookahead_point(p,(0,2,0),.6,mode='nav2_rolling')
        self.assertAlmostEqual(carrot.x,.6)
        self.assertGreater(carrot.radial_distance,.6)

    def test_end_pose_clamping(self):
        p=Polyline([(0,0),(.25,0),(.5,0)])
        for mode in ('nav2_rolling','nav2_jazzy'):
            carrot=nav2_lookahead_point(p,(0,0,0),2.0,mode=mode)
            self.assertEqual(carrot.status,'end_pose')
            self.assertAlmostEqual(carrot.x,.5)

    def test_speed_lookahead(self):
        self.assertAlmostEqual(lookahead_distance(.6,.4,True,1.5,.3,.9),.6)
        self.assertAlmostEqual(lookahead_distance(.6,.0,True,1.5,.3,.9),.3)
        self.assertAlmostEqual(lookahead_distance(.6,2.0,True,1.5,.3,.9),.9)
        self.assertAlmostEqual(lookahead_distance(.6,2.0,False,1.5,.3,.9),.6)

    def test_robot_rotation_affects_curvature_sign(self):
        p=Polyline([(0,0),(.5,0),(1,0)])
        target=nav2_lookahead_point(p,(0,0,-math.pi/2),.6)
        self.assertGreater(target.curvature,0)

    def test_progress_never_rewinds_for_open_path(self):
        p=Polyline([(0,0),(.5,0),(1,0),(1.5,0),(2,0)])
        carrot=nav2_lookahead_point(p,(1.1,0,0),.6,last_index=2)
        self.assertGreaterEqual(carrot.nearest_index,2)
        carrot2=nav2_lookahead_point(p,(.1,0,0),.6,last_index=carrot.nearest_index)
        self.assertGreaterEqual(carrot2.nearest_index,carrot.nearest_index)

    def test_closed_path_looks_across_seam(self):
        p=Polyline([(0,0),(1,0),(1,1),(0,1),(0,0)],closed=True)
        c=nav2_lookahead_point(p,(0,.1,-math.pi/2),.5,last_index=3)
        self.assertGreaterEqual(c.nearest_index,3)
        self.assertTrue(math.isfinite(c.s))

if __name__=='__main__':
    unittest.main()