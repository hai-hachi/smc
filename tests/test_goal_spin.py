"""Endpoint-heading capability tests for the six exact controller inversions.

No yaw-only fallback, no forced v=0, and no endpoint speed scaling are
introduced. The probe positions the robot at the exact stationary target.
"""
import math
import unittest
import numpy as np
from smc_lab.study import CONTROLLERS,StudyConfig,simulate,evaluate


class FinalHeadingTests(unittest.TestCase):
    def test_stationary_turn_four_inversions_converge_without_translation(self):
        cfg=StudyConfig(duration=6.0,limit_physical=False,
                        stationary_goal_reference=True)
        for code in ("I.3","I.5","II.2","II.4"):
            with self.subTest(code=code):
                rr=simulate("point","a",code,cfg,initial_pose=(0.,0.,-math.pi/4))
                metrics=evaluate(rr)
                self.assertTrue(metrics["success"],msg=(code,rr.failure))
                self.assertLess(metrics["settling_s"],6.)
                self.assertGreater(metrics["settling_s"],.05)
                self.assertLess(float(np.max(np.abs(rr.history["v"]))),1e-6)
                self.assertLess(float(np.max(np.hypot(rr.history["x"],rr.history["y"]))),1e-6)
                self.assertGreater(float(np.max(np.abs(rr.history["omega"]))),.05)

    def test_four_can_spin_with_physical_motor_limits_enabled(self):
        cfg=StudyConfig(duration=8.,limit_physical=True,
                        stationary_goal_reference=True)
        for code in ("I.3","I.5","II.2","II.4"):
            with self.subTest(code=code):
                rr=simulate("point","a",code,cfg,
                            initial_pose=(0.,0.,-math.pi/4))
                self.assertTrue(evaluate(rr)["success"],msg=(code,rr.failure))
                self.assertLess(float(np.max(np.abs(rr.history["v"]))),1e-5)
                self.assertLess(float(np.max(np.hypot(
                    rr.history["x"],rr.history["y"]))),1e-5)

    def test_lateral_inversions_are_singular_at_exact_goal(self):
        cfg=StudyConfig(duration=6.,stationary_goal_reference=True)
        for code in ("I.4","II.3"):
            with self.subTest(code=code):
                rr=simulate("point","a",code,cfg,initial_pose=(0.,0.,-math.pi/4))
                self.assertEqual(evaluate(rr)["status"],"SINGULAR")
                self.assertFalse(evaluate(rr)["success"])
                self.assertIn("e_x",rr.failure)

    def test_heading_is_required_before_stopping(self):
        cfg=StudyConfig(duration=6.,stationary_goal_reference=True)
        rr=simulate("point","a","II.2",cfg,initial_pose=(0.,0.,-math.pi/4))
        self.assertGreater(rr.stop_time,0.1)
        self.assertGreater(float(rr.fine["heading_distance"][0]),
                           math.radians(cfg.heading_tolerance_deg))
        self.assertAlmostEqual(float(rr.history["v"][-1]),0.0,places=8)
        self.assertAlmostEqual(float(rr.history["omega"][-1]),0.0,places=8)

    def test_open_path_endpoint_can_switch_to_stationary_reference(self):
        pose=(8.,0.,-math.pi/4)
        cfg=StudyConfig(duration=6.,stationary_goal_reference=True)
        rr=simulate("straight","a","II.2",cfg,initial_pose=pose)
        self.assertAlmostEqual(rr.goal_reference_switch_s,0.,places=8)
        self.assertEqual(rr.history["stationary_goal_active"][0],1.)
        self.assertTrue(np.all(rr.history["vR"]==0.0))
        self.assertTrue(np.all(rr.history["omegaR"]==0.0))
        self.assertTrue(evaluate(rr)["success"])
        self.assertLess(float(np.max(np.hypot(rr.history["x"]-8.,rr.history["y"]))),1e-6)

    def test_within_tolerance_position_error_is_not_forcibly_zeroed(self):
        # A small residual offset is inside the tolerance circle, but the
        # original SMC equation is still free to command nonzero v while
        # correcting heading. Only exact XY alignment gives an exact spin.
        cfg=StudyConfig(duration=.04,stationary_goal_reference=True)
        rr=simulate("point","a","II.2",cfg,
                    initial_pose=(.03,-.02,-math.pi/4))
        self.assertAlmostEqual(rr.goal_reference_switch_s,0.)
        self.assertLess(math.hypot(.03,-.02),cfg.pos_tolerance)
        self.assertGreater(abs(float(rr.history["v_cmd"][0])),.005)
        self.assertEqual(float(rr.history["stationary_goal_active"][0]),1.)

    def test_without_endpoint_switch_carrot_still_moves(self):
        cfg=StudyConfig(duration=.05,stationary_goal_reference=False)
        rr=simulate("straight","a","II.2",cfg,initial_pose=(8.,0.,-math.pi/4))
        self.assertTrue(math.isnan(rr.goal_reference_switch_s))
        self.assertEqual(rr.history["stationary_goal_active"][0],0.)
        self.assertAlmostEqual(rr.history["vR"][0],cfg.v_ref)

    def test_stationary_goal_mode_does_not_bypass_circle_lap(self):
        cfg=StudyConfig(duration=.1,stationary_goal_reference=True)
        rr=simulate("circle","a","II.2",cfg,initial_pose=(0.,0.,-math.pi/4))
        self.assertTrue(math.isnan(rr.goal_reference_switch_s))
        self.assertFalse(evaluate(rr)["success"])


if __name__=="__main__":
    unittest.main()
