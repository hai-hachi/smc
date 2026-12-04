"""Mathematical geometry tests for Streamlit sliding-manifold overlays."""
import math
import unittest

from smc_lab.manifolds import projected_manifold, saturation_bands
from smc_lab.study import StudyConfig,simulate


class SurfaceManifoldTests(unittest.TestCase):
    def test_projected_s2_is_an_exact_zero_surface_for_all_six(self):
        lam=2.7;mu=1.4
        for controller in ("I.3","I.4","I.5","II.2","II.3","II.4"):
            p=projected_manifold(controller,lam,mu)
            for x in (-2.0,-0.2,0.0,0.5,2.0):
                y=p.slope*x
                if controller in ("I.3","II.2","I.4","II.3"):
                    error=y+lam*x
                elif controller=="I.5":
                    error=x+mu*y
                else:
                    error=y+mu*x
                self.assertAlmostEqual(error,0.0,places=10,msg=controller)
                self.assertAlmostEqual(p.y_coefficient*(y-p.slope*x),0.,places=10)
                # Exact projected saturation boundaries: s2=+-phi2.
                for sign in (-1.,1.):
                    yedge=p.slope*x+sign*0.35/abs(p.y_coefficient)
                    self.assertAlmostEqual(
                        abs(p.y_coefficient*(yedge-p.slope*x)),0.35,places=10)
                self.assertEqual(p.y_degrees,controller in ("I.3","II.2","I.4","II.3"))

    def test_surface_bands_are_only_visible_with_saturation(self):
        self.assertIsNone(saturation_bands(False,0.2,0.7))
        self.assertEqual(saturation_bands(True,0.2,0.7),
                         ((-0.2,0.2),(-0.7,0.7)))
        with self.assertRaisesRegex(ValueError,"positive"):
            saturation_bands(True,0.0,0.7)

    def test_position_inside_but_heading_outside_does_not_stop(self):
        cfg=StudyConfig(duration=0.05,pos_tolerance=1.1,heading_tolerance_deg=5.)
        # Case e: (-1,0) is INSIDE the 1.1m goal circle, but heading is 180deg.
        run=simulate("point","e","II.4",cfg)
        self.assertLessEqual(float(run.fine["goal_distance"][0]),cfg.pos_tolerance)
        self.assertGreater(float(run.fine["heading_distance"][0]),
                           math.radians(cfg.heading_tolerance_deg))
        self.assertNotEqual(run.stop_time,0.0)
        self.assertGreater(float(run.history["t"][-1]),0.0)

    def test_both_position_and_heading_inside_stop_immediately(self):
        cfg=StudyConfig(duration=0.05,pos_tolerance=1.1,heading_tolerance_deg=5.)
        run=simulate("point","a","II.4",cfg)
        self.assertEqual(run.stop_time,0.0)
        self.assertEqual(float(run.history["v"][-1]),0.0)
        self.assertEqual(float(run.history["omega"][-1]),0.0)


if __name__=="__main__":
    unittest.main()
