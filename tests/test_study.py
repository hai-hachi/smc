"""Regression and semantics tests for six-tab SMC study engine."""
import math
import unittest
import numpy as np

from smc_lab.study import (
    PATHS, STARTS, CONTROLLERS, SURFACES, StudyConfig, _CommandMemory,
    _carrot_index, _reference, _rk4_step, WHEEL_ACCEL_MAX, WHEEL_BASE_M,
    WHEEL_MAX_MPS, SingularController, controller_command, cumulative_rmse,
    evaluate, make_path, simulate, start_pose, wrap,
)


class StudyGeometryTests(unittest.TestCase):
    def test_five_paths_have_five_centimeter_or_finer_spacing(self):
        for name in PATHS:
            with self.subTest(path=name):
                p=make_path(name)
                if name=="point":
                    self.assertEqual(len(p.xy),1)
                    self.assertEqual(p.length,0)
                else:
                    lengths=np.linalg.norm(np.diff(p.xy,axis=0),axis=1)
                    self.assertLessEqual(max(lengths),0.05+1e-8)
                    self.assertGreater(min(lengths),1e-8)
                    self.assertTrue(np.all(np.diff(p.arc)>0))
                    self.assertGreater(len(p.xy),100)
                    self.assertTrue(np.all(np.isfinite(p.kappa)))

    def test_only_circle_is_closed_and_returns_to_start(self):
        p=make_path("circle")
        self.assertTrue(p.closed)
        np.testing.assert_allclose(p.xy[0],p.xy[-1],atol=1e-7)
        self.assertAlmostEqual(wrap(p.yaw[-1]-p.yaw[0]),0.,places=8)
        for name in ("point","straight","rectilinear","sine"):
            self.assertFalse(make_path(name).closed)

    def test_rectilinear_open_step_geometry_and_corner_curvature(self):
        p=make_path("rectilinear")
        vertices=np.array([[0.,0.],[2.,0.],[2.,2.],[4.,2.],[4.,0.],[6.,0.]])
        self.assertFalse(p.closed)
        np.testing.assert_allclose(p.xy[0],vertices[0])
        np.testing.assert_allclose(p.xy[-1],vertices[-1])
        self.assertAlmostEqual(p.length,10.,places=6)
        self.assertAlmostEqual(wrap(p.yaw[-1]),0.,places=8)
        for vertex in vertices:
            self.assertLess(float(np.min(np.linalg.norm(p.xy-vertex,axis=1))),1e-6)
        i=int(np.argmin(np.linalg.norm(p.xy-np.array([2.,0.]),axis=1)))
        self.assertAlmostEqual(p.kappa[i],math.sqrt(2)/.05,delta=1e-4)

    def test_circle_curvature_and_start_pose(self):
        p=make_path("circle")
        self.assertAlmostEqual(float(np.median(p.kappa[:-1])),0.5,delta=1e-2)
        self.assertAlmostEqual(p.yaw[0],0,places=6)

    def test_offsets_are_relative_to_initial_heading(self):
        for name in PATHS:
            p=make_path(name)
            p0x,p0y=p.xy[0]
            yaw=float(p.yaw[0])
            for case,(dx,dy,dt) in STARTS.items():
                x,y,theta=start_pose(p,case)
                local_x=math.cos(yaw)*(x-p0x)+math.sin(yaw)*(y-p0y)
                local_y=-math.sin(yaw)*(x-p0x)+math.cos(yaw)*(y-p0y)
                self.assertAlmostEqual(local_x,dx,places=6)
                self.assertAlmostEqual(local_y,dy,places=6)
                self.assertAlmostEqual(wrap(theta-yaw),wrap(math.radians(dt)),places=6)

    def test_discrete_carrot_snaps_to_a_path_pose(self):
        p=make_path("straight")
        i=_carrot_index(p,0.,0.,0,0.6)
        self.assertIn(i,(12,13))
        self.assertGreaterEqual(math.dist(p.xy[i],(0.,0.)),0.6-1e-10)
        self.assertAlmostEqual(_reference(p,i,0.3).v,0.3,places=6)

    def test_point_has_stationary_nominal_reference(self):
        p=make_path("point")
        r=_reference(p,0,0.3)
        self.assertEqual((r.v,r.omega,r.curvature),(0.,0.,0.))


class ControllerEquationTests(unittest.TestCase):
    def test_exact_six_labels(self):
        self.assertEqual(CONTROLLERS,("I.3","I.4","I.5","II.2","II.3","II.4"))
        self.assertEqual(set(SURFACES),set(CONTROLLERS))

    def test_ii2_reaching_laws_are_algebraically_enforced_before_limits(self):
        c=StudyConfig()
        ref=_reference(make_path("circle"),33,c.v_ref)
        pose=(1.,-0.25,.4)
        v,w=.2,-.1
        z=controller_command("II.2",c,pose,v,w,ref,_CommandMemory(),c.control_dt)
        ex,ey,eth=z["ex"],z["ey"],z["eth"]
        dedx=ref.v*math.cos(eth)-z["v_cmd"]+z["w_cmd"]*ey
        dedy=ref.v*math.sin(eth)-z["w_cmd"]*ex
        dedth=ref.omega-z["w_cmd"]
        self.assertAlmostEqual(dedx,-c.k_x*ex,places=10)
        self.assertAlmostEqual(dedth+c.lam*dedy,-c.k_s*(eth+c.lam*ey),places=10)

    def test_ii4_reaching_laws_are_algebraically_enforced_before_limits(self):
        c=StudyConfig()
        ref=_reference(make_path("straight"),35,c.v_ref)
        z=controller_command("II.4",c,(0.,.2,.4),.1,.2,ref,_CommandMemory(),c.control_dt)
        ex,ey,eth=z["ex"],z["ey"],z["eth"]
        dx=ref.v*math.cos(eth)-z["v_cmd"]+z["w_cmd"]*ey
        dy=ref.v*math.sin(eth)-z["w_cmd"]*ex
        dth=ref.omega-z["w_cmd"]
        self.assertAlmostEqual(dth,-c.k_theta*eth,places=9)
        self.assertAlmostEqual(dy+c.mu*dx,-c.k_s*(ey+c.mu*ex),places=9)

    def test_singular_designs_reject_zero_longitudinal_error(self):
        c=StudyConfig()
        ref=_reference(make_path("straight"),0,0.3)
        # At (0,-1,0), e_x=0 exactly, e_y=1.
        for name in ("I.4","II.3"):
            with self.subTest(controller=name):
                with self.assertRaisesRegex(SingularController,"e_x"):
                    controller_command(name,c,(0.,-1.,0.),0.,0.,ref,_CommandMemory(),c.control_dt)

    def test_no_silent_denominator_regularization(self):
        c=StudyConfig(lam=2.)
        ref=_reference(make_path("straight"),0,0.3)
        # e_x = -0.5 => D=0
        for name in ("I.3","II.2"):
            with self.subTest(controller=name):
                with self.assertRaisesRegex(SingularController,"D ="):
                    controller_command(name,c,(0.5,0.,0.),0.,0.,ref,_CommandMemory(),c.control_dt)

    def test_saturated_reaching_matches_algebraic_ii2_and_ii4(self):
        from smc_lab.study import _reaching_term
        c=StudyConfig(reaching_saturation=True,eta1=.5,eta2=.9,
                      phi1=.25,phi2=.4)
        r=_reference(make_path("straight"),24,c.v_ref)
        pose=(-.5,.25,.35)
        for name in ("II.2","II.4"):
            z=controller_command(name,c,pose,.2,-.1,r,_CommandMemory(),c.control_dt)
            ex,ey,eth=z["ex"],z["ey"],z["eth"]
            exdot=r.v*math.cos(eth)-z["v_cmd"]+z["w_cmd"]*ey
            eydot=r.v*math.sin(eth)-z["w_cmd"]*ex
            ethdot=r.omega-z["w_cmd"]
            if name=="II.2":
                R1,_=_reaching_term(ex,c.k_x,c.eta1,c.phi1,True)
                R2,_=_reaching_term(eth+c.lam*ey,c.k_s,c.eta2,c.phi2,True)
                self.assertAlmostEqual(exdot,-R1,places=9)
                self.assertAlmostEqual(ethdot+c.lam*eydot,-R2,places=9)
            else:
                R1,_=_reaching_term(eth,c.k_theta,c.eta1,c.phi1,True)
                R2,_=_reaching_term(ey+c.mu*ex,c.k_s,c.eta2,c.phi2,True)
                self.assertAlmostEqual(ethdot,-R1,places=9)
                self.assertAlmostEqual(eydot+c.mu*exdot,-R2,places=9)

    def test_saturated_reaching_term_and_i3_total_derivative(self):
        from smc_lab.study import _reaching_term
        r,dr=_reaching_term(.05,2.,.6,.2,True)
        self.assertAlmostEqual(r,.1+.15)
        self.assertAlmostEqual(dr,2.+.6/.2)
        r,dr=_reaching_term(.5,2.,.6,.2,True)
        self.assertAlmostEqual(r,1.6)
        self.assertAlmostEqual(dr,2.)
        ref=_reference(make_path("straight"),30,.3)
        c=StudyConfig(reaching_saturation=True,eta1=.3,eta2=.4)
        z=controller_command("I.3",c,(-.7,.1,.3),.1,-.05,ref,_CommandMemory(),.01)
        self.assertTrue(math.isfinite(z["vdot_cmd"]))
        self.assertTrue(math.isfinite(z["w_cmd"]))

    def test_guarded_singularity_requires_motor_limits(self):
        with self.assertRaisesRegex(ValueError,"requires physical"):
            StudyConfig(ignore_singularity=True).validate()
        self.assertFalse(StudyConfig().ignore_singularity)
        c=StudyConfig(ignore_singularity=True,limit_physical=True)
        ref=_reference(make_path("straight"),0,.3)
        for name in ("I.3","I.4","II.2","II.3"):
            with self.subTest(controller=name):
                x=.5 if name in ("I.3","II.2") else 0.
                memory=_CommandMemory()
                z=controller_command(name,c,(x,-1.,0.),0.,0.,ref,memory,c.control_dt)
                self.assertTrue(math.isfinite(z["v_cmd"]))
                self.assertTrue(math.isfinite(z["w_cmd"]))
                self.assertGreater(memory.regularizations,0)

    def test_singularity_override_records_events_in_sim(self):
        cfg=StudyConfig(duration=.1,limit_physical=True,ignore_singularity=True, singular_guard=.5)
        run=simulate("straight","c","II.3",cfg)
        self.assertFalse(run.failure)
        self.assertGreater(run.regularization_events,0)
        self.assertEqual(evaluate(run)["regularization_events"],run.regularization_events)

    def test_rk4_with_equal_wheel_accelerations(self):
        z=(0.,0.,0.,0.,0.)
        for _ in range(1000):
            z=_rk4_step(z,.2,.2,.001)
        self.assertAlmostEqual(z[0],.1,places=6)
        self.assertAlmostEqual(z[1],0.,places=6)
        self.assertAlmostEqual(z[2],0.,places=6)
        self.assertAlmostEqual(z[3],.2,places=6)
        self.assertAlmostEqual(z[4],.2,places=6)


class SimulationEvaluationTests(unittest.TestCase):
    def test_run_all_six_short_and_1ms_history(self):
        cfg=StudyConfig(duration=.5)
        for name in CONTROLLERS:
            with self.subTest(name=name):
                r=simulate("straight","a",name,cfg)
                self.assertGreater(len(r.fine["goal_distance"]),1)
                self.assertLessEqual(len(r.fine["goal_distance"]),501)
                self.assertAlmostEqual(r.history["t"][1]-r.history["t"][0],.02)
                self.assertTrue(np.all(np.isfinite(r.fine["integral_e2"])))
                self.assertTrue(np.all(np.diff(r.fine["integral_e2"])>=-1e-9))
                self.assertIn(evaluate(r)["status"],("SUCCESS","SINGULAR","FAILED","TIMEOUT"))

    def test_success_time_is_first_goal_entry_and_excludes_future_error(self):
        r=simulate("straight","a","II.2",StudyConfig(duration=25.))
        m=evaluate(r)
        self.assertTrue(m["success"])
        self.assertLess(m["success_s"],25.)
        self.assertAlmostEqual(m["rmse_m"]**2*m["settling_s"],
                               m["ise_m2s"],delta=5e-5)
        self.assertAlmostEqual(r.stop_time,m["settling_s"],delta=r.config.dt)
        self.assertLessEqual(m["final_goal_error_m"],r.config.pos_tolerance+1e-5)

    def test_tolerance_reevaluation_does_not_mutate_simulation(self):
        r=simulate("straight","a","II.2",StudyConfig(duration=25.))
        fine_before=r.fine["integral_e2"].copy()
        loose=evaluate(r,.4,20.)
        tight=evaluate(r,.05,3.)
        self.assertLessEqual(loose["success_s"],tight["success_s"] if tight["success"] else math.inf)
        np.testing.assert_array_equal(r.fine["integral_e2"],fine_before)

    def test_closed_loop_cannot_succeed_without_one_lap(self):
        r=simulate("circle","a","II.2",StudyConfig(duration=2.))
        # Even absurdly permissive goal tolerances cannot register a completed lap.
        m=evaluate(r,100.,180.)
        self.assertFalse(m["success"])
        self.assertLess(r.fine["progress"][-1],r.path_data.length*.985)

    def test_failed_or_singular_runs_keep_partial_rmse(self):
        r=simulate("straight","c","I.4",StudyConfig(duration=6.))
        m=evaluate(r)
        self.assertEqual(m["status"],"SINGULAR")
        self.assertGreater(m["rmse_m"],0.)
        self.assertTrue(math.isnan(m["success_s"]))
        self.assertTrue(r.failure)

    def test_point_case_uses_distance_to_goal_instead_of_path_projection(self):
        cfg=StudyConfig(duration=.2)
        r=simulate("point","a","II.2",cfg)
        self.assertAlmostEqual(r.fine["goal_distance"][0],1.0,places=6)
        _,rmse=cumulative_rmse(r)
        self.assertAlmostEqual(rmse[0],1.0,places=6)

    def test_physical_velocity_acceleration_toggle_is_off_by_default(self):
        self.assertFalse(StudyConfig().limit_physical)
        with self.assertRaises(ValueError):
            StudyConfig(limit_physical="no").validate()
        free=_rk4_step((0.,0.,0.,0.,0.),100.,100.,.01,False)
        limited=_rk4_step((0.,0.,0.,0.,0.),100.,100.,.01,True)
        self.assertGreater(free[3],WHEEL_MAX_MPS)
        self.assertLessEqual(limited[3],WHEEL_MAX_MPS+1e-12)

    def test_unlimited_and_limited_wheel_envelope_in_sim(self):
        cfg=StudyConfig(duration=.3)
        free=simulate("straight","b","II.2",cfg)
        limited=simulate("straight","b","II.2",
                         StudyConfig(duration=.3,limit_physical=True))
        self.assertTrue(np.all(free.history["limited"]==0))
        self.assertLessEqual(float(np.max(abs(limited.history["wheel_l"]))),
                             WHEEL_MAX_MPS+1e-7)
        self.assertLessEqual(float(np.max(abs(limited.history["wheel_r"]))),
                             WHEEL_MAX_MPS+1e-7)

    def test_e_starts_at_origin_facing_backwards(self):
        self.assertEqual(STARTS["e"],(0.,0.,180.))

    def test_initial_heading_to_carrot_then_approach(self):
        for physical in (False,True):
            with self.subTest(physical=physical):
                cfg=StudyConfig(duration=5.,initial_heading=True,limit_physical=physical)
                run=simulate("straight","e","II.2",cfg)
                h=run.history
                active=h["initial_active"].astype(bool)
                self.assertTrue(active[0])
                self.assertTrue(np.any(~active))
                first_main=int(np.flatnonzero(~active)[0])
                self.assertFalse(np.any(active[first_main:]))
                np.testing.assert_allclose(h["v_cmd"][active],0.)
                np.testing.assert_allclose(h["x"][active],0.,atol=1e-8)
                np.testing.assert_allclose(h["y"][active],0.,atol=1e-8)
                self.assertTrue(np.all(np.isnan(h["s1"][active])))
                self.assertLessEqual(abs(h["etheta"][first_main]),
                                     math.radians(cfg.initial_heading_tolerance_deg)+.03)
                self.assertGreater(h["x"][-1],.01)
                self.assertFalse(run.failure)

    def test_initial_heading_uses_bearing_not_tangent(self):
        cfg=StudyConfig(duration=.1,initial_heading=True)
        h=simulate("point","b","II.2",cfg).history
        expected=math.atan2(-1.,2.)-math.radians(-5.)
        self.assertAlmostEqual(h["s_initial"][0],expected)
        self.assertAlmostEqual(h["omega_cmd"][0],cfg.k_initial*expected)

    def test_initial_heading_shared_and_coincident_carrot(self):
        cfg=StudyConfig(duration=.1,initial_heading=True)
        for name in CONTROLLERS:
            h=simulate("straight","e",name,cfg).history
            self.assertTrue(h["initial_active"][0],name)
        cfg=StudyConfig(duration=3.,initial_heading=True,terminal_heading=True)
        run=simulate("point","e","II.3",cfg)
        self.assertFalse(np.any(run.history["initial_active"]))
        self.assertTrue(run.history["terminal_active"][0])
        self.assertTrue(evaluate(run)["success"])

    def test_initial_heading_validation_and_disabled(self):
        self.assertFalse(StudyConfig().initial_heading)
        for kwargs in ({"initial_heading":"yes"},{"k_initial":0.},{"initial_heading_tolerance_deg":0.}):
            with self.assertRaises(ValueError):
                StudyConfig(**kwargs).validate()
        h=simulate("straight","a","II.2",StudyConfig(duration=.1)).history
        self.assertFalse(np.any(h["initial_active"]))
        self.assertTrue(np.all(np.isnan(h["s_initial"])))

    def test_terminal_heading_command_and_validation(self):
        from smc_lab.study import terminal_heading_command
        self.assertFalse(StudyConfig().terminal_heading)
        cfg=StudyConfig(terminal_heading=True,k_h=3.)
        for initial in (-.5,.5):
            v,w,s=terminal_heading_command(initial,0.,cfg)
            self.assertEqual(v,0.)
            self.assertAlmostEqual(s,-initial)
            self.assertAlmostEqual(w,-3.*initial)
        for kwargs in ({"terminal_heading":"yes"},{"k_h":0.},{"k_h":math.nan}):
            with self.assertRaises(ValueError):
                StudyConfig(**kwargs).validate()

    def test_terminal_heading_point_b_regression(self):
        from dataclasses import replace
        cfg=StudyConfig(duration=15.,lam=5.,k_s=10.,k_x=1.2,
                        reaching_saturation=True,eta1=.2,eta2=.2,
                        phi1=.15,phi2=.15,limit_physical=True)
        baseline=simulate("point","b","II.2",cfg)
        self.assertFalse(evaluate(baseline)["success"])
        self.assertFalse(np.any(baseline.history["terminal_active"]))
        enabled=simulate("point","b","II.2",replace(cfg,terminal_heading=True))
        self.assertTrue(evaluate(enabled)["success"],enabled.failure)
        h=enabled.history
        active=h["terminal_active"].astype(bool)
        self.assertTrue(np.any(active))
        np.testing.assert_allclose(h["v_cmd"][active],0.)
        self.assertTrue(np.all(np.isnan(h["s1"][active])))
        self.assertTrue(np.all(np.isnan(h["s2"][active])))
        self.assertGreater(np.max(np.abs(h["omega_cmd"][active])),.1)
        self.assertLessEqual(np.max(np.abs(h["wheel_l"])),WHEEL_MAX_MPS+1e-7)
        self.assertLessEqual(np.max(np.abs(h["wheel_r"])),WHEEL_MAX_MPS+1e-7)
        self.assertLessEqual(h["goal_distance"][-1],cfg.pos_tolerance)

    def test_terminal_heading_shared_by_all_six_controllers(self):
        cfg=StudyConfig(duration=3.,pos_tolerance=1.1,
                        terminal_heading=True,limit_physical=False)
        for name in CONTROLLERS:
            with self.subTest(controller=name):
                # Point/c begins inside radius with 15-degree heading error.
                run=simulate("point","c",name,cfg)
                self.assertTrue(evaluate(run)["success"],run.failure)
                self.assertTrue(run.history["terminal_active"][0])
                np.testing.assert_allclose(run.history["goal_distance"],1.,atol=1e-9)

    def test_terminal_heading_respects_closed_lap(self):
        cfg=StudyConfig(duration=.15,pos_tolerance=100.,terminal_heading=True)
        run=simulate("circle","a","II.2",cfg)
        self.assertFalse(np.any(run.history["terminal_active"]))
        self.assertFalse(evaluate(run)["success"])

    def test_terminal_stop_sets_requested_and_actual_velocities_to_zero(self):
        cfg=StudyConfig(duration=25.,limit_physical=False)
        run=simulate("straight","a","II.2",cfg)
        m=evaluate(run)
        self.assertTrue(m["success"])
        self.assertTrue(math.isfinite(run.stop_time))
        for key in ("v","omega","v_cmd","omega_cmd","wheel_l","wheel_r"):
            self.assertAlmostEqual(float(run.history[key][-1]),0.,places=8,msg=key)
        self.assertAlmostEqual(run.stop_time,float(run.history["t"][-1]),places=8)
        self.assertAlmostEqual(m["ise_m2s"],m["settling_s"]*m["rmse_m"]**2,
                               delta=5e-5)

    def test_stop_rule_requires_heading_and_one_lap(self):
        cfg=StudyConfig(duration=.15,pos_tolerance=100.,
                        heading_tolerance_deg=180.)
        run=simulate("circle","a","II.2",cfg)
        self.assertTrue(math.isnan(run.stop_time))
        self.assertFalse(evaluate(run)["success"])

    def test_no_endpoint_slowdown_in_reference(self):
        for path_type in ("straight","rectilinear","circle","sine"):
            path=make_path(path_type)
            for idx in (0,len(path.xy)//2,len(path.xy)-1):
                self.assertAlmostEqual(_reference(path,idx,0.3).v,0.3)


if __name__=="__main__":
    unittest.main()