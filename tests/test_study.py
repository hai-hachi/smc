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
    def test_sta_first_order_surfaces_and_independent_memory(self):
        from smc_lab.study import _sta_reaching
        cfg=StudyConfig(super_twisting=True,sta_a1=2.,sta_b1=1.3,sta_a2=3.,sta_b2=.7)
        ref=_reference(make_path("straight"),35,cfg.v_ref)
        for name in ("II.2","II.3","II.4"):
            with self.subTest(controller=name):
                mem=_CommandMemory()
                pose=(0.,.2,.4)
                for tick in range(2):
                    old1,old2=mem.sta_z1,mem.sta_z2
                    q=controller_command(name,cfg,pose,0.,0.,ref,mem,cfg.control_dt)
                    ex,ey,eth=q["ex"],q["ey"],q["eth"]
                    v,w=q["v_cmd"],q["w_cmd"]
                    dx=ref.v*math.cos(eth)-v+w*ey
                    dy=ref.v*math.sin(eth)-w*ex
                    dh=ref.omega-w
                    ds1,ds2=((dx,dh+cfg.lam*dy) if name=="II.2" else
                             (dy,dh+cfg.lam*dx) if name=="II.3" else (dh,dy+cfg.mu*dx))
                    self.assertAlmostEqual(ds1,-_sta_reaching(q["s1"],cfg.sta_a1,old1),places=9)
                    self.assertAlmostEqual(ds2,-_sta_reaching(q["s2"],cfg.sta_a2,old2),places=9)
                    self.assertAlmostEqual(ds1,q["reach1_cmd"],places=9)
                    self.assertAlmostEqual(ds2,q["reach2_cmd"],places=9)
                    self.assertAlmostEqual(mem.sta_z1,old1+cfg.control_dt*cfg.sta_b1*math.copysign(1,q["s1"]))
                    self.assertAlmostEqual(mem.sta_z2,old2+cfg.control_dt*cfg.sta_b2*math.copysign(1,q["s2"]))

    def test_sta_all_six_and_limit_hold(self):
        cfg=StudyConfig(super_twisting=True,limit_physical=True)
        ref=_reference(make_path("straight"),35,cfg.v_ref)
        for name in CONTROLLERS:
            with self.subTest(controller=name):
                mem=_CommandMemory(sta_hold=True)
                q=controller_command(name,cfg,(0.,.2,.4),0.,0.,ref,mem,cfg.control_dt)
                self.assertTrue(math.isfinite(q["v_cmd"]))
                self.assertTrue(math.isfinite(q["w_cmd"]))
                self.assertEqual((mem.sta_z1,mem.sta_z2),(0.,0.))
                mem.sta_hold=False
                q=controller_command(name,cfg,(0.,.2,.4),0.,0.,ref,mem,cfg.control_dt)
                self.assertTrue(math.isfinite(q["reach1_cmd"]))
                self.assertTrue(math.isfinite(q["reach2_cmd"]))
                self.assertNotEqual((mem.sta_z1,mem.sta_z2),(0.,0.))

    def test_sta_stationary_nonzero_heading_equilibrium_is_unchanged(self):
        cfg=StudyConfig(super_twisting=True,lam=5.)
        from smc_lab.study import Ref
        # Robot heading -0.5 rad, goal at body coordinates (0,-0.1).
        ref=Ref(0,-.1*math.sin(.5),-.1*math.cos(.5),0.,0.,0.,0.)
        q=controller_command("II.2",cfg,(0.,0.,-.5),0.,0.,ref,_CommandMemory(),cfg.control_dt)
        self.assertAlmostEqual(q["s2"],0.,places=12)
        self.assertAlmostEqual(q["w_cmd"],0.,places=7)

    def test_sta_config_validation_and_point_run(self):
        with self.assertRaises(ValueError):
            StudyConfig(super_twisting=True,reaching_saturation=True).validate()
        with self.assertRaises(ValueError):
            StudyConfig(sta_a1=0).validate()
        cfg=StudyConfig(super_twisting=True,lam=5.,duration=6.,limit_physical=True)
        run=simulate("point","b","II.2",cfg)
        self.assertFalse(run.failure)
        self.assertTrue(np.all(np.isfinite(run.history["omega_cmd"])))
        self.assertEqual(len(run.history["sta_z1"]),len(run.history["t"]))
        self.assertLessEqual(np.max(np.abs(run.history["omega"])),2*WHEEL_MAX_MPS/.42+1e-8)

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