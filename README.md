# SMC Differential Drive Lab (Python)

An interactive kinematic simulation to compare **4 SMC versions × 4 initial cases × 4 paths**, with sampled path poses, selectable Nav2-inspired carrot selection, tunable path resolution, and optional path-update experiments.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, generally http://localhost:8501.

For the no-UI simulation tests (NumPy required):

```bash
python3 -m unittest discover -s tests -v
```

## Mathematical model

The robot's kinematic center is the controlled point (`c = 0`). The body-frame errors use `eθ = θR − θ`:

\[
\dot e_x=v_R\cos e_\theta-v+\omega e_y,\qquad
\dot e_y=v_R\sin e_\theta-\omega e_x,\qquad
\dot e_\theta=\omega_R-\omega.
\]

The four controllers now restore **continuous boundary-layer SMC switching**:

```text
sat(z) = clamp(z, -1, 1)
angular switching = eta * sat(surface / phi)
longitudinal switching = eta_x * sat(ex / phi_x)  (full versions only)
```

Both switching terms can be disabled with `use_saturation = False`, reproducing the
previous proportional-only controllers exactly. The default parameters are
`eta=0.40 rad/s`, `phi=0.30`, `eta_x=0.25 m/s`, and `phi_x=0.30 m`.
The `phi` boundary-layer is measured in the units of the composite angular sliding variable;
`phi_x` is measured in metres. The saturation function is continuous (not sign switching).
**Actuator velocity and acceleration clipping remain independent** of the SMC saturation.

Define `s = etheta + lambda_y * ey`, `D = 1 + lambda_y * ex`,
`g_x = k_x * ex + eta_x * sat(ex / phi_x)` for the full laws,
`q(s) = k_s * s + eta * sat(s / phi)`.
When switching is disabled, both eta terms are treated as zero.

| Version | Desired linear velocity | Desired angular velocity |
|---|---|---|
| **Truncated: fixed speed** | `v = vR` | `omega = lambda_y*vR*sin(etheta) + q(s)` |
| **Truncated: scaled speed** | `v = max(0, k_rho*rho*cos(alpha))`, zero when `abs(alpha) >= heading_stop` | same truncated omega |
| **Full: one surface (all three)** | `v = vR*cos(etheta) + ey*omega + g_x` | `omega = [omegaR + lambda_y*vR*sin(etheta) - lambda_x*g_x + q(s_all)] / D`; `s_all = s + lambda_x*ex` |
| **Full: two surfaces** | `v = vR*cos(etheta) + ey*omega + g_x` | `omega = [omegaR + lambda_y*vR*sin(etheta) + q(s)] / D`; `s1=ex`, `s2=s` |

For an ideal, feasible, nonsingular reference, the full laws impose
`ex_dot = -k_x*ex - eta_x*sat(ex/phi_x)`. The one-surface full law imposes
`(s_all)_dot = -k_s*s_all - eta*sat(s_all/phi)`; the two-surface full law imposes
`(s2)_dot = -k_s*s2 - eta*sat(s2/phi)`.
These relationships do **not** guarantee global stability or exact tracking of a
robot-dependent PP carrot. The denominator singularity `D=0` and actuator saturation
remain possible. The single-surface law's zero dynamics must still be checked.

## Sampled Nav2 RPP carrot geometry and path resolution

The Python simulation accepts a discrete list of path poses, just as Nav2
RPP receives a `nav_msgs/Path` from a planner. The path density is **not**
a universal setting within RPP: a planner and its postprocessing determine
the pose spacing. In this lab, use the sidebar's **Discrete path resolution**
to set the approximate spacing `path_resolution` (default 0.04 m).
The maximum gap is approximately this value; the actual chords depend on
path geometry and rounding. The separate `dt` controls the simulation
update interval and does not change the planner pose spacing.

**Display discrete path points** draws all sampled planner poses on the
trajectory plot. The pause-frame inspector highlights the *two input
poses* used to bracket the target and displays the prune index and
interpolation fraction.

Carrot modes:
- **Legacy**: continuous forward polyline / circle intersection after
  projecting the robot onto the path. Kept as the original lab baseline.
- **Nav2 Jazzy**: after approximate closest-pose pruning, take the first
  discrete transformed pose whose radial distance from the robot is at
  least the lookahead radius. If this is not the first pose, interpolate
  between it and the previous path pose at the circle boundary. If no
  pose reaches the radius, use the last pose.
- **Nav2 Rolling**: accumulate distances between consecutive discrete
  poses from the start of the approximately pruned path; linearly
  interpolate within the segment where accumulated distance reaches
  the lookahead length. The carrot's *radial* distance generally differs
  from this along-path length.
- **Raw waypoint**: diagnostic mode, **not an official Nav2 algorithm**.
  Snap to the first sampled pose outside the lookahead circle rather than
  interpolating. This exaggerates resolution-induced jumps and provides
  a clear contrast with the Nav2 modes.

The default fixed lookahead is 0.60 m. The optional velocity-scaled
lookahead is based on the previously applied simulated linear speed:
`L = clamp(abs(v) * lookahead_time, min_lookahead_dist, max_lookahead_dist)`.
The closest-pose search window and local path extent are *approximations*
of Nav2 PathHandler and costmap clipping, not an exact ROS 2 pipeline.
The simulation does not implement Nav2's reverse cusp handling, collision
checking, regulated speed reduction, rotate-to-heading, or TF transforms.

### Curvature: distinguish two separate calculations

The existing SMC controllers continue to use the **path tangent and
three-point path curvature** at the carrot:

`vR = nominal_speed`, `omegaR = vR * kappa_path`.

For comparison the reference inspector additionally reports pure-pursuit
steering curvature from the carrot in the robot frame:

`kappa_PP = 2*y_carrot_robot / (x_carrot_robot**2 + y_carrot_robot**2)`.

This is a diagnostic, **not** the SMC controller's angular velocity
command. Sampling and interpolation can change both the carrot position
and the nominal path-curvature estimate near bends and sharp corners.

**Critical model limitation**: the moving, robot-dependent carrot does
not generally satisfy the ideal feasible-reference equations
`dot(xR)=vR*cos(thetaR)`, `dot(yR)=vR*sin(thetaR)`,
`dot(thetaR)=omegaR` used in the SMC Lyapunov derivations. The
simulation's nominal feedforward does not equal the physical carrot
derivatives. Consequently, even an exact reaching-law calculation for
the ideal reference does not directly prove convergence to this carrot.

### Dynamic path update

The optional deterministic replan changes the synthetic path partway
through the simulation. Each controller then selects its carrot from
the newly sampled path, and Nav2-style pruning restarts on the new
path. This is a reproducible stress test, **not** a collision-aware
Nav2 planner or subscription.

Official source used for selecting the carrot:

- Nav2 Jazzy:
  https://api.nav2.org/nav2-jazzy/html/regulated__pure__pursuit__controller_8cpp_source.html
- Nav2 Rolling:
  https://api.nav2.org/nav2-rolling/html/controller__utils_8cpp_source.html

Run the geometry and full simulation tests:

```bash
python3 -m unittest discover -s tests -v
```

## Initial conditions

1. **Aligned** `(dx, dy, dθ)=(0, 0, 0°)`
2. **Lateral offset** `(0, 2 m, 0°)`
3. **Heading offset** `(0, 0, 150°)`
4. **Combined offsets** `(-1.5 m, 2 m, 150°)`

Start offsets use the local tangent/normal frame of the first path pose. The UI allows custom offsets and heading angles, including ±180°.

## Paths

* **Straight:** length-adjustable, zero curvature.
* **Circle:** radius-adjustable, closed loop, `κ=1/R`.
* **Zigzag (sharp rectilinear-style polyline):** only straight legs with instantaneous corners. Choose leg length, number of turns and heading-change angle (90° by default, with adjustable other angles). **No fillet/corner radius**. `zigzag_angle_deg` is a change in heading, not an interior polygon angle.
* **Smooth:** numerically integrated arc-length path using a sinusoidal curvature with separately variable minimum and maximum local radii, plus spatial curvature period. Curvature can change sign, so sign-changing bends are possible.

**Zigzag feasibility note:** geometric curvature is zero on straight legs and **undefined (impulsive) at the sharp corners**. Our PP three-point finite sampling window averages across a corner and yields a finite *effective* curvature and angular feedforward, which depends on the sampling window. This is not a kinematically feasible exact 90°/custom-angle instantaneous turn. For actual robots, smooth the corner or explicitly stop and rotate in place.

## Metrics and output

The app overlays 2D trajectories, allows PP circle inspection and a mid-run path-update experiment, plots `ex`, `ey`, `eθ`, geometric path error, commands, sliding variables and switching components, and displays a comparison table. The settling criterion always uses geometric path distance and path-tangent heading error. Other metrics include RMSE, max error, final error, distance, angular effort, velocity limiting percentage and minimum absolute denominator. Full CSV and configuration JSON exports are available (including sampled curvature, carrot radial distance, fallback flags, reference revision, and measured target rates). Batch mode executes 64 combinations, with failed/singular cases clearly labeled. You can save single comparisons within Streamlit session state and export them to JSON.

## Limitations and scope

This models ideal differential-drive **kinematics**, not Gazebo, ROS 2, Nav2, wheel-slip, drivetrain dynamics, motor PID or state-estimation error. All variants use the **same** reference and physical velocity/acceleration clamps for a fair comparison. If `allow_reverse` is false, velocity commands are clamped to forward-only. Low-level acceleration limiting starts from zero speed, which introduces transient tracking error. Path RMSE is based on closest geometric path distance, not reference pose distance.

The one-surface full controller guarantees only convergence of its **combined** sliding variable in the ideal nonsingular unsaturated model; it does not by itself establish that all three individual errors converge. Avoid comparing `s=0` with `ex=ey=eθ=0` without analyzing the zero dynamics.

## Phase portraits (Streamlit)

The **Phase portraits** tab plots sampled controller trajectories in state/error
space, rather than against time. Select a plane to compare all enabled controllers:

- `ey` versus `eθ` (lateral and heading error; default)
- `ex` versus `ey` (longitudinal and lateral error)
- `eθ` versus observed `deθ/dt`
- angular sliding surface `s` versus observed `ds/dt` (with the `±phi` boundary layer)
- `ex` versus observed `dex/dt`

The full **one-surface** controller uses `s1 = eθ + lambda_y*ey + lambda_x*ex`;
other variants use `s2 = eθ + lambda_y*ey`. Phase plots mark starts, ends,
and optional arrows showing motion through the plane. They split at path updates
and heading wrap discontinuities. Numerical derivatives unwrap heading first,
and omit finite differences across the exact replanning boundary. A dashed
`ds/dt = -ks*s - eta*sat(s/phi)` curve may be displayed for comparison, but
is an **ideal reaching-law prediction**, not a valid stability conclusion for
a robot-dependent PP carrot. Convergence of the angular surface to zero does
not imply that geometric path tracking or all three pose errors converge.

## Mathematical derivations (LaTeX)

The [sliding-surface derivations](docs/smc_math.tex) develop the
robot-frame tracking errors through second order and analyze three single-error
surfaces, three coupled-pair surfaces with a derivative condition on the remaining
error, and one all-error coupled surface. They distinguish solvable velocity laws,
singular or underdetermined cases, Lyapunov output decay, and internal zero dynamics.
This is a mathematics-only reference; it does not alter the lab controllers.
