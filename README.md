# SMC Differential-Drive Control Study

A reproducible six-controller study for the mathematical designs in [`docs/smc_math.tex`](docs/smc_math.tex). The Streamlit app implements **25 path/initial-pose experiments**, sampled **5 cm** reference paths, **1 ms RK4** motion integration, goal-based success metrics, linked trajectory/carrot inspection, and a **25 × 6 color-coded T_s / RMSE / ISE matrix**, including failed runs.

## Start the lab

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Run the new study engine tests:

```bash
python3 -m unittest discover -s tests -p 'test_study.py' -v
```

The earlier `smc_lab/core.py` and `smc_lab/phase.py` are retained for compatibility with their existing tests, but the redesigned Streamlit application runs `smc_lab/study.py`. The optional Numba JIT accelerates the 1 ms simulation loops; the same physics equations work without it, albeit more slowly.

## Optional initial heading SMC

The independent **Initial heading SMC** toggle defaults OFF. On startup the
robot selects the normal discrete lookahead carrot and commands v=0 and
omega=k_initial*wrap(atan2(y_C-y,x_C-x)-theta). This is the line-of-sight
bearing, not the carrot tangent. Default gain is 3.0 and the independent
initial heading tolerance is 5 degrees. Once within tolerance, command zero
rotation and, with physical limits enabled, wait for the wheels to stop;
then activate the original controller once. This stage is not retriggered at
later carrot changes. The same wheel-space limits apply throughout.

If the carrot coincides with the robot, the bearing is undefined and initial
alignment is skipped. If the terminal heading mode is enabled and the final
position/lap gate is already met, terminal alignment takes priority.
History exports include initial_active and s_initial; the velocity and
surface plots distinguish initial, approach and terminal modes. Existing
configuration files without these fields default to initial alignment OFF.

## Optional terminal heading SMC

Under **Terminal heading SMC**, enable the checkbox and set the independent
gain k_h (default 3.0). Default OFF preserves the original six designs.
Once the robot enters the final position radius (and completes the required
lap for a closed path), the next control tick hard-switches to the stationary
final pose and commands

    s_h = wrap(theta_goal - theta)
    v_cmd = 0
    omega_cmd = k_h * s_h

The original two sliding surfaces are not enforced while this mode is active.
The existing wheel speed and acceleration limiter still applies when enabled;
if disabled, the commands take effect immediately. If residual translation
takes the robot outside the radius, the original controller resumes, with its
integrated velocities initialized from actual chassis velocities. The existing
pose-tolerance stop gate and immediate final stop are unchanged for baseline
comparison; this is not a new braking or velocity-settling design.

The trajectory inspector labels the active mode, velocity plots shade terminal
intervals, and surface plots show s_h separately. Exported histories include
terminal_active and s_h; old configuration JSON files default to OFF.
This assists heading alignment only after position arrival, not convergence
from cases where the original SMC cannot reach the position radius.

## Six tabs

1. **Experiments** — A five-start-pose diagram above the 5 × 5 checkbox matrix; six renamed controller selections; surface/reaching gains; run selected cases or all 150 combinations.
2. **Path & Carrot** — Inspect 5 cm points, carrot and curvature neighbors, lookahead circle and nominal reference rates with a linked history slider. Stable Plotly views preserve zoom while scrubbing.
3. **Trajectory Inspector** — Equal-scale overlay of the six trajectories, thinner direction arrows at the time-linked robot, goal radius, T_s / RMSE / ISE. Path and initial position have separate dropdowns.
4. **Controller Analysis** — Gridded error/velocity/surface histories, singularity guards, and phase portraits with independent, equal or custom aspect ratios, zoom/pan and Autoscale. Exact controller-specific s2=0 lines, both sliding surfaces s1=0/s2=0 and their intersection (0,0), and saturation boundaries (when enabled) are overlaid. All plots show the current slider-linked point; red ideal rates reflect the selected reaching law.
5. **RMSE & Convergence** — Goal distance, signed cross-track zone, cumulative RMSE, cumulative ISE, and settling time T_s (first valid terminal arrival). No common-time RMSE.
6. **Final Summary** — Every one of 25 × 6 cells is split into three colored T_s/RMSE/ISE boxes; failed and unfinished runs retain partial scores with explicit status. Interactive selection grid opens the inspected run; rankings prioritize success count then T_s, RMSE, ISE.

### Simulated paths

| Path | Geometric target | Success condition |
|---|---|---|
| Point | Stationary pose `(0,0,0)` | Distance and heading within tolerance |
| Straight | 8 m open segment | Final endpoint/heading within tolerance |
| Rectilinear | Open stepped line (0,0)→(2,0)→(2,2)→(4,2)→(4,0)→(6,0) | Final endpoint (6,0) and heading 0° within tolerance |
| Circle | Radius 2 m, one complete loop | One lap and return to starting pose/heading |
| Sine | 8 m in x with 0.75 m sinusoidal amplitude | Final endpoint/heading within tolerance |

All nonpoint reference poses have adjacent chord spacing **≤ 0.05 m**. The sampling step is independent of both the controller and the physics timestep. The discrete waypoint at the *first forward* path point outside the robot's lookahead radius is the carrot. **The carrot itself is not interpolated**; this deliberately tests how discrete path points affect tracking. The screenshot inspector shows the neighbor samples used in the curvature estimate.

### Starting offsets

The five offsets are expressed in the initial **path-tangent frame**, not fixed world axes.

| Case | Local x | Local y | Heading offset |
|---|---:|---:|---:|
| a | -1.0 m | 0.0 m | 0° |
| b | -2.0 m | +1.0 m | -5° |
| c | 0.0 m | +1.0 m | +15° |
| d | -2.0 m | -1.0 m | -135° |
| e | 0.0 m | 0.0 m | 180° |

## Reference: what is and is not RPP

The sample path's three-point signed circumcircle curvature is

\[
\kappa_i=\frac{2[(P_i-P_{i-1})\times(P_{i+1}-P_{i-1})]}
{\|P_i-P_{i-1}\|\,\|P_{i+1}-P_i\|\,\|P_{i+1}-P_{i-1}\|},\quad
v_R=v_{\rm nom},\quad\omega_R=v_R\kappa_i.
\]

The default reference speed is **0.30 m/s**, with **no endpoint slowdown**. For the point pose only, `vR=omegaR=0`. At the four exact rectilinear 90° corners, the three-point approximation has a large finite curvature: with 5 cm adjacent edges, approximately **28.28 1/m** and at 0.30 m/s approximately **8.49 rad/s**. These difficult references are retained rather than smoothed or silently modified.

**Important:** this is not identical to Nav2 RPP's commanded curvature. Pure Pursuit steering curvature comes from the robot-frame carrot position:

\[
\kappa_{\mathrm{PP}}=\frac{2y_c^b}{(x_c^b)^2+(y_c^b)^2}.
\]

Nav2 Jazzy ordinarily searches a discrete path for a lookahead circle crossing and may **interpolate** a point on the segment. This study intentionally chooses the **discrete waypoint itself** to study path-resolution effects. The `vR,omegaR` values calculated from neighboring path points are nominal path feedforward—not the true time derivatives of the robot-dependent carrot. Discrete jumps invalidate the feasible-smooth-reference assumption used in classical Lyapunov derivations. The study is a numerical experiment, not a global SMC stability proof.

## Controllers and singularities

All six use the **pure exponential** reaching law `s_dot = -k*s` by default.
The new optional **saturation switching** mode uses
`s_dot = -k*s - eta*sat(s/phi)` for each surface, with separately tunable
`eta1, eta2, phi1, phi2`. The full piecewise derivative of the reaching
term is included in the I.3 dynamic-velocity reconstruction between
carrot switches. With saturation enabled this is an experimental
extension beyond the purely exponential LaTeX derivation.
Definitions and input reconstructions follow the numbered sections in the LaTeX:

| Design | `s1` | `s2` | Input reconstruction | Mathematical concern |
|---|---|---|---|---|
| e_x-2nd order (I.3) | `e_x_dot+c_x*e_x` | `e_theta+lambda*e_y` | Integrated `v_dot`; direct `omega` | `1+lambda*e_x=0` |
| e_y-2nd order (I.4) | `e_y_dot+c_y*e_y` | `e_theta+lambda*e_x` | Direct `v`; integrated `omega_dot` | `e_x=0` singular at origin |
| e_theta-2nd order (I.5) | `e_theta_dot+c_theta*e_theta` | `e_x+mu*e_y` | Direct `v`; integrated `omega_dot` | Internal offset can remain |
| e_x-1st order (II.2) | `e_x` | `e_theta+lambda*e_y` | Direct `v,omega` | `1+lambda*e_x=0` |
| e_y-1st order (II.3) | `e_y` | `e_theta+lambda*e_x` | Direct `v,omega` | `e_x=0` singular at origin |
| e_theta-1st order (II.4) | `e_theta` | `e_y+mu*e_x` | Direct `v,omega` | Internal offset can remain |

Derivative-input channels are **integrated into velocity commands** at each 10 ms high-level update. They are not replaced by an unrelated velocity controller. At a reference-point change, the nominal reference derivatives are held constant between switches (zero derivative between jumps), so exact smooth-reaching identities cannot be asserted across discontinuities. The underlying robot pose and wheel velocities evolve via classical RK4 every **1 ms**.

Physical wheel-space limits are now **OPTIONAL and OFF BY DEFAULT**. When enabled, every
controller obeys the SCROBOT wheel envelope: wheel radius 0.05 m, separation
0.42 m, 100 RPM per wheel (maximum wheel speed 0.5236 m/s), and 0–100 RPM
in 0.25 s (approximately 2.0944 m/s² wheel acceleration). With the checkbox
off, wheel velocity commands take effect without speed/acceleration saturation;
the robot pose still integrates by 1 ms RK4. By default, singularity checks
remain strict and no artificial denominator is substituted. The **guarded
continuation override** is available *only when physical limits are ON*.
It replaces an inversion denominator with a signed `singular_guard` when its
magnitude is too small, allowing the physically capped robot to continue.
Sign crossings between updates are recorded as interventions. The summary
shows each run's regularization count; these runs are no longer exact
realizations of the originally derived SMC reaching laws.

When the robot enters the **FINAL pose** tolerance (goal position within radius,
body-frame terminal |e_x| and |e_y| within that radius, and |e_theta| within
heading tolerance), and a closed path has completed at least 98.5% of a lap,
the simulation immediately **sets v=omega=0, both wheel velocities to zero,
and ends the run**. This is a terminal stop, not endpoint speed scaling.
Changing goal tolerances affects the simulation's stopping time, so Streamlit
clears stored runs and requires resimulation when those thresholds change.


**Goal heading is mandatory:** the stop rule checks the final-pose body-frame
`|e_x^{goal}|`, `|e_y^{goal}|` and
`|e_theta^{goal}|` plus the Euclidean position tolerance. Being close
to the goal in x/y alone never stops the robot. The trajectory inspector
shows current final-pose errors and actual linear/angular velocities, so you
can see whether a controller naturally spins in place while correcting the
last heading error. No separate rotate-in-place behavior is inserted.

**Manifold overlays:** the error-plane portrait chooses (e_y,e_theta),
(e_x,e_theta), or (e_x,e_y) according to the selected controller, then plots
its *exact algebraic* s2=0 line. This avoids wrongly projecting a
derivative-defined s1 surface as a fixed line. The (s1,s2) portrait
marks the two surfaces s1=0 and s2=0, whose intersection is the full
sliding manifold (0,0). When reaching saturation is ON, the plots shade
|s1|<=phi1 and |s2|<=phi2, mark their ±phi boundary lines, and show
the corresponding projected |s2|<=phi2 band in the error portrait.
These are *sliding-variable boundary layers*, not physical robot
position-tolerance regions.

## Configuration save and load

The sidebar contains **Save config (.json)** and **Load config** controls.
Save downloads the validated simulation gains, enable/disable toggles,
selected experiment cells, chosen controllers, and inspector selection.
To load, upload that JSON file in the sidebar and press **Load config**.
Loading invalidates previous simulated runs; run the experiments again to
apply the restored settings. An older saved experiment labeled `square`
is migrated to the new open `rectilinear` path.

## RMSE, ISE, and settling-time comparison

For a nonpoint path, the instant error is shortest **Euclidean distance to the
finite polyline** (including endpoints), not robot-to-carrot e_x or e_y.
The point experiment instead uses target-position distance.

\[
\mathrm{RMSE}(T_s)=\sqrt{\frac{1}{T_s}\int_0^{T_s}e^2(t)\,dt},
\qquad
\mathrm{ISE}(T_s)=\int_0^{T_s}e^2(t)\,dt
=T_s\,\mathrm{RMSE}^2.
\]

The integrals use all **1 ms RK4 samples** (20 ms histories are for plotting
only). A successful run reports first terminal-entry **settling time** T_s,
RMSE and ISE, and stops its motors immediately. Initial runs must satisfy a
0.10 m final-goal radius and a 5° heading tolerance; closed paths also require
at least 98.5% progress before success is allowed.

If a controller becomes singular, diverges or times out, RMSE and ISE are
**partial/censored** at the last sample, T_s is undefined, and the final
matrix marks the failure. These failed scores are not ranked as successes.
The 25 × 6 matrix renders three colored boxes per experiment/controller:
green denotes the best *successful* value within that experiment, amber a
timeout, and red a failure. A separate interactive table selects the run for
Tabs 2–5.

Ranking prioritizes (1) successful experiments out of 25, (2) median T_s,
(3) successful-run mean RMSE, (4) successful-run mean ISE, then singularity
count. Because point-goal and path-cross-track errors differ, success and
accuracy are also reported by path family. No common-time RMSE is shown.

The `st.dataframe` single-cell selection interface requires Streamlit `>=1.56`.

### Open arc and interpolated carrot
The circle is now an open 300-degree arc of radius 2 m. The controller uses the forward exit intersection of the lookahead circle with segment (i-1,i), and signed circumcircle curvature through i-2, the intersection, and i+1 (clamped at boundaries). If no exit exists, use the endpoint inside the radius or the nearest forward segment projection. Ranking labels identify success-only averages and report common successful cases and guard-update percentages separately.
