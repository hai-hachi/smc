# SMC Differential-Drive Control Study

A reproducible six-controller study for the mathematical designs in [`docs/smc_math.tex`](docs/smc_math.tex). The Streamlit app implements **25 path/initial-pose experiments**, sampled **5 cm** reference paths, **1 ms RK4** motion integration, goal-based success metrics, linked trajectory/carrot inspection, and a **25 × 6 RMSE/failure matrix**.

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

## Six tabs

1. **Experiments** — Select any of the 25 path/initial-pose combinations in a 5 × 5 checkbox matrix; choose any of the six controllers; tune positive surface/reaching gains; run the selection or all 150 combinations.
2. **Path & Carrot** — Inspect every sampled path pose, selected carrot waypoint, two curvature neighbors, 0.6 m lookahead circle, time-history slider, and the nominal `vR`, `omegaR`, `kappaR` along the path and over time.
3. **Trajectory Inspector** — Equal-axis overlay of the six robot paths, inspected robot/carrot at shared time, goal tolerance circle, and run outcome.
4. **Controller Analysis** — Tracking-error histories, actual/requested velocities, acceleration outputs for derivative controllers, sliding variables, singular denominators, and observed-vs-ideal phase portraits.
5. **RMSE & Convergence** — Final-goal distance vs time, signed cross-track error with adjustable inspection zone, cumulative RMSE curves, first valid success, and common-duration RMSE for matched runs.
6. **Final Summary** — Full 25-row × 6-controller RMSE matrix, with incomplete failed-run RMSE explicitly marked; select a cell to inspect its trajectory. Success-first controller ranking, path-family scores, and CSV exports.

### Simulated paths

| Path | Geometric target | Success condition |
|---|---|---|
| Point | Stationary pose `(0,0,0)` | Distance and heading within tolerance |
| Straight | 8 m open segment | Final endpoint/heading within tolerance |
| Square | 4 m × 4 m with exact 90° corners | One lap and return to starting pose/heading |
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
| e | -1.0 m | 0.0 m | 180° |

## Reference: what is and is not RPP

The sample path's three-point signed circumcircle curvature is

\[
\kappa_i=\frac{2[(P_i-P_{i-1})\times(P_{i+1}-P_{i-1})]}
{\|P_i-P_{i-1}\|\,\|P_{i+1}-P_i\|\,\|P_{i+1}-P_{i-1}\|},\quad
v_R=v_{\rm nom},\quad\omega_R=v_R\kappa_i.
\]

The default reference speed is **0.30 m/s**, with **no endpoint slowdown**. For the point pose only, `vR=omegaR=0`. At ideal sharp square corners, the three-point approximation has a large finite curvature: with 5 cm adjacent edges, approximately **28.28 1/m** and at 0.30 m/s approximately **8.49 rad/s**. These difficult references are retained rather than smoothed or silently modified.

**Important:** this is not identical to Nav2 RPP's commanded curvature. Pure Pursuit steering curvature comes from the robot-frame carrot position:

\[
\kappa_{\mathrm{PP}}=\frac{2y_c^b}{(x_c^b)^2+(y_c^b)^2}.
\]

Nav2 Jazzy ordinarily searches a discrete path for a lookahead circle crossing and may **interpolate** a point on the segment. This study intentionally chooses the **discrete waypoint itself** to study path-resolution effects. The `vR,omegaR` values calculated from neighboring path points are nominal path feedforward—not the true time derivatives of the robot-dependent carrot. Discrete jumps invalidate the feasible-smooth-reference assumption used in classical Lyapunov derivations. The study is a numerical experiment, not a global SMC stability proof.

## Controllers and singularities

All six follow the **exponential** reaching law `s_dot = -k*s` with no saturation switching. Definitions and algebraic/differential input reconstructions follow the numbered sections in the LaTeX:

| Design | `s1` | `s2` | Input reconstruction | Mathematical concern |
|---|---|---|---|---|
| I.3 | `e_x_dot+c_x*e_x` | `e_theta+lambda*e_y` | Integrated `v_dot`; direct `omega` | `1+lambda*e_x=0` |
| I.4 | `e_y_dot+c_y*e_y` | `e_theta+lambda*e_x` | Direct `v`; integrated `omega_dot` | `e_x=0` singular at origin |
| I.5 | `e_theta_dot+c_theta*e_theta` | `e_x+mu*e_y` | Direct `v`; integrated `omega_dot` | Internal offset can remain |
| II.2 | `e_x` | `e_theta+lambda*e_y` | Direct `v,omega` | `1+lambda*e_x=0` |
| II.3 | `e_y` | `e_theta+lambda*e_x` | Direct `v,omega` | `e_x=0` singular at origin |
| II.4 | `e_theta` | `e_y+mu*e_x` | Direct `v,omega` | Internal offset can remain |

Derivative-input channels are **integrated into velocity commands** at each 10 ms high-level update. They are not replaced by an unrelated velocity controller. At a reference-point change, the nominal reference derivatives are held constant between switches (zero derivative between jumps), so exact smooth-reaching identities cannot be asserted across discontinuities. The underlying robot pose and wheel velocities evolve via classical RK4 every **1 ms**.

All commands pass through **shared physical wheel-space limits** taken from the SCROBOT tracking lab: wheel radius 0.05 m, center separation 0.42 m, max 100 RPM per wheel, and 0–100 RPM acceleration in 0.25 s. This produces 0.5236 m/s maximum tangential wheel speed and approximately 2.0944 m/s² maximum wheel tangential acceleration. These are neither an artificial slowdown nor a claim that the ideal reaching equations remain exact under saturation. If a controller's inverse denominator approaches zero, the run is marked `SINGULAR` instead of substituting an artificial epsilon into the control equation.

## RMSE and scoring

For a nonpoint path, the instantaneous error is the shortest **Euclidean distance to its finite path polyline**, including its endpoints. For the point test, the error is Euclidean distance to the fixed pose. Signed cross-track in the inspector is a *different lateral diagnostic*, and it may differ from the finite-polyline distance outside path endpoints.

\[
\mathrm{RMSE}_{[0,T]}=\sqrt{\frac{1}{T}\int_0^T e_{\mathrm{path}}^2(t)\,\mathrm dt}.
\]

We integrate the squared error at the full **1 ms physics resolution**, even though chart histories are stored at **20 ms** for responsiveness. For each controller, the main score stops at the **first** time its distance and heading are within configurable goal tolerances; closed-loop tests also require **98.5% of a lap** before success is eligible. The default goal tolerances are **0.10 m** and **5°**. Physical motion continues until the configured simulation duration to support later tolerance re-evaluation without rerunning the simulation.

A singular controller or numerical failure is terminated and its accumulated RMSE is **censored** at the termination time. A timeout likewise has a full-duration but unsuccessful RMSE. These cells remain visible in the 25 × 6 summary, marked with an asterisk/status code. Rankings prioritize **number of successful experiments** first; incomplete failed-run RMSE is never treated as a successful score. A second statistic compares all controllers over the shortest common evaluated time window.

The `st.dataframe` cell-selection interface requires modern Streamlit (`>=1.56`).