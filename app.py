"""Streamlit entry point: six-controller, 25-case differential-drive SMC study.

Run: streamlit run app.py
Physics: RK4 0.001 s, reference/controller update 0.010 s, 0.05 m discrete path.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import io
import json
import math
import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from smc_lab.study import (
    CONTROLLERS, CONTROLLER_LABELS, PATHS, STARTS, START_LABELS, SURFACES, StudyConfig, Run,
    WHEEL_BASE_M, WHEEL_MAX_MPS, WHEEL_ACCEL_MAX, WHEEL_MAX_RPM,
    make_path, start_pose, simulate, evaluate, cumulative_rmse, wrap,
)
from smc_lab.manifolds import projected_manifold, saturation_bands
from smc_lab.config_io import encode_config, decode_config

st.set_page_config(page_title="SMC · 25-case Controller Study", page_icon="📐", layout="wide")
st.markdown("""<style>
.block-container {max-width: 1700px; padding-top: 1.3rem}
[data-testid="stMetric"] {border:1px solid rgba(127,138,160,0.2); padding:10px; border-radius:9px}
</style>""", unsafe_allow_html=True)
st.title("SMC · Differential-Drive Tracking Laboratory")
st.caption("Six controllers from docs/smc_math.tex · 25 experiments · discrete 5 cm path · 1 ms RK4 physics")

PALETTE = {
    "I.3":"#7C3AED", "I.4":"#C026D3", "I.5":"#EA580C",
    "II.2":"#0D9488", "II.3":"#2563EB", "II.4":"#DC2626",
}
NAMES={"point":"Point", "straight":"Straight", "rectilinear":"Rectilinear",
       "circle":"Circle", "sine":"Sine"}
DISPLAY_TO_CODE = {v:k for k,v in CONTROLLER_LABELS.items()}
def nice(code:str) -> str:
    return CONTROLLER_LABELS.get(code,code)


# ---- Session state and stable UI callbacks ----
def _summary_cell_callback():
    """Load a clicked summary cell in all four inspection tabs."""
    event=st.session_state.get("rmse_summary_selection",{})
    cells=event.get("selection",{}).get("cells",[])
    if not cells:return
    row,column=cells[0]
    code=DISPLAY_TO_CODE.get(column,column)
    if code not in CONTROLLERS or not 0<=row<25:return
    st.session_state.inspect_path_name=PATHS[row//5]
    st.session_state.inspect_position=tuple(STARTS)[row%5]
    st.session_state.inspect_controller=code

if "study_runs" not in st.session_state:
    st.session_state.study_runs = {}
if "study_failures" not in st.session_state:
    st.session_state.study_failures = {}
if "study_signature" not in st.session_state:
    st.session_state.study_signature = None
if "inspect_path_name" not in st.session_state:
    st.session_state.inspect_path_name = "straight"
if "inspect_position" not in st.session_state:
    st.session_state.inspect_position = "a"
if "inspect_controller" not in st.session_state:
    st.session_state.inspect_controller = "II.2"
for path in PATHS:
    for case in STARTS:
        st.session_state.setdefault(f"exp_{path}_{case}",path=="straight" and case=="c")
for name in CONTROLLERS:
    st.session_state.setdefault(f"controller_{name}",True)


def select_all(value:bool):
    for p in PATHS:
        for c in STARTS:
            st.session_state[f"exp_{p}_{c}"]=value


def selected_experiments():
    return [(p,c) for p in PATHS for c in STARTS if st.session_state[f"exp_{p}_{c}"]]


def selected_controllers():
    return [c for c in CONTROLLERS if st.session_state[f"controller_{c}"]]


# Keys allow imported JSON to restore already-visible Streamlit controls.
CONFIG_WIDGET_KEYS = {
    "duration":"cfg_duration","v_ref":"cfg_v_ref",
    "lookahead":"cfg_lookahead","pos_tolerance":"cfg_pos_tol",
    "stationary_goal_reference":"cfg_stationary_goal_reference",
    "heading_tolerance_deg":"cfg_heading_tol","c_x":"cfg_cx",
    "c_y":"cfg_cy","c_theta":"cfg_cth","lam":"cfg_lam",
    "mu":"cfg_mu","k_d":"cfg_kd","k_a":"cfg_ka",
    "k_x":"cfg_kx","k_y":"cfg_ky","k_theta":"cfg_kth",
    "k_s":"cfg_ks","singular_guard":"cfg_guard",
    "limit_physical":"limit_physical",
    "ignore_singularity":"ignore_singularity",
    "reaching_saturation":"reaching_saturation",
    "eta1":"cfg_eta1","eta2":"cfg_eta2",
    "phi1":"cfg_phi1","phi2":"cfg_phi2",
}


def apply_uploaded_config():
    uploaded=st.session_state.get("uploaded_smc_config")
    if uploaded is None:
        st.session_state.config_feedback=("error","Choose a JSON configuration first.")
        return
    try:
        decoded=decode_config(uploaded.getvalue().decode("utf-8"))
    except (ValueError,UnicodeDecodeError,TypeError,KeyError) as exc:
        st.session_state.config_feedback=("error",str(exc))
        return
    cfg=decoded["study"]
    for field,key in CONFIG_WIDGET_KEYS.items():
        st.session_state[key]=getattr(cfg,field)
    picked=set(decoded["experiments"])
    for p in PATHS:
        for pos in STARTS:
            st.session_state[f"exp_{p}_{pos}"]=(p,pos) in picked
    selected=set(decoded["controllers"])
    for controller in CONTROLLERS:
        st.session_state[f"controller_{controller}"]=controller in selected
    inspector=decoded["inspector"]
    st.session_state.inspect_path_name=inspector["path"]
    st.session_state.inspect_position=inspector["start"]
    st.session_state.inspect_controller=inspector["controller"]
    st.session_state.inspect_time=0.0
    st.session_state.study_runs={}
    st.session_state.study_failures={}
    st.session_state.study_signature=None
    st.session_state.config_feedback=("success","Configuration loaded; run the selected experiments.")


def sig_for(cfg:StudyConfig):
    # Stop tolerances now affect dynamics, so invalidate saved runs on changes.
    return json.dumps(asdict(cfg),sort_keys=True)


def panel_plot(fig:go.Figure,height:int=460,equal:bool=False,key:str|None=None):
    """Gridded Plotly chart with persistent client zoom across slider reruns."""
    fig.update_layout(height=height,margin=dict(l=12,r=10,t=28,b=28),
                      legend=dict(orientation="h",y=-0.24),
                      hovermode="closest",uirevision=key or "smc-shared")
    fig.update_xaxes(showgrid=True,gridcolor="rgba(110,125,145,0.23)",
                     zeroline=True,zerolinecolor="rgba(120,135,155,0.5)")
    fig.update_yaxes(showgrid=True,gridcolor="rgba(110,125,145,0.23)",
                     zeroline=True,zerolinecolor="rgba(120,135,155,0.5)")
    if equal:
        fig.update_yaxes(scaleanchor="x",scaleratio=1)
    if key is not None:
        st.plotly_chart(fig,use_container_width=True,key=key)
    else:
        st.plotly_chart(fig,use_container_width=True)


def sample_line(x,y,name,color,dash=None):
    return go.Scatter(x=x,y=y,mode="lines",name=name,
                      line=dict(color=color,width=2,dash=dash or "solid"))


def status_label(run:Run, pos_tol:float,head_tol:float):
    r=evaluate(run,pos_tol,head_tol)
    if r["success"]:
        return f"{r['rmse_m']:.3f} ✓",r
    suffix={"TIMEOUT":"T","SINGULAR":"S","FAILED":"F"}.get(r["status"],"F")
    return f"{r['rmse_m']:.3f}* {suffix}",r


# ---- One sidebar for all tabs ----
with st.sidebar:
    st.header("Simulation configuration")
    st.caption("Global settings apply to every experiment and controller.")
    st.metric("Path point spacing","0.050 m")
    st.metric("RK4 physics step","0.001 s")
    st.caption("SMC/controller updates: 0.010 s; chart samples: 0.020 s")
    duration=st.slider("Maximum simulation duration (s)",10.,120.,90.,5.,key="cfg_duration")
    cruise=st.slider("Nominal path reference vR (m/s)",0.05,0.52,0.30,0.01,key="cfg_v_ref")
    lookahead=st.slider("Discrete carrot lookahead (m)",0.10,2.0,0.60,0.05,key="cfg_lookahead")
    with st.expander("Success criteria", expanded=True):
        pos_tol=st.slider("Final pose radius (m)",0.02,0.6,0.10,0.01,key="cfg_pos_tol")
        yaw_tol=st.slider("Final heading tolerance (degrees)",1.,45.,5.,1.,key="cfg_heading_tol")
        stationary_goal_reference=st.checkbox(
            "Use stationary final-pose reference for heading correction",
            value=True,key="cfg_stationary_goal_reference",
            help="When final position enters tolerance but heading does not, "
                 "latch a fixed target (vR=omegaR=0) for the SAME six controller laws. "
                 "Does not force v=0 or add an independent rotate-to-goal controller.")
        st.caption("At successful final pose, cut all robot inputs (v=ω=0). "
                   "Before heading success, the controller remains active; "
                   "stationary reference ON means the final pose replaces the moving carrot. "
                   "Circle still requires 98.5% of a lap.")
    with st.expander("SMC surface coefficients",expanded=False):
        cx=st.number_input("c_x",min_value=0.05,max_value=10.,value=1.0,step=0.05,key="cfg_cx")
        cy=st.number_input("c_y",min_value=0.05,max_value=10.,value=1.0,step=0.05,key="cfg_cy")
        cth=st.number_input("c_theta",min_value=0.05,max_value=10.,value=1.4,step=0.05,key="cfg_cth")
        lam=st.number_input("lambda (1/m)",min_value=0.05,max_value=10.,value=2.0,step=0.1,key="cfg_lam")
        mu=st.number_input("mu (dimensionless, nonzero)",min_value=-10.0,max_value=10.0,value=1.0,step=0.1,key="cfg_mu")
    with st.expander("Exponential reaching gains",expanded=False):
        kd=st.number_input("k_d (derivative surface)",min_value=0.1,max_value=12.,value=1.8,step=0.1,key="cfg_kd")
        ka=st.number_input("k_a (paired algebraic surface)",min_value=0.1,max_value=12.,value=2.0,step=0.1,key="cfg_ka")
        kx=st.number_input("k_x",min_value=0.1,max_value=12.,value=1.2,step=0.1,key="cfg_kx")
        ky=st.number_input("k_y",min_value=0.1,max_value=12.,value=1.2,step=0.1,key="cfg_ky")
        kth=st.number_input("k_theta",min_value=0.1,max_value=12.,value=1.8,step=0.1,key="cfg_kth")
        ks=st.number_input("k_s",min_value=0.1,max_value=12.,value=2.0,step=0.1,key="cfg_ks")
        guard=st.number_input("Singularity guard |denominator|",0.0001,0.1,0.01,0.001,format="%.4f",key="cfg_guard")
    limit_physical=st.checkbox("Enable physical velocity and acceleration limits",
                               value=False,key="limit_physical",
                               help="Default off: unconstrained differential-drive velocities; singularity checks still apply.")
    ignore_singularity=st.checkbox("Continue through singularities (guarded)",
                               value=False,key="ignore_singularity",
                               disabled=not limit_physical,
                               help="Only with motor limits ON: replace near-zero denominators with a signed guard. This changes the control law and is tracked as a regularization.")
    if not limit_physical and ignore_singularity:
        st.warning("Enable physical limits to use guarded singularity continuation.")
    with st.expander("Reaching-law saturation",expanded=False):
        reaching_saturation=st.checkbox("Add saturation switching term",value=False,
                                       key="reaching_saturation")
        st.latex(r"\dot{s}_i=-k_i s_i-\eta_i\,\operatorname{sat}(s_i/\phi_i)")
        eta1=st.number_input("Switching gain eta1",min_value=0.0,max_value=20.0,
                              value=0.3,step=0.1,key="cfg_eta1",
                              disabled=not reaching_saturation)
        eta2=st.number_input("Switching gain eta2",min_value=0.0,max_value=20.0,
                              value=0.3,step=0.1,key="cfg_eta2",
                              disabled=not reaching_saturation)
        phi1=st.number_input("Boundary layer phi1",min_value=0.001,max_value=10.0,
                              value=0.2,step=0.05,key="cfg_phi1",
                              disabled=not reaching_saturation)
        phi2=st.number_input("Boundary layer phi2",min_value=0.001,max_value=10.0,
                              value=0.2,step=0.05,key="cfg_phi2",
                              disabled=not reaching_saturation)
    st.caption(f"Motor ratings: {WHEEL_MAX_RPM:.0f} RPM; {WHEEL_MAX_MPS:.3f} m/s per wheel; "
               f"{WHEEL_ACCEL_MAX:.3f} m/s²; wheelbase {WHEEL_BASE_M:.3f} m.")

cfg=StudyConfig(duration=duration,v_ref=cruise,lookahead=lookahead,
                stationary_goal_reference=stationary_goal_reference,
                limit_physical=limit_physical,
                ignore_singularity=ignore_singularity and limit_physical,
                reaching_saturation=reaching_saturation,
                eta1=eta1,eta2=eta2,phi1=phi1,phi2=phi2,
                pos_tolerance=pos_tol,heading_tolerance_deg=yaw_tol,
                c_x=cx,c_y=cy,c_theta=cth,lam=lam,mu=mu,
                k_d=kd,k_a=ka,k_x=kx,k_y=ky,k_theta=kth,k_s=ks,
                singular_guard=guard)
try:
    cfg.validate()
except ValueError as exc:
    st.error(str(exc));st.stop()

with st.sidebar.expander("Save / load laboratory configuration",expanded=True):
    st.download_button("Save config (.json)",
        data=encode_config(cfg,selected_experiments(),selected_controllers(),{
            "path":st.session_state.inspect_path_name,
            "start":st.session_state.inspect_position,
            "controller":st.session_state.inspect_controller}),
        file_name="smc_lab_config.json",mime="application/json",
        use_container_width=True)
    st.file_uploader("Load config (.json)",type=["json"],key="uploaded_smc_config")
    st.button("Load config",on_click=apply_uploaded_config,use_container_width=True)
    if "config_feedback" in st.session_state:
        kind,message=st.session_state.config_feedback
        if kind=="success":
            st.success(message)
        else:
            st.error(message)

signature=sig_for(cfg)
if st.session_state.study_signature != signature:
    if st.session_state.study_signature is not None:
        st.session_state.study_runs={}
        st.session_state.study_failures={}
        st.info("Simulation settings or stopping tolerances changed; rerun cases for valid results.")
    st.session_state.study_signature=signature
runs:dict[tuple[str,str,str],Run]=st.session_state.study_runs
failures:dict[tuple[str,str,str],str]=st.session_state.study_failures

selected=selected_experiments()
active_controllers=selected_controllers()
completed=len(runs)
st.caption(f"Saved results in this session: **{completed}/150** controller runs. "
           f"Current selection: {len(selected)} experiments × {len(active_controllers)} controllers.")

# Inspector: split the old combined choice into path and starting-position menus.
with st.container():
    cols=st.columns([2.1,1.8,2.6,4])
    with cols[0]:
        inspect_path=st.selectbox("Inspect path",PATHS,
             format_func=lambda p:NAMES[p],key="inspect_path_name")
    with cols[1]:
        cc=st.selectbox("Inspect starting position",tuple(STARTS),
             format_func=lambda c:f"{c} · {START_LABELS[c]}",key="inspect_position")
    with cols[2]:
        inspect_controller=st.selectbox("Inspect controller",CONTROLLERS,
             format_func=nice,key="inspect_controller")
    inspect_key=(inspect_path,cc,inspect_controller)
    inspecting=runs.get(inspect_key)
    with cols[3]:
        if inspecting is None:
            st.caption("Run this case from Tab 1 to enable linked history inspection.")
            inspect_t=0.0
        else:
            max_t=float(inspecting.history["t"][-1]);step=float(cfg.log_dt)
            upper=max(step,round(max_t/step)*step)
            prior=float(st.session_state.get("inspect_time",0.))
            if prior>upper:st.session_state.inspect_time=upper
            inspect_t=st.slider("Linked robot / carrot history time (s)",0.,upper,
                 min(5.,upper) if "inspect_time" not in st.session_state
                 else st.session_state.inspect_time,step,key="inspect_time")

# Always keep tab names and order stable.
tab_setup,tab_carrot,tab_trajectory,tab_control,tab_rmse,tab_summary=st.tabs([
    "1 · Experiments", "2 · Path & Carrot", "3 · Trajectory Inspector",
    "4 · Controller Analysis", "5 · RMSE & Convergence", "6 · Final Summary",
])


with tab_setup:
    st.subheader("25 experiments: five paths × five initial poses")
    st.caption("Initial offsets are in the starting path's body frame. A closed path ends at its starting pose, "
               "but must complete one lap before reaching the goal can count as success.")
    st.markdown("**Initial-pose diagram — offsets in the starting path frame**")
    d=go.Figure()
    d.add_trace(go.Scatter(x=[-2.6,1.0],y=[0.,0.],mode="lines",
         line=dict(color="#94A3B8",dash="dot",width=1.5),showlegend=False))
    d.add_trace(go.Scatter(x=[0.],y=[0.],mode="markers+text",
         marker=dict(size=13,color="#0D9488",symbol="diamond"),
         text=["Path start"],textposition="bottom right",name="Path origin"))
    d.add_annotation(x=0.7,y=0.,ax=0.,ay=0.,axref="x",ayref="y",
         arrowhead=3,arrowsize=1.2,arrowwidth=2,arrowcolor="#0D9488",
         text="Forward path",font=dict(color="#0D9488",size=11))
    color_case={"a":"#2563EB","b":"#A855F7","c":"#D97706",
                "d":"#DC2626","e":"#0D9488"}
    for name,(dx,dy,heading_deg) in STARTS.items():
        color=color_case[name]
        d.add_trace(go.Scatter(x=[dx],y=[dy],mode="markers",
             marker=dict(size=12 if name!="e" else 7,color=color,
                         symbol="circle" if name!="e" else "circle-open"),
             name=f"{name}: x={dx:g}, y={dy:g}, heading={heading_deg:+g}°"))
        heading=math.radians(heading_deg)
        d.add_annotation(x=dx+0.30*math.cos(heading),
                         y=dy+0.30*math.sin(heading),
                         ax=dx,ay=dy,axref="x",ayref="y",
                         text="",showarrow=True,arrowhead=3,
                         arrowcolor=color,arrowwidth=1.0,arrowsize=0.75)
        label_x=dx+(-0.3 if name=="e" else 0.12)
        label_y=dy+(0.22 if name=="e" else -0.22 if name=="a" else 0.18)
        d.add_annotation(x=label_x,y=label_y,text=f"<b>{name}</b>",
                         showarrow=False,font=dict(size=13,color=color))
    d.update_layout(xaxis_title="Longitudinal offset (m)",
         yaxis_title="Lateral offset (m)",showlegend=True,
         legend=dict(orientation="h",y=-0.25,font=dict(size=10)))
    d.update_xaxes(range=[-2.8,1.1])
    d.update_yaxes(range=[-1.5,1.5])
    panel_plot(d,345,True,key="initial-pose-diagram")
    st.caption("a and e share the same x/y position but face opposite directions. "
               "Arrows show their initial headings relative to the path tangent.")
    colA,colB,colC=st.columns([1,1,4])
    colA.button("Select all 25",on_click=select_all,args=(True,),use_container_width=True)
    colB.button("Clear selection",on_click=select_all,args=(False,),use_container_width=True)
    header=st.columns([1.3,1,1,1,1,1])
    header[0].markdown("**Path**")
    for i,c in enumerate(STARTS):header[i+1].markdown(f"**{c}**")
    for p in PATHS:
        columns=st.columns([1.3,1,1,1,1,1])
        columns[0].markdown(f"**{NAMES[p]}**")
        for i,c in enumerate(STARTS):
            with columns[i+1]:st.checkbox(f"{p}/{c}",key=f"exp_{p}_{c}",label_visibility="collapsed")
    st.caption("a: x=-1 m; b: x=-2, y=+1, θ=-5°; c: y=+1, θ=+15°; "
               "d: x=-2, y=-1, θ=-135°; e: x=-1, θ=180°")
    st.subheader("LaTeX controller selection")
    left,right=st.columns(2)
    for parent,controls in ((left,CONTROLLERS[:3]),(right,CONTROLLERS[3:])):
        with parent:
            st.markdown("**Case I · derivative-containing surfaces**" if controls[0]=="I.3" else
                        "**Case II · error-only surfaces**")
            for name in controls:
                st.checkbox(nice(name),key=f"controller_{name}",
                            help=f"LaTeX {name}: "+" / ".join(SURFACES[name]))
                st.latex(r"s_1="+SURFACES[name][0]+r",\quad s_2="+SURFACES[name][1])
    st.info("This study uses exponential reaching only (no saturation term). The discrete carrot "
            "is not a smooth feasible reference, so surface Lyapunov proofs are theoretical rather "
            "than guarantees for every sampled-path experiment.")
    controls=st.columns([2,2,3])
    run_selected=controls[0].button("Run selected experiments",type="primary",use_container_width=True)
    run_all=controls[1].button("Run all 25 × 6",use_container_width=True)
    controls[2].caption("Results remain in this Streamlit session until a simulation parameter changes.")
    if run_selected or run_all:
        todo=[(p,c,name) for p,c in ([(p,c) for p in PATHS for c in STARTS] if run_all else selected_experiments())
              for name in (CONTROLLERS if run_all else selected_controllers())]
        if not todo:st.warning("Select at least one experiment and one controller.")
        else:
            progress_widget=st.progress(0)
            progress_text=st.empty()
            for i,key in enumerate(todo):
                progress_text.caption(f"Simulating {NAMES[key[0]]}/{key[1]} — {nice(key[2])} ({i+1}/{len(todo)})")
                if key not in runs:
                    try:
                        runs[key]=simulate(*key,cfg)
                        failures.pop(key,None)
                    except Exception as exc:
                        failures[key]=f"{type(exc).__name__}: {exc}"
                progress_widget.progress((i+1)/len(todo))
            progress_text.caption(f"Completed {len(todo)} requested controller experiments.")
            st.session_state.study_runs=runs
            st.session_state.study_failures=failures
            if any(k in failures for k in todo):
                st.warning("Some runs raised execution errors; their cells are marked ERROR.")
            st.rerun()
    st.caption("Path goal types: point is stationary pose regulation; circle is one-lap closed, "
               "while straight/rectilinear/sine are open. No endpoint speed scaling is applied.")


with tab_carrot:
    st.subheader("Discrete 5 cm path and Nav2-inspired waypoint carrot")
    path=make_path(inspect_path,cfg.path_spacing)
    st.caption(f"{NAMES[inspect_path]} · {len(path.xy)} discrete poses · polyline length {path.length:.3f} m · "
               "maximum consecutive chord {np.max(np.diff(path.arc)) if len(path.arc)>1 else 0.:.3f} m")
    if inspecting is None:
        x0,y0,th0=start_pose(path,cc)
        i=0; h=None
        rx,ry=x0,y0
        carrot_i=0
        st.info("Run an experiment to replay the robot-dependent carrot. The static path profile below is available now.")
    else:
        h=inspecting.history
        i=int(np.argmin(abs(h["t"]-inspect_t)))
        rx,ry=float(h["x"][i]),float(h["y"][i]);th0=float(h["theta"][i])
        carrot_i=int(h["carrot_index"][i])
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=path.xy[:,0],y=path.xy[:,1],mode="lines+markers",
                line=dict(color="#94A3B8",width=2),marker=dict(size=4,color="#64748B"),
                name="Discrete planner path",customdata=np.arange(len(path.xy)),
                hovertemplate="Path point #%{customdata}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[rx],y=[ry],mode="markers",
                 marker=dict(size=10,color="#2563EB",symbol="circle"),name="Robot"))
    fig.add_annotation(x=rx+0.28*math.cos(th0),y=ry+0.28*math.sin(th0),
        ax=rx,ay=ry,axref="x",ayref="y",showarrow=True,text="",
        arrowhead=2,arrowsize=0.8,arrowwidth=1.0,arrowcolor="#2563EB")
    n_unique=len(path.xy)-1 if path.closed else len(path.xy)
    neighbor_ids=([max(0,carrot_i-1),carrot_i,min(len(path.xy)-1,carrot_i+1)]
                  if not path.closed else [(carrot_i-1)%n_unique,carrot_i%n_unique,(carrot_i+1)%n_unique])
    colors=["#9333EA","#F59E0B","#9333EA"]
    for j,ni in enumerate(neighbor_ids):
        fig.add_trace(go.Scatter(x=[path.xy[ni,0]],y=[path.xy[ni,1]],mode="markers",
            marker=dict(size=15 if j==1 else 11,color=colors[j],symbol="circle"),
            name=("A (previous point)","B (carrot)","C (next point)")[j]))
    phi=np.linspace(0,2*math.pi,160)
    fig.add_trace(go.Scatter(x=rx+cfg.lookahead*np.cos(phi),y=ry+cfg.lookahead*np.sin(phi),
             line=dict(color="#2563EB",dash="dot",width=1.5),mode="lines",name="Lookahead radius"))
    fig.add_trace(go.Scatter(x=[rx,path.xy[carrot_i,0]],y=[ry,path.xy[carrot_i,1]],
             mode="lines",line=dict(color="#F59E0B",dash="dash"),name="Robot → carrot"))
    fig.update_layout(xaxis_title="x (m)",yaxis_title="y (m)")
    all_x=np.r_[path.xy[:,0],h["x"]] if h is not None else path.xy[:,0]
    all_y=np.r_[path.xy[:,1],h["y"]] if h is not None else path.xy[:,1]
    pad=max(0.3,cfg.lookahead+0.15)
    fig.update_xaxes(range=[float(np.min(all_x))-pad,float(np.max(all_x))+pad])
    fig.update_yaxes(range=[float(np.min(all_y))-pad,float(np.max(all_y))+pad])
    panel_plot(fig,530,True,key=f"carrot-geometry-{inspect_path}-{cc}-{inspect_controller}")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Carrot waypoint",f"#{carrot_i}")
    c2.metric("Three-point curvature",f"{path.kappa[carrot_i]:+.3f} 1/m")
    c3.metric("Nominal linear vR",f"{0. if inspect_path=='point' else cfg.v_ref:.3f} m/s")
    c4.metric("Nominal angular ωR",f"{path.kappa[carrot_i]*(0. if inspect_path=='point' else cfg.v_ref):+.3f} rad/s")
    st.caption("The selected carrot is an **existing discrete waypoint** (no interpolation). "
               "Its tangent and curvature come from the point and its two neighbors. "
               "This is a controlled Nav2-inspired experiment, not an exact RPP carrot copy.")
    fig=go.Figure()
    path_rate=(0.0 if inspect_path=="point" else cfg.v_ref)
    fig.add_trace(sample_line(path.arc,np.full(len(path.arc),path_rate),"vR along path (m/s)","#0D9488"))
    fig.add_trace(sample_line(path.arc,path_rate*path.kappa,"ωR along path (rad/s)","#DC2626"))
    fig.update_layout(xaxis_title="Discrete path arc length s (m)",yaxis_title="Reference speed")
    panel_plot(fig,320,key=f"carrot-path-reference-{inspect_path}")
    if inspecting is not None:
        fig=go.Figure()
        fig.add_trace(sample_line(h["t"],h["vR"],"vR(t)","#0D9488"))
        fig.add_trace(sample_line(h["t"],h["omegaR"],"ωR(t)","#DC2626"))
        fig.add_trace(sample_line(h["t"],h["kappaR"],"κR(t) 1/m","#9333EA"))
        if math.isfinite(inspecting.goal_reference_switch_s):
            fig.add_vline(x=inspecting.goal_reference_switch_s,
                line_dash="dot",line_color="#F59E0B",line_width=2,
                annotation_text="Fixed goal reference")
        fig.add_vline(x=inspect_t,line_dash="dash",line_color="#64748B")
        fig.update_layout(xaxis_title="Simulation time (s)",yaxis_title="Nominal reference")
        panel_plot(fig,350,key=f"carrot-reference-history-{inspect_path}-{cc}-{inspect_controller}")
        st.caption(f"Discrete carrot index changes observed: {inspecting.carrot_jumps}. "
                   "The nominal vR and ωR are **not the true derivatives** of a robot-dependent carrot; "
                   "carrot switches create nonsmooth reference events.")


with tab_trajectory:
    st.subheader(f"Trajectory overlay · {NAMES[inspect_path]} / {cc}")
    chosen_runs=[runs[(inspect_path,cc,n)] for n in CONTROLLERS if (inspect_path,cc,n) in runs]
    path=make_path(inspect_path)
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=path.xy[:,0],y=path.xy[:,1],mode="lines+markers",
             marker=dict(size=3),line=dict(color="#64748B",dash="dot",width=2.5),name="Reference path"))
    if path.closed:
        fig.add_trace(go.Scatter(x=[path.xy[0,0]],y=[path.xy[0,1]],mode="markers",
                marker=dict(size=11,color="#0D9488",symbol="diamond"),name="Lap start / goal"))
    for rr in chosen_runs:
        hh=rr.history
        fig.add_trace(sample_line(hh["x"],hh["y"],nice(rr.controller),PALETTE[rr.controller]))
        fig.add_trace(go.Scatter(x=[hh["x"][-1]],y=[hh["y"][-1]],mode="markers",
                marker=dict(size=8,color=PALETTE[rr.controller],symbol="x"),
                showlegend=False,name=nice(rr.controller)+" end"))
    # All cases use pose-tolerance at final waypoint.
    goal=path.xy[-1]
    angle=np.linspace(0,2*math.pi,120)
    fig.add_trace(go.Scatter(x=goal[0]+pos_tol*np.cos(angle),y=goal[1]+pos_tol*np.sin(angle),
                mode="lines",line=dict(color="#0D9488",dash="dash"),name="Goal radius"))
    if inspecting is not None:
        hh=inspecting.history;i=int(np.argmin(np.abs(hh["t"]-inspect_t)))
        fig.add_trace(go.Scatter(x=[hh["x"][i]],y=[hh["y"][i]],mode="markers",
            marker=dict(size=10,color=PALETTE[inspect_controller],symbol="circle"),
            name=f"{nice(inspect_controller)} · current"))
        fig.add_annotation(
            x=float(hh["x"][i])+0.28*math.cos(float(hh["theta"][i])),
            y=float(hh["y"][i])+0.28*math.sin(float(hh["theta"][i])),
            ax=float(hh["x"][i]),ay=float(hh["y"][i]),axref="x",ayref="y",
            showarrow=True,text="",arrowhead=2,arrowsize=0.8,
            arrowwidth=1.0,arrowcolor=PALETTE[inspect_controller])
        fig.add_trace(go.Scatter(x=[hh["carrot_x"][i]],y=[hh["carrot_y"][i]],mode="markers",
            marker=dict(size=12,color="#F59E0B"),name="Carrot"))
    fig.update_layout(xaxis_title="x (m)",yaxis_title="y (m)")
    xbounds=[path.xy[:,0]];ybounds=[path.xy[:,1]]
    for rr in chosen_runs:
        xbounds.append(rr.history["x"]);ybounds.append(rr.history["y"])
    all_x=np.concatenate(xbounds);all_y=np.concatenate(ybounds)
    pad=max(0.3,pos_tol+0.35)
    fig.update_xaxes(range=[float(np.min(all_x))-pad,float(np.max(all_x))+pad])
    fig.update_yaxes(range=[float(np.min(all_y))-pad,float(np.max(all_y))+pad])
    panel_plot(fig,580,True,key=f"trajectory-{inspect_path}-{cc}")
    if inspecting is not None:
        m=evaluate(inspecting,pos_tol,yaw_tol)
        a,b,c,d=st.columns(4)
        a.metric("Status",m["status"])
        b.metric("RMSE",f"{m['rmse_m']:.3f} m")
        c.metric("Settling time Ts",f"{m['settling_s']:.3f} s" if m["success"] else "Not reached")
        d.metric("ISE",f"{m['ise_m2s']:.3f} m²·s")
        if math.isfinite(inspecting.goal_reference_switch_s):
            st.caption(f"Stationary goal reference activated at t="
                       f"{inspecting.goal_reference_switch_s:.3f} s. "
                       "Nominal vR and omegaR are then zero; actual v and omega "
                       "remain controlled by the selected SMC equation.")
        # Distinguish arrival at the final position from heading convergence.
        # No rotate-in-place override is introduced: measured v and w reveal
        # whether the original controller naturally performs this behavior.
        hh=inspecting.history
        k=int(np.argmin(np.abs(hh["t"]-inspect_t)))
        xnow,ynow,theta_now=(float(hh[field][k]) for field in ("x","y","theta"))
        dx=float(goal[0])-xnow;dy=float(goal[1])-ynow
        ex_goal=math.cos(theta_now)*dx+math.sin(theta_now)*dy
        ey_goal=-math.sin(theta_now)*dx+math.cos(theta_now)*dy
        etheta_goal=wrap(float(path.yaw[-1])-theta_now)
        pos_ready=(math.hypot(dx,dy)<=pos_tol
                   and abs(ex_goal)<=pos_tol and abs(ey_goal)<=pos_tol)
        heading_ready=abs(math.degrees(etheta_goal))<=yaw_tol
        ec1,ec2,ec3,ec4,ec5=st.columns(5)
        ec1.metric("Final e_x",f"{ex_goal:+.3f} m")
        ec2.metric("Final e_y",f"{ey_goal:+.3f} m")
        ec3.metric("Final e_theta",f"{math.degrees(etheta_goal):+.2f}°")
        ec4.metric("Current v",f"{float(hh['v'][k]):+.3f} m/s")
        ec5.metric("Current omega",f"{float(hh['omega'][k]):+.3f} rad/s")
        if pos_ready and not heading_ready:
            if k==len(hh["t"])-1 and inspecting.failure:
                st.warning("Final position is within tolerance but heading was not "
                           "corrected before controller failure.")
            elif k==len(hh["t"])-1 and not m["success"]:
                st.warning("Final position is within tolerance but heading remained "
                           "outside the threshold when this run timed out.")
            elif abs(float(hh["v"][k]))<0.02 and abs(float(hh["omega"][k]))>0.05:
                st.info("Final position is within tolerance; heading is not. "
                        "Near-in-place rotation observed; controller remains active.")
            else:
                st.info("Final position is within tolerance but heading is not. "
                        "Controller remains active; no forced spin-in-place is applied.")
        elif pos_ready and heading_ready:
            st.caption("Both final position and heading tolerances are satisfied "
                       "(subject to the closed-path lap requirement).")

        if inspecting.failure:
            if m["success"]:
                st.caption(f"Note: continued simulation encountered a later failure at "
                           f"t={inspecting.failure_time:.3f}s, AFTER its first successful goal entry.")
            else:
                st.error(f"Controller failure at t={inspecting.failure_time:.3f}s: {inspecting.failure}")
    elif not chosen_runs:st.info("No trajectory saved for this experiment. Run it from Tab 1.")


with tab_control:
    st.subheader("Controller dynamics, singularity and reaching-law diagnostics")
    if inspecting is None:
        st.info("Select and run a controller to inspect tracking errors and sliding surfaces.")
    else:
        h=inspecting.history
        idx=int(np.argmin(np.abs(h["t"]-inspect_t)))
        prefix=f"{inspect_path}-{cc}-{inspect_controller}"
        st.latex(r"s_1="+SURFACES[inspect_controller][0]+r",\qquad s_2="+SURFACES[inspect_controller][1])
        st.caption(f"Reconstruction: {inspecting.command_type or 'direct velocity commands'}. "
                   "Physical wheel speed/acceleration limiting is "
                   + ("ON." if cfg.limit_physical else "OFF; singularity guards remain active."))
        a,b,c,d=st.tabs(["Tracking errors","Velocity & acceleration","Sliding surfaces","Phase portraits"])
        with a:
            f=go.Figure()
            for key,label,color in (("ex","e_x (m)","#2563EB"),
                                    ("ey","e_y (m)","#D97706"),
                                    ("etheta","e_theta (rad)","#A855F7"),
                                    ("signed_cross_track","Signed cross-track (m)","#0D9488")):
                f.add_trace(sample_line(h["t"],h[key],label,color))
            f.add_vline(x=inspect_t,line_color="#64748B",line_dash="dot")
            f.update_layout(xaxis_title="t (s)",yaxis_title="Tracking error (mixed units)")
            panel_plot(f,key=f"tracking-errors-{prefix}")
        with b:
            f=go.Figure()
            for key,label,color in (("v","Applied v (m/s)","#0D9488"),
                                    ("omega","Applied omega (rad/s)","#DC2626"),
                                    ("v_cmd","Requested v","#0D9488"),
                                    ("omega_cmd","Requested omega","#DC2626")):
                f.add_trace(sample_line(h["t"],h[key],label,color,
                            "dot" if key.endswith("_cmd") else None))
            f.add_vline(x=inspect_t,line_color="#64748B",line_dash="dot")
            f.update_layout(xaxis_title="t (s)",yaxis_title="Velocities (mixed units)")
            panel_plot(f,key=f"velocity-{prefix}")
            f=go.Figure()
            f.add_trace(sample_line(h["t"],h["vdot_cmd"],"Derived v_dot (m/s²)","#2563EB"))
            f.add_trace(sample_line(h["t"],h["wdot_cmd"],"Derived omega_dot (rad/s²)","#9333EA"))
            f.add_vline(x=inspect_t,line_color="#64748B",line_dash="dot")
            f.update_layout(xaxis_title="t (s)",yaxis_title="Commanded acceleration")
            panel_plot(f,320,key=f"accel-{prefix}")
        with c:
            f=go.Figure()
            f.add_trace(sample_line(h["t"],h["s1"],"Sliding surface s1","#2563EB"))
            f.add_trace(sample_line(h["t"],h["s2"],"Sliding surface s2","#9333EA"))
            f.add_hline(y=0,line_dash="dot",line_color="#64748B")
            f.add_vline(x=inspect_t,line_color="#64748B",line_dash="dot")
            f.update_layout(xaxis_title="t (s)",yaxis_title="Sliding variable (mixed units)")
            panel_plot(f,key=f"surfaces-time-{prefix}")
            if inspect_controller in ("I.4","II.3"):
                f=go.Figure()
                f.add_trace(sample_line(h["t"],h["ex"],
                             "Singular denominator e_x (m)","#DC2626"))
                f.add_hline(y=cfg.singular_guard,line_dash="dot",
                            line_color="#D97706",annotation_text="+ guard")
                f.add_hline(y=-cfg.singular_guard,line_dash="dot",
                            line_color="#D97706",annotation_text="- guard")
                f.add_hline(y=0,line_dash="dash",line_color="#64748B",
                            annotation_text="Singularity e_x=0")
                f.add_vline(x=inspect_t,line_color="#64748B",line_dash="dot")
                f.update_layout(title="Singularity monitor: division by e_x",
                                xaxis_title="Simulation time t (s)",
                                yaxis_title="Denominator e_x (m)")
                panel_plot(f,300,key=f"singularity-ex-{prefix}")
                st.caption(f"The I.4 and II.3 inversions divide by e_x. "
                           f"Guard threshold: |e_x| < {cfg.singular_guard:.4f} m. "
                           f"Regularization events in this run: {inspecting.regularization_events}.")
            elif inspect_controller in ("I.3","II.2"):
                f=go.Figure()
                f.add_trace(sample_line(h["t"],1+cfg.lam*h["ex"],
                             "Denominator D=1+lambda e_x","#DC2626"))
                f.add_hline(y=0,line_dash="dash",line_color="#64748B",
                            annotation_text="Singularity D=0")
                f.add_hline(y=cfg.singular_guard,line_dash="dot",
                            line_color="#D97706",annotation_text="+ guard")
                f.add_hline(y=-cfg.singular_guard,line_dash="dot",
                            line_color="#D97706",annotation_text="- guard")
                f.add_vline(x=inspect_t,line_color="#64748B",line_dash="dot")
                f.update_layout(title="Singularity monitor: D=1+lambda e_x",
                                xaxis_title="Simulation time t (s)",
                                yaxis_title="Dimensionless inversion denominator D")
                panel_plot(f,300,key=f"singularity-D-{prefix}")
                st.caption(f"The angular command is undefined for D=0 "
                           f"(e_x=-1/lambda). Guard: |D| < {cfg.singular_guard:.4f}. "
                           f"Regularization events: {inspecting.regularization_events}.")
        with d:
            st.markdown("**Phase portrait axis controls**")
            mode_col,ratio_col,auto_col=st.columns([2.3,1.6,1.2])
            with mode_col:
                phase_aspect=st.selectbox("Aspect ratio",
                    ("Independent (free zoom)","Equal axes (1:1)","Custom Y:X ratio"),
                    key="phase_aspect_mode")
            with ratio_col:
                phase_ratio=st.slider("Y:X scale ratio",0.1,10.0,1.0,0.1,
                    disabled=phase_aspect!="Custom Y:X ratio",
                    key="phase_aspect_ratio")
            with auto_col:
                st.write("")
                if st.button("Autoscale all",key="phase_auto_button"):
                    st.session_state.phase_zoom_reset=st.session_state.get("phase_zoom_reset",0)+1
            zoom_reset=st.session_state.get("phase_zoom_reset",0)
            phase_key_suffix=prefix+"-"+phase_aspect.replace(" ","-")+f"-{phase_ratio:.2f}-{zoom_reset}"
            def draw_phase(fig,height,chart_name):
                if phase_aspect=="Equal axes (1:1)":
                    fig.update_yaxes(scaleanchor="x",scaleratio=1)
                elif phase_aspect=="Custom Y:X ratio":
                    fig.update_yaxes(scaleanchor="x",scaleratio=phase_ratio)
                else:
                    fig.update_yaxes(scaleanchor=None)
                fig.update_xaxes(autorange=True)
                fig.update_yaxes(autorange=True)
                panel_plot(fig,height,False,key=f"{chart_name}-{phase_key_suffix}")
            st.caption("Zoom or pan with Plotly controls. Independent mode permits separate "
                       "horizontal and vertical scales; Autoscale resets the saved view.")

            # Project the algebraic sliding manifold s2=0 into the natural
            # robot-error coordinates for this particular controller.
            # Derivative-defined surfaces cannot be represented by a single
            # static line in the 2D error projection, so never invent one.
            projection=projected_manifold(inspect_controller,cfg.lam,cfg.mu)
            xval=np.asarray(h[projection.x_field],dtype=float)
            yval=np.asarray(h[projection.y_field],dtype=float)
            if projection.y_degrees:
                yval=np.degrees(yval)
            finite_x=xval[np.isfinite(xval)]
            if len(finite_x):
                xmin=min(float(np.min(finite_x)),0.0)
                xmax=max(float(np.max(finite_x)),0.0)
                xpad=max(0.05,0.10*(xmax-xmin))
                span=np.linspace(xmin-xpad,xmax+xpad,250)
            else:
                span=np.linspace(-1.,1.,250)
            manifold_y=projection.slope*span
            if projection.y_degrees:
                manifold_y=np.degrees(manifold_y)
            axis_names={"ex":"e_x (m)","ey":"e_y (m)","etheta":"e_theta"}
            ylabel="e_theta (degrees)" if projection.y_degrees else axis_names[projection.y_field]
            phase=go.Figure()
            if cfg.reaching_saturation:
                # In the projected plane s2 = a*(y - slope*x).
                # Thus s2=±phi2 are *exact* parallel boundaries around s2=0,
                # even when mu is negative (I.5).
                band_offset=cfg.phi2/abs(projection.y_coefficient)
                lower_y=projection.slope*span-band_offset
                upper_y=projection.slope*span+band_offset
                if projection.y_degrees:
                    lower_y=np.degrees(lower_y)
                    upper_y=np.degrees(upper_y)
                phase.add_trace(go.Scatter(
                    x=span,y=lower_y,mode="lines",
                    line=dict(color="#9333EA",dash="dot",width=1.3),
                    name="|s2| = phi2 (lower boundary)"))
                phase.add_trace(go.Scatter(
                    x=span,y=upper_y,mode="lines",fill="tonexty",
                    fillcolor="rgba(147,51,234,0.12)",
                    line=dict(color="#9333EA",dash="dot",width=1.3),
                    name="|s2| = phi2 (upper boundary)"))
            phase.add_trace(go.Scatter(
                x=span,y=manifold_y,mode="lines",name="Exact manifold: s2 = 0",
                line=dict(color="#16A34A",dash="dash",width=2.7)))
            phase.add_trace(go.Scatter(
                x=xval,y=yval,mode="lines",name="Observed robot errors",
                line=dict(color=PALETTE[inspect_controller],width=2)))
            phase.add_trace(go.Scatter(
                x=[0],y=[0],mode="markers",name="Error origin",
                marker=dict(size=10,color="#0D9488",symbol="cross")))
            phase.add_trace(go.Scatter(
                x=[xval[idx]],y=[yval[idx]],mode="markers",
                name="Current error phase (slider)",
                marker=dict(size=14,color="#F59E0B",symbol="circle",
                            line=dict(color="#111827",width=1))))
            phase.add_hline(y=0,line_color="#64748B",line_dash="dot",line_width=1)
            phase.add_vline(x=0,line_color="#64748B",line_dash="dot",line_width=1)
            phase.update_layout(
                title=f"Robot-error phase portrait — {projection.equation}",
                xaxis_title=axis_names[projection.x_field],yaxis_title=ylabel)
            draw_phase(phase,425,"phase-errors")
            st.caption(projection.caption + (
                " Purple boundaries mark |s2|=phi2, with the saturation layer "
                "|s2|<=phi2 shaded." if cfg.reaching_saturation else
                " Saturation is off; no boundary layer is drawn."))

            # The full two-surface manifold is the INTERSECTION of s1=0
            # and s2=0 (the origin), not an arbitrary curve in s1-s2 space.
            surf=go.Figure()
            bands=saturation_bands(cfg.reaching_saturation,cfg.phi1,cfg.phi2)
            if bands is not None:
                (sx0,sx1),(sy0,sy1)=bands
                surf.add_vrect(x0=sx0,x1=sx1,fillcolor="#2563EB",
                               opacity=0.11,line_width=0,layer="below")
                surf.add_hrect(y0=sy0,y1=sy1,fillcolor="#9333EA",
                               opacity=0.11,line_width=0,layer="below")
                for xval_boundary,name in ((sx0,"-phi1"),(sx1,"+phi1")):
                    surf.add_vline(x=xval_boundary,line_color="#2563EB",
                        line_dash="dot",line_width=1.4,
                        annotation_text=name,annotation_position="top left")
                for yval_boundary,name in ((sy0,"-phi2"),(sy1,"+phi2")):
                    surf.add_hline(y=yval_boundary,line_color="#9333EA",
                        line_dash="dot",line_width=1.4,
                        annotation_text=name,annotation_position="top right")
            surf.add_vline(x=0,line_color="#0D9488",line_dash="dash",
                           line_width=1.8,annotation_text="s1 = 0",
                           annotation_position="bottom right")
            surf.add_hline(y=0,line_color="#0D9488",line_dash="dash",
                           line_width=1.8,annotation_text="s2 = 0",
                           annotation_position="bottom left")
            surf.add_trace(go.Scatter(
                x=h["s1"],y=h["s2"],mode="lines",
                line=dict(color="#2563EB",width=2),
                name="Observed (s1(t), s2(t))"))
            surf.add_trace(go.Scatter(
                x=[0],y=[0],mode="markers",
                marker=dict(size=14,color="#0D9488",symbol="cross"),
                name="Sliding manifold: s1 = s2 = 0"))
            surf.add_trace(go.Scatter(
                x=[h["s1"][idx]],y=[h["s2"][idx]],mode="markers",
                marker=dict(size=14,color="#F59E0B",
                            line=dict(width=1,color="#111827")),
                name="Current surface phase (slider)"))
            surf.update_layout(
                title="Sliding surfaces: s1 = 0, s2 = 0 and their intersection",
                xaxis_title="s1 (surface units)",
                yaxis_title="s2 (surface units)")
            draw_phase(surf,425,"phase-surfaces")
            if bands is not None:
                st.caption("Green dashed axes: the two sliding surfaces. Their "
                    "intersection is the full manifold s1=s2=0. "
                    "Blue strip |s1| <= phi1; purple strip |s2| <= phi2. "
                    "Their overlap is the saturation boundary-layer region.")
            else:
                st.caption("Green dashed axes show s1=0 and s2=0. "
                           "Their intersection (0,0) is the full sliding manifold. "
                           "The amber dot follows the linked history slider. "
                           "Enable reaching-law saturation to show boundary layers.")
            for surface,gain in (("s1",cfg.k_d if inspect_controller.startswith("I") else
                                      cfg.k_x if inspect_controller=="II.2" else
                                      cfg.k_y if inspect_controller=="II.3" else cfg.k_theta),
                                 ("s2",cfg.k_a if inspect_controller.startswith("I") else cfg.k_s)):
                rate=(np.gradient(h[surface],h["t"]) if len(h["t"])>1
                      else np.full_like(h[surface],np.nan))
                jumps=(np.r_[False,np.diff(h["carrot_index"])!=0]
                       if len(h["t"]) else np.zeros(0,bool))
                rate[jumps]=np.nan
                if len(rate)>1:rate[:-1][jumps[1:]]=np.nan
                f=go.Figure()
                if cfg.reaching_saturation:
                    layer_width=cfg.phi1 if surface=="s1" else cfg.phi2
                    f.add_vrect(x0=-layer_width,x1=layer_width,
                                fillcolor="#9333EA",opacity=0.10,
                                line_width=0,layer="below")
                    f.add_vline(x=-layer_width,line_color="#9333EA",
                                line_dash="dot",line_width=1.3,
                                annotation_text="-phi")
                    f.add_vline(x=layer_width,line_color="#9333EA",
                                line_dash="dot",line_width=1.3,
                                annotation_text="+phi")
                f.add_trace(go.Scatter(x=h[surface],y=rate,mode="lines+markers",
                    marker=dict(size=3,color="#2563EB"),
                    line=dict(color="#2563EB",width=1.4),
                    name=f"Observed d{surface}/dt"))
                finite=h[surface][np.isfinite(h[surface])]
                if len(finite):
                    bounds=np.linspace(min(0,float(np.min(finite))),
                        max(0,float(np.max(finite))),100)
                    ideal=-gain*bounds
                    if cfg.reaching_saturation:
                        j=1 if surface=="s1" else 2
                        eta=getattr(cfg,f"eta{j}");phi=getattr(cfg,f"phi{j}")
                        ideal=ideal-eta*np.clip(bounds/phi,-1.,1.)
                    f.add_trace(sample_line(bounds,ideal,
                                 f"Ideal reaching rate for {surface}","#DC2626","dash"))
                if math.isfinite(float(rate[idx])):
                    f.add_trace(go.Scatter(x=[h[surface][idx]],y=[rate[idx]],
                        mode="markers",marker=dict(size=13,color="#F59E0B"),
                        name="Current surface/rate"))
                f.add_trace(go.Scatter(x=[0],y=[0],mode="markers",
                    marker=dict(size=9,color="#0D9488",symbol="cross"),
                    name="Ideal origin"))
                f.update_layout(title=f"Surface rate: d{surface}/dt versus {surface}",
                     xaxis_title=f"{surface} (surface units)",
                     yaxis_title=f"d{surface}/dt (surface units/s)")
                draw_phase(f,360,f"phase-rate-{surface}")
            st.caption("Rate estimates at carrot switches are omitted because the reference jumps. "
                       "The red line is the selected ideal law (-ks or -ks - eta sat(s/phi)) "
                       "on smooth intervals, not a guarantee of physical tracking.")


    with st.expander("Heading correction at/near the final position — six-controller test",expanded=False):
        st.caption("Start at or within the final XY tolerance with a heading error. "
                   "The reference is stationary (vR=omegaR=0). No alternate "
                   "heading controller or forced zero-linear-velocity rule is applied. "
                   "Zero offsets test a mathematically exact spin; small offsets test "
                   "whether the real law keeps its position while correcting heading.")
        pa,pb,pc=st.columns([2,2,2])
        with pa:
            spin_angle=st.slider("Heading error at start (degrees)",5,175,45,5,
                                 key="spin_probe_angle")
        with pb:
            spin_duration=st.slider("Maximum probe time (s)",2,20,8,1,
                                    key="spin_probe_duration")
        with pc:
            st.write("")
            do_spin=st.button("Test all six controllers",type="primary",
                              key="spin_probe_run")
        pxcol,pycol=st.columns(2)
        with pxcol:
            spin_x=st.slider("Initial X offset inside goal region (m)",-0.10,0.10,0.0,0.005,
                             key="spin_probe_x")
        with pycol:
            spin_y=st.slider("Initial Y offset inside goal region (m)",-0.10,0.10,0.0,0.005,
                             key="spin_probe_y")
        offsets_inside=math.hypot(spin_x,spin_y)<=cfg.pos_tolerance+1e-10
        if not offsets_inside:
            st.warning("Initial XY offset exceeds the final-position radius. "
                       "Reduce offsets before running this terminal-heading test.")
        probe_sig=(sig_for(cfg),spin_angle,spin_duration,spin_x,spin_y)
        if do_spin and offsets_inside:
            probe_cfg=replace(cfg,duration=float(spin_duration))
            results,errors={},{}
            for design in CONTROLLERS:
                try:
                    results[design]=simulate(
                        "point","a",design,probe_cfg,
                        initial_pose=(spin_x,spin_y,-math.radians(spin_angle)))
                except Exception as exc:
                    errors[design]=f"{type(exc).__name__}: {exc}"
            st.session_state.spin_probe_data=(probe_sig,results,errors)
        stored=st.session_state.get("spin_probe_data")
        if stored is not None and stored[0]==probe_sig:
            results,errors=stored[1],stored[2]
            rows=[]
            for design in CONTROLLERS:
                if design not in results:
                    rows.append({"Controller":nice(design),"Status":"ERROR",
                        "T_s (s)":None,"Max drift (m)":None,
                        "Max |v| (m/s)":None,"Max |omega| (rad/s)":None,
                        "Rotates in place":False,"Note":errors.get(design,"Execution error")})
                    continue
                run=results[design];metric=evaluate(run)
                hspin=run.history
                max_drift=float(np.max(np.hypot(hspin["x"]-spin_x,hspin["y"]-spin_y)))
                max_v=float(np.max(np.abs(hspin["v"])))
                max_w=float(np.max(np.abs(hspin["omega"])))
                is_spin=bool(metric["success"] and max_drift<=0.01
                             and max_v<=0.02 and max_w>0.05)
                rows.append({"Controller":nice(design),"Status":metric["status"],
                    "T_s (s)":round(metric["settling_s"],3) if metric["success"] else None,
                    "Max drift (m)":round(max_drift,5),
                    "Max |v| (m/s)":round(max_v,5),
                    "Max |omega| (rad/s)":round(max_w,4),
                    "Rotates in place":is_spin,
                    "Note":run.failure or ("Timeout" if not metric["success"] else "")})
            st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
            st.caption("Pass requires successful heading convergence with peak motion "
                       "from initial XY ≤1 cm, peak |v| ≤0.02 m/s and "
                       "peak |omega| >0.05 rad/s. "
                       "I.4 and II.3 may fail at the ex=0 singularity; guarded runs "
                       "use a modified inversion and are not exact SMC.")
            f=go.Figure()
            for design,run in results.items():
                hh=run.history
                heading_error=np.degrees(
                    np.arctan2(np.sin(-hh["theta"]),np.cos(-hh["theta"])))
                f.add_trace(sample_line(hh["t"],heading_error,
                            nice(design),PALETTE[design]))
            f.add_hline(y=cfg.heading_tolerance_deg,line_color="#0D9488",
                        line_dash="dot",annotation_text="+ heading tolerance")
            f.add_hline(y=-cfg.heading_tolerance_deg,line_color="#0D9488",
                        line_dash="dot",annotation_text="- heading tolerance")
            f.update_layout(title="Final heading error — pure-spin probe",
                            xaxis_title="Time (s)",yaxis_title="Heading error (deg)")
            panel_plot(f,365,key=f"spin-heading-{spin_angle}-{spin_duration}")
            colv,colw=st.columns(2)
            with colv:
                f=go.Figure()
                for design,run in results.items():
                    f.add_trace(sample_line(run.history["t"],run.history["v"],
                                nice(design),PALETTE[design]))
                f.update_layout(title="Applied linear velocity",xaxis_title="Time (s)",
                                yaxis_title="v (m/s)")
                panel_plot(f,320,key=f"spin-v-{spin_angle}-{spin_duration}")
            with colw:
                f=go.Figure()
                for design,run in results.items():
                    f.add_trace(sample_line(run.history["t"],run.history["omega"],
                                nice(design),PALETTE[design]))
                f.update_layout(title="Applied angular velocity",xaxis_title="Time (s)",
                                yaxis_title="omega (rad/s)")
                panel_plot(f,320,key=f"spin-w-{spin_angle}-{spin_duration}")
        else:
            st.caption("Run the probe to measure which controller can actually turn "
                       "while maintaining the correct XY position.")


with tab_rmse:
    st.subheader("Path accuracy, integrated error and settling time")
    same_case=[runs[(inspect_path,cc,c)] for c in CONTROLLERS
               if (inspect_path,cc,c) in runs]
    if not same_case:
        st.info("Run this experiment to compare goal convergence, ISE and cumulative RMSE.")
    else:
        plot_key=f"{inspect_path}-{cc}"
        f=go.Figure()
        for rr in same_case:
            tt=np.asarray(rr.history["t"])
            gd=np.asarray(rr.history["goal_distance"])
            f.add_trace(sample_line(tt,gd,nice(rr.controller),PALETTE[rr.controller]))
            met=evaluate(rr,pos_tol,yaw_tol)
            if met["success"]:
                f.add_vline(x=met["settling_s"],
                     line=dict(color=PALETTE[rr.controller],dash="dot",width=1))
        f.add_hline(y=pos_tol,line_dash="dash",line_color="#0D9488",
                    annotation_text="Final position tolerance")
        f.add_vline(x=inspect_t,line_dash="dot",line_color="#64748B")
        f.update_layout(xaxis_title="Simulation time (s)",yaxis_title="Distance to final pose (m)")
        panel_plot(f,key=f"goal-error-{plot_key}")
        if inspect_path!="point":
            xtrack_tol=st.slider("Cross-track inspection zone (m)",0.01,0.6,0.10,0.01,
                                 key="track_inspection_tolerance")
            f=go.Figure()
            for rr in same_case:
                f.add_trace(sample_line(rr.history["t"],
                    rr.history["signed_cross_track"],nice(rr.controller),PALETTE[rr.controller]))
            f.add_hrect(y0=-xtrack_tol,y1=xtrack_tol,
                        fillcolor="#94A3B8",opacity=0.15,line_width=0,
                        annotation_text="Cross-track inspection zone")
            f.add_hline(y=0,line_dash="dot",line_color="#64748B")
            f.add_vline(x=inspect_t,line_dash="dot",line_color="#64748B")
            f.update_layout(xaxis_title="Simulation time (s)",
                            yaxis_title="Signed cross-track error (m)")
            panel_plot(f,key=f"crosstrack-{plot_key}")
        f=go.Figure()
        for rr in same_case:
            t,rmse=cumulative_rmse(rr)
            every=max(1,round(cfg.log_dt/cfg.dt))
            f.add_trace(sample_line(t[::every],rmse[::every],
                      nice(rr.controller),PALETTE[rr.controller]))
            m=evaluate(rr,pos_tol,yaw_tol)
            if m["success"]:
                f.add_vline(x=m["settling_s"],line_color=PALETTE[rr.controller],
                            line_dash="dot",line_width=1)
        f.add_vline(x=inspect_t,line_dash="dot",line_color="#64748B")
        f.update_layout(title="Cumulative RMSE from start to time t",
                        xaxis_title="Simulation time (s)",yaxis_title="Cumulative RMSE (m)")
        panel_plot(f,key=f"cumulative-rmse-{plot_key}")
        f=go.Figure()
        for rr in same_case:
            t=np.asarray(rr.history["t"])
            f.add_trace(sample_line(t,rr.history["integral_e2"],
                       nice(rr.controller),PALETTE[rr.controller]))
        f.add_vline(x=inspect_t,line_dash="dot",line_color="#64748B")
        f.update_layout(title="ISE: cumulative squared geometric error",
                        xaxis_title="Simulation time (s)",
                        yaxis_title="ISE (m²·s)")
        panel_plot(f,key=f"cumulative-ISE-{plot_key}")
        out=[]
        for rr in same_case:
            m=evaluate(rr,pos_tol,yaw_tol)
            out.append({"Controller":nice(rr.controller),
                 "Status":m["status"],
                 "T_s (s)":round(m["settling_s"],3) if m["success"] else None,
                 "RMSE (m)":round(m["rmse_m"],4),
                 "ISE (m²·s)":round(m["ise_m2s"],4),
                 "Measured through (s)":round(m["evaluated_s"],3),
                 "Failure":m["failure"] if m["failure"] else
                           ("—" if m["success"] else "Goal not reached")})
        st.dataframe(pd.DataFrame(out),hide_index=True,use_container_width=True)
        st.caption("T_s is the first successful terminal-pose entry, where the "
                   "robot's v and omega are set to zero. Closed paths require a lap. "
                   "For singular/timeouts the RMSE and ISE are partial measurements; "
                   "T_s is undefined. ISE = integral(error² dt), computed at every 1 ms RK4 step.")


with tab_summary:
    st.subheader("Final scorecard · 25 experiments × 6 controllers")
    st.caption("Each controller cell contains T_s, RMSE and ISE. A REG tag means "
               "the singularity override intervened; such results use a modified "
               "controller law and cannot be interpreted as exact SMC. "
               "Point tests use distance to target rather than cross-track error.")
    all_meta={}
    rows=[]
    for path_name in PATHS:
        for case in STARTS:
            row={"Experiment":f"{NAMES[path_name]} / {case}"}
            for code in CONTROLLERS:
                key=(path_name,case,code)
                if key in runs:
                    m=evaluate(runs[key],pos_tol,yaw_tol)
                    all_meta[key]=m
                    ts=f"{m['settling_s']:.2f}" if m["success"] else "—"
                    rm=f"{m['rmse_m']:.3f}"
                    ise=f"{m['ise_m2s']:.3f}"
                    state="✓" if m["success"] else m["status"]
                    row[nice(code)]=f"{ts} s | {rm} m | {ise} m²s [{state}]"
                elif key in failures:
                    row[nice(code)]="ERROR"
                else:
                    row[nice(code)]="—"
            rows.append(row)
    summary=pd.DataFrame(rows)
    styles="""<style>
.smc-matrix-scroll{overflow:auto;max-height:860px;border:1px solid #a5b3c8;border-radius:9px;margin:9px 0}
.smc-matrix{border-collapse:separate;border-spacing:0;table-layout:fixed;min-width:1270px;width:100%;font-family:inherit}
.smc-matrix th{position:sticky;top:0;background:#e9eef5;color:#16243a;font-weight:700;
 z-index:2;border-bottom:1px solid #b6c4d2;padding:9px 4px;text-align:center;font-size:12px}
.smc-matrix td{border-bottom:1px solid #cbd5e1;border-right:1px solid #e2e8f0;padding:5px 3px;text-align:center}
.smc-matrix td.smc-path{background:#f1f5f9;color:#19283c;font-size:12px;font-weight:700;text-align:left;
 padding:7px 8px;position:sticky;left:0;z-index:1;width:126px}
.smc-matrix .smc-triplet{display:flex;gap:3px;justify-content:center}
.smc-matrix .smc-small{display:flex;flex-direction:column;align-items:center;justify-content:center;
 min-width:47px;flex:1;min-height:40px;padding:4px 1px;border-radius:5px;
 background:#edf1f7;color:#20334a;line-height:1.1}
.smc-matrix .smc-small b{font-size:10px;white-space:nowrap;margin-top:4px;font-variant-numeric:tabular-nums}
.smc-matrix .smc-small small{font-size:9px;font-weight:700;letter-spacing:0.02em}
.smc-matrix .smc-small.best{background:#c3f6d8;color:#11532f}
.smc-matrix .smc-small.bad{background:#ffe0e0;color:#8c2020}
.smc-matrix .smc-small.timeout{background:#fff0c5;color:#79521a}
.smc-matrix .smc-status{font-size:9px;font-weight:700;color:#334155;margin-bottom:3px}
.smc-matrix .smc-status.success{color:#0f7747}
.smc-matrix .smc-status.error{color:#b91c1c}
.smc-matrix .smc-status.timeout{color:#a16207}
</style>"""
    pieces=[styles,"<div class='smc-matrix-scroll'><table class='smc-matrix'>",
            "<thead><tr><th>Experiment</th>"]
    pieces.extend(f"<th>{html.escape(nice(n))}</th>" for n in CONTROLLERS)
    pieces.append("</tr></thead><tbody>")
    for path_name in PATHS:
        for case in STARTS:
            attempted=[((path_name,case,code),all_meta[(path_name,case,code)])
                       for code in CONTROLLERS
                       if (path_name,case,code) in all_meta]
            passed=[m for _,m in attempted if m["success"]]
            bests={}
            for metric in ("settling_s","rmse_m","ise_m2s"):
                bests[metric]=min((float(m[metric]) for m in passed),default=math.inf)
            label=f"{NAMES[path_name]} · {case}"
            pieces.append(f"<tr><td class='smc-path'>{html.escape(label)}</td>")
            for code in CONTROLLERS:
                key=(path_name,case,code)
                if key not in all_meta:
                    msg="ERROR" if key in failures else "NOT RUN"
                    css="bad" if key in failures else ""
                    pieces.append("<td><div class='smc-status error'>" + msg +
                                  "</div><div class='smc-triplet'>" +
                                  "".join(f"<span class='smc-small {css}'><small>{metric}</small><b>—</b></span>"
                                          for metric in ("T_s","RMSE","ISE"))+
                                  "</div></td>")
                    continue
                m=all_meta[key]
                success=bool(m["success"])
                status=("✓ SUCCESS" if success else m["status"])+(
                    f" · REG {m['regularization_events']}" if m["regularization_events"] else "")
                statuscss="success" if success else "timeout" if m["status"]=="TIMEOUT" else "error"
                note=(m["failure"] or
                      ("Goal not reached within simulation duration" if not success else
                       "Successful, zero inputs at goal"))
                if m["regularization_events"]:
                    note+=f"; {m['regularization_events']} guarded singularity interventions"
                pieces.append(f"<td title='{html.escape(note,quote=True)}'><div class='smc-status {statuscss}'>"
                              +html.escape(status)+"</div><div class='smc-triplet'>")
                for metric,caption,precision in (("settling_s","T_s",2),
                                                   ("rmse_m","RMSE",3),
                                                   ("ise_m2s","ISE",3)):
                    valid=math.isfinite(float(m[metric]))
                    val=f"{m[metric]:.{precision}f}" if valid else "—"
                    if not success:
                        color="timeout" if m["status"]=="TIMEOUT" else "bad"
                    else:
                        color=("best" if valid and float(m[metric])<=bests[metric]+1e-10
                               else "")
                    pieces.append(f"<span class='smc-small {color}'><small>{caption}</small>"
                                  f"<b>{val}</b></span>")
                pieces.append("</div></td>")
            pieces.append("</tr>")
    pieces.append("</tbody></table></div>")
    st.markdown("".join(pieces),unsafe_allow_html=True)
    st.caption("Green = best successful value in that experiment for the named metric; "
               "red = failed/singular; amber = timeout. The three values are never "
               "combined into a single numerical score. "
               "Failed-run RMSE and ISE are censored at failure/timeout.")
    with st.expander("Select a case / controller to inspect in Tabs 2–5"):
        st.dataframe(summary,hide_index=True,on_select=_summary_cell_callback,
                     selection_mode="single-cell",key="rmse_summary_selection",
                     use_container_width=True,height=760)
    failure_rows=[]
    for (path_name,case,code),m in all_meta.items():
        if not m["success"]:
            failure_rows.append({"Experiment":f"{NAMES[path_name]} / {case}",
                "Controller":nice(code),"Status":m["status"],
                "Evaluated through (s)":round(m["evaluated_s"],3),
                "T_s (s)":None,
                "Partial RMSE (m)":round(m["rmse_m"],4),
                "Partial ISE (m²·s)":round(m["ise_m2s"],4),
                "Regularizations":m["regularization_events"],
                "Reason":m["failure"] or "Goal tolerance not reached"})
    for (path_name,case,code),message in failures.items():
        failure_rows.append({"Experiment":f"{NAMES[path_name]} / {case}",
            "Controller":nice(code),"Status":"ERROR",
            "Evaluated through (s)":None,"T_s (s)":None,
            "Partial RMSE (m)":None,"Partial ISE (m²·s)":None,
            "Reason":message})
    with st.expander(f"Failure inspection · {len(failure_rows)} incomplete controller cases"):
        if failure_rows:
            st.dataframe(pd.DataFrame(failure_rows),hide_index=True,use_container_width=True)
        else:
            st.caption("No failed or incomplete cases in currently simulated results.")
    ranks=[]
    for code in CONTROLLERS:
        checked=[(p,c,code) for p in PATHS for c in STARTS if (p,c,code) in all_meta]
        passed=[all_meta[k] for k in checked if all_meta[k]["success"]]
        errors_count=sum((p,c,code) in failures for p in PATHS for c in STARTS)
        ranks.append({"Controller":nice(code),
            "Completed / 25":len(passed),"Attempted":len(checked)+errors_count,
            "Median T_s (s)":float(np.median([m["settling_s"] for m in passed]))
                if passed else math.nan,
            "Mean RMSE (m)":float(np.mean([m["rmse_m"] for m in passed]))
                if passed else math.nan,
            "Mean ISE (m²·s)":float(np.mean([m["ise_m2s"] for m in passed]))
                if passed else math.nan,
            "Singular":sum(all_meta[k]["status"]=="SINGULAR" for k in checked),
            "Guarded interventions":sum(all_meta[k]["regularization_events"] for k in checked),
            "Timeout / other failure":sum(all_meta[k]["status"] in ("TIMEOUT","FAILED") for k in checked),
            "Engine errors":errors_count})
    ranking=pd.DataFrame(ranks).sort_values(
        ["Completed / 25","Median T_s (s)","Mean RMSE (m)","Mean ISE (m²·s)","Singular"],
        ascending=[False,True,True,True,True],na_position="last")
    st.subheader("Controller ranking")
    st.caption("Priority: successful experiments, then median T_s, RMSE, ISE and singularities. "
               "Guarded-intervention counts are displayed separately; compare regularized "
               "runs against strict SMC runs with care. Point-goal and path errors "
               "are summarized separately by path family.")
    st.dataframe(ranking,hide_index=True,use_container_width=True)
    if len(all_meta)+len(failures)<25*len(CONTROLLERS):
        st.warning("Provisional ranking: fewer than 150 runs are available. "
                   "Only compare controllers that ran the same experiments.")
    by_path=[]
    for p in PATHS:
        for code in CONTROLLERS:
            data=[all_meta[(p,c,code)] for c in STARTS
                  if (p,c,code) in all_meta]
            passed=[m for m in data if m["success"]]
            by_path.append({"Path":NAMES[p],"Controller":nice(code),
                 "Attempted":len(data),"Successful":len(passed),
                 "Median T_s (s)":float(np.median([m["settling_s"] for m in passed]))
                                   if passed else math.nan,
                 "Mean RMSE (m)":float(np.mean([m["rmse_m"] for m in passed]))
                                   if passed else math.nan,
                 "Mean ISE (m²·s)":float(np.mean([m["ise_m2s"] for m in passed]))
                                   if passed else math.nan})
    with st.expander("Breakdown by path family",expanded=True):
        st.dataframe(pd.DataFrame(by_path),hide_index=True,use_container_width=True)
    st.download_button("Download 25 × 6 result matrix CSV",
        data=summary.to_csv(index=False).encode("utf-8"),
        file_name="smc_25x6_Ts_RMSE_ISE.csv",mime="text/csv")
    st.download_button("Download ranked controllers CSV",
        data=ranking.to_csv(index=False).encode("utf-8"),
        file_name="smc_controller_ranking.csv",mime="text/csv")
    if inspecting is not None:
        with st.expander("Export inspected controller histories",expanded=False):
            st.download_button("Download sampled time histories CSV",
                data=pd.DataFrame(inspecting.history).to_csv(index=False).encode("utf-8"),
                file_name=f"smc_{inspect_path}_{cc}_{inspect_controller.replace('.','')}_history.csv",
                mime="text/csv")

st.caption("Model scope: 1 ms kinematic RK4 and discrete robot-dependent carrot. "
           "Physical wheel limits, guarded singularity continuation and saturated reaching "
           "are optional. Results are numerical experiments, not a new full-pose stability proof.")