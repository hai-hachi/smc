"""Launch with: streamlit run app.py"""
from dataclasses import replace, asdict
import json
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from smc_lab.core import Config, CONTROLLERS, PATHS, CASES, make_path, make_replanned_path, simulate, batch
from smc_lab.phase import PHASE_PLANES, phase_portrait

st.set_page_config(page_title='SMC | Control Laboratory', page_icon='🧭', layout='wide')
st.markdown('''<style>
.block-container {padding-top:1.3rem;max-width:1600px}
[data-testid="stMetric"] {background:rgba(120,130,150,0.07);padding:12px;border-radius:10px}
</style>''',unsafe_allow_html=True)
st.title('SMC · Differential-Drive Control Lab')
st.caption('4 SMC laws × 4 start conditions × 4 paths · Python kinematic simulation · physical velocity/acceleration limits')

with st.sidebar:
    st.header('Experiment setup')
    mode_labels = {
        'Legacy circle (continuous)': 'legacy',
        'Nav2 Jazzy (sampled + circle interpolation)': 'nav2_jazzy',
        'Nav2 Rolling (sampled + along-path interpolation)': 'nav2_rolling',
        'Raw waypoint (no interpolation; diagnostic)': 'sampled_waypoint',
    }
    mode_label = st.selectbox('Carrot selection', list(mode_labels))
    carrot_mode = mode_labels[mode_label]
    st.caption('Nav2-like carrot geometry, not the entire RPP controller.')
    path=st.selectbox('Path',PATHS,index=3)
    path_resolution=st.select_slider('Discrete path resolution (m)',
        options=[0.02,0.04,0.05,0.1,0.2,0.3,0.5,1.0],value=0.04,
        help='Approximate distance between planner poses, not the controller dt.')
    show_waypoints=st.checkbox('Show discrete path points',value=True)
    case=st.selectbox('Starting pose',tuple(CASES)+('Custom',),index=1)
    default=CASES.get(case,(0.,0.,0.))
    dx=st.number_input('Longitudinal offset dx (m)',value=float(default[0]),step=0.25)
    dy=st.number_input('Lateral offset dy (m)',value=float(default[1]),step=0.25)
    dth=st.slider('Heading offset (deg)',-180.,180.,float(default[2]),5.)
    st.subheader('Reference and dynamics')
    speed=st.slider('Nominal reference speed (m/s)',0.0,1.0,0.40,0.01)
    lookahead=st.slider('Lookahead L (m)',0.0,3.0,0.60,0.05,
        help='Radial circle lookahead in Jazzy; along-path lookahead in Rolling.')
    with st.expander('Nav2 path lookahead settings', expanded=False):
        velocity_scaled=st.checkbox('Velocity-scaled lookahead',False,disabled=(carrot_mode=='legacy'))
        lookahead_time=st.slider('Lookahead time (s)',0.1,5.0,1.5,0.1)
        min_lookahead=st.slider('Min adaptive lookahead (m)',0.,3.,0.3,0.05)
        max_lookahead=st.slider('Max adaptive lookahead (m)',0.,5.,0.9,0.05)
        search_dist=st.slider('Max nearest-pose search (path m)',0.5,30.,10.,0.5)
        local_extent=st.slider('Approx. local path extent (m)',1.,25.,10.,0.5)
    curvature_window=st.slider('3-point curvature half-window (m)',0.05,0.80,0.14,0.01,
        help='Samples the path at carrot arc lengths s-h, s, s+h to calculate a signed circumcircle curvature. Smaller h is more local but more sensitive to sampled geometry.')
    duration=st.slider('Duration (s)',5.,90.,30.,1.)
    with st.expander('Dynamic Nav2-style replanning demo',expanded=False):
        replan_enabled=st.checkbox('Replace path during the run',False,
            help='Deterministic lateral detour with the same start and end. Not a collision-aware Nav2 planner.')
        replan_time=st.slider('Path update time (s)',0.5,float(duration),min(8.0,float(duration)),0.5)
        replan_offset=st.slider('Peak path detour (m)',-2.,2.,0.75,0.05)
    dt=st.select_slider('Controller dt (s)',options=[0.01,0.02,0.05,0.1],value=0.05)
    with st.expander('Robot motion limits',expanded=False):
        vmax=st.slider('Max linear speed (m/s)',0.1,2.,0.60,0.05)
        wmax=st.slider('Max angular speed (rad/s)',0.1,5.,1.50,0.1)
        amax=st.slider('Max linear accel (m/s²)',0.1,5.,1.0,0.1)
        alpha=st.slider('Max angular accel (rad/s²)',0.1,10.,2.0,0.2)
        reverse=st.checkbox('Allow reverse (full SMC only)',value=False)
        slowdown=st.slider('Endpoint slowdown length (m)',0.,3.,0.75,0.05)
    with st.expander('SMC tuning',expanded=True):
        ly=st.slider('lambda_y (1/m)',0.1,8.,2.5,0.1)
        lx=st.slider('lambda_x (1/m)',0.,3.,0.6,0.1)
        ks=st.slider('k_s (1/s)',0.1,6.,1.2,0.1)
        kx=st.slider('k_x (1/s)',0.1,4.,0.8,0.1)
        st.caption('SMC boundary-layer switching (separate from physical speed limits)')
        use_sat=st.checkbox('Enable sat(s / phi) switching',value=True,
            help='Disable to compare against the prior proportional-only controller.')
        eta=st.slider('eta: angular switching strength (rad/s)',0.,3.,0.40,0.05)
        phi=st.slider('phi: angular surface boundary width',0.01,2.,0.30,0.01)
        eta_x=st.slider('eta_x: full-SMC ex switching (m/s)',0.,2.,0.25,0.05,
            help='Only the full one- and two-surface controllers regulate ex with this term.')
        phi_x=st.slider('phi_x: ex boundary width (m)',0.01,2.,0.30,0.01)
        krho=st.slider('k_rho (1/s)',0.1,3.,0.8,0.1)
        stop=st.slider('Heading stop threshold (deg)',10.,180.,70.,5.)
        guard=st.number_input('Singularity threshold |1+lambda_y ex|',0.001,1.,0.06,0.01)
    with st.expander('Path geometry',expanded=True):
        length=st.slider('Path length (m)',4.,30.,14.,0.5)
        rad=st.slider('Circle radius (m)',0.3,8.,2.,0.1)
        zz_ang=st.slider('Zigzag heading change (deg)',5.,165.,90.,5.)
        st.caption('Zigzag uses straight legs and sharp corners (no rounding).')
        zz_leg=st.slider('Zigzag leg length (m)',0.5,7.,2.5,0.25)
        zz_turns=st.slider('Zigzag turns',1,12,5)
        smooth_min=st.slider('Smooth min local radius (m)',0.25,5.,0.9,0.05)
        smooth_max=st.slider('Smooth max local radius (m)',0.5,15.,4.,0.25)
        smooth_period=st.slider('Smooth curvature cycle length (m)',2.,20.,6.,0.5)
    with st.expander('Evaluation thresholds',expanded=False):
        settle_d=st.slider('Position tolerance (m)',0.02,1.,0.15,0.01)
        settle_th=st.slider('Heading tolerance (deg)',2.,45.,10.,1.)
        hold=st.slider('Required settle hold (s)',0.,5.,1.5,0.25)
        warmup=st.slider('RMSE warmup (s)',0.,15.,3.,0.5)

cfg=Config(path=path,dx0=dx,dy0=dy,dtheta_deg=dth,
    duration=duration,dt=dt,v_ref=speed,lookahead=lookahead,
    path_resolution=path_resolution,carrot_mode=carrot_mode,
    velocity_scaled_lookahead=velocity_scaled,lookahead_time=lookahead_time,
    min_lookahead_dist=min_lookahead,max_lookahead_dist=max_lookahead,
    nav2_max_search_dist=search_dist,nav2_local_extent=local_extent,
    curvature_window=curvature_window,replan_time=(replan_time if replan_enabled else 0.),
    replan_offset=replan_offset,length=length,
    circle_radius=rad,zigzag_angle_deg=zz_ang,zigzag_leg=zz_leg,zigzag_turns=zz_turns,smooth_radius_min=smooth_min,smooth_radius_max=smooth_max,
    smooth_period=smooth_period,lambda_y=ly,lambda_x=lx,k_s=ks,k_x=kx,k_rho=krho,
    use_saturation=use_sat,eta=eta,phi=phi,eta_x=eta_x,phi_x=phi_x,
    heading_stop_deg=stop,v_max=vmax,w_max=wmax,a_max=amax,alpha_max=alpha,
    allow_reverse=reverse,slowdown_dist=slowdown,settle_distance=settle_d,
    settle_heading_deg=settle_th,settle_hold=hold,warmup=warmup,singular_guard=guard)
try:
    cfg.validate()
except ValueError as exc:
    st.error(str(exc));st.stop()

st.info('The **truncated** laws deliberately omit omegaR and the full-law nonlinear denominator. '
    'The **full** laws include curvature feedforward and a singularity guard. '
    '**Boundary-layer switching is ' + ('ON' if cfg.use_saturation else 'OFF') + '**: '
    'angular switching = eta * sat(s / phi); full laws also regulate ex with eta_x * sat(ex / phi_x). '
    'Physical speed/acceleration clamps remain separate.')
st.warning('The selected carrot is robot-dependent. The SMC still uses nominal vR and omegaR from path curvature, not RPP carrot curvature. Nav2-style pruning is approximate: no costmap/TF, collision checking, reverse cusps, or RPP speed regulation.')


chosen=st.multiselect('Controllers to compare',CONTROLLERS,default=list(CONTROLLERS))
if not chosen:
    st.warning('Select at least one controller');st.stop()
path_obj=make_path(cfg)
runs=[simulate(cfg,name,path_obj) for name in chosen]

st.markdown('### Robot trajectory and reference')
fig=go.Figure()
fig.add_trace(go.Scatter(x=path_obj.x,y=path_obj.y,
    mode='lines+markers' if show_waypoints else 'lines',
    line=dict(color='#8b93a8',width=3,dash='dot'),marker=dict(size=5),
    customdata=np.column_stack((np.arange(len(path_obj.s)),path_obj.s)),
    hovertemplate='Pose #%{customdata[0]:.0f} / s=%{customdata[1]:.3f} m<extra></extra>',
    name='Discrete path points'))
replanned_path=make_replanned_path(path_obj,cfg.replan_offset) if cfg.replan_time>0 else None
if replanned_path is not None:
    fig.add_trace(go.Scatter(x=replanned_path.x,y=replanned_path.y,mode='lines',
        line=dict(color='#d97706',width=2,dash='dash'),name='Replanned path'))
for run in runs:
    h=run.history
    if not len(h['x']):continue
    fig.add_trace(go.Scatter(x=h['x'],y=h['y'],mode='lines',name=run.controller,
        customdata=np.column_stack([h['t'],h['path_error'],h['etheta']]),
        hovertemplate='x=%{x:.2f} m, y=%{y:.2f} m<br>t=%{customdata[0]:.2f} s<br>Path error=%{customdata[1]:.3f} m<br>Heading error=%{customdata[2]:.2f} rad<extra>%{fullData.name}</extra>'))
    fig.add_trace(go.Scatter(x=[h['x'][0]],y=[h['y'][0]],mode='markers',marker=dict(size=9,symbol='circle-open'),
        showlegend=False,name='Start'))
    fig.add_trace(go.Scatter(x=[h['x'][-1]],y=[h['y'][-1]],mode='markers',marker=dict(size=10,symbol='x'),
        showlegend=False,name='End'))
fig.update_layout(height=480,margin=dict(l=10,r=10,b=15,t=15),xaxis_title='X (m)',yaxis_title='Y (m)',
    legend=dict(orientation='h',y=-0.2),yaxis_scaleanchor='x',hovermode='closest')
st.plotly_chart(fig,use_container_width=True)
ds_actual=np.hypot(np.diff(path_obj.x),np.diff(path_obj.y))
st.caption(f'Path has {len(path_obj.s)} sampled poses. Requested spacing: {path_resolution:.3f} m; '
           f'median actual chord: {np.median(ds_actual):.3f} m; '
           f'min/max: {ds_actual.min():.3f}/{ds_actual.max():.3f} m. Mode: {mode_label}.')

with st.expander('Inspect discrete poses, carrot and interpolated segment', expanded=True):
    names_available = [r.controller for r in runs if len(r.history['t'])]
    if names_available:
        selected = st.selectbox('Controller to inspect', names_available, key='pp_inspect_controller')
        selected_run = next(r for r in runs if r.controller == selected)
        h = selected_run.history
        if len(h['t']) > 1:
            ti = st.slider('Simulation time to inspect (s)', 0.0, float(h['t'][-1]),
                           min(5.0, float(h['t'][-1])), step=float(cfg.dt),
                           key='pp_inspect_time')
        else:
            ti = float(h['t'][0])
            st.caption('Only one timestep was simulated (controller may have stopped early).')
        i = int(np.argmin(np.abs(h['t'] - ti)))
        cx, cy = float(h['x'][i]), float(h['y'][i])
        rx, ry = float(h['rx'][i]), float(h['ry'][i])
        inspect_path = replanned_path if (replanned_path is not None and h['path_revision'][i]) else path_obj
        proj_x, proj_y = inspect_path.sample(float(h['path_s'][i]))[:2]
        a = np.linspace(0., 2 * np.pi, 200)
        demo = go.Figure()
        demo.add_trace(go.Scatter(x=inspect_path.x,y=inspect_path.y,
            mode='lines+markers' if show_waypoints else 'lines',
            line=dict(width=2,color='#87909f'),marker=dict(size=5,color='#768da6'),
            customdata=np.arange(len(inspect_path.s)),
            hovertemplate='Path pose #%{customdata}<extra></extra>',name='Discrete path'))
        a_idx=int(h['carrot_segment_start'][i])
        b_idx=int(h['carrot_segment_end'][i])
        n_unique=len(inspect_path.s)-1 if inspect_path.closed else len(inspect_path.s)
        ia,ib=a_idx%n_unique,b_idx%n_unique
        demo.add_trace(go.Scatter(
            x=[inspect_path.x[ia],inspect_path.x[ib]],
            y=[inspect_path.y[ia],inspect_path.y[ib]],
            mode='lines+markers',line=dict(width=5,color='#a855f7'),
            marker=dict(size=12,color='#a855f7'),name='Bracketing path points'))
        demo.add_trace(go.Scatter(x=cx + h['lookahead_effective'][i] * np.cos(a),
            y=cy + h['lookahead_effective'][i] * np.sin(a),mode='lines',
            line=dict(color='#2563eb',width=2,dash='dash'),name='Lookahead circle'))
        demo.add_trace(go.Scatter(x=[cx,rx],y=[cy,ry],mode='lines',
            line=dict(color='#d97706',width=2),name='Carrot distance'))
        demo.add_trace(go.Scatter(x=[cx],y=[cy],mode='markers',
            marker=dict(symbol='square',size=14,color='#2563eb'),name='Robot'))
        demo.add_trace(go.Scatter(x=[proj_x],y=[proj_y],mode='markers',
            marker=dict(symbol='diamond',size=11,color='#10b981'),name='Closest point'))
        demo.add_trace(go.Scatter(x=[rx],y=[ry],mode='markers',
            marker=dict(symbol='circle',size=13,color='#d97706'),name='Carrot'))
        demo.update_layout(height=420,margin=dict(l=10,r=10,b=10,t=15),
            xaxis_title='X (m)',yaxis_title='Y (m)',yaxis_scaleanchor='x')
        st.plotly_chart(demo,use_container_width=True)
        b1,b2,b3,b4 = st.columns(4)
        b1.metric('Robot–carrot distance',f"{h['carrot_radial_distance'][i]:.3f} m")
        b2.metric('Effective lookahead',f"{h['lookahead_effective'][i]:.3f} m")
        b3.metric('Path curvature',f"{h['kappa_ref'][i]:+.3f} 1/m")
        b4.metric('PP carrot curvature',f"{h['kappa_pp'][i]:+.3f} 1/m")
        st.caption(f"Pruned nearest pose: #{int(h['carrot_nearest_index'][i])}; "
                   f"carrot segment: #{a_idx} to #{b_idx}; "
                   f"interpolation fraction: {h['carrot_segment_fraction'][i]:.3f}; "
                   f"nominal omegaR: {h['omegaR'][i]:+.3f} rad/s.")
        if h['carrot_fallback'][i]:
            st.info('The nearest first sampled pose or path endpoint was used.')
        if carrot_mode=='nav2_rolling':
            st.caption('Rolling measures lookahead along the path, not radially from the robot.')
        if carrot_mode=='sampled_waypoint':
            st.caption('Diagnostic: no interpolation, carrot must equal a sampled path pose.')
rows=[{'Controller':r.controller,**r.metrics} for r in runs]
results=pd.DataFrame(rows)
st.markdown('### Performance comparison')
important=['Controller','status','path_rmse_m','max_path_m','final_path_m','reference_rmse_m',
           'final_ex_m','final_ey_m','final_etheta_deg','settle_s','converged',
           'travel_m','angular_effort_rad','limited_pct','min_abs_den','carrot_fallback_pct']
st.dataframe(results[important].round(4),use_container_width=True,hide_index=True)
st.download_button('Download current metrics CSV',data=results.to_csv(index=False),file_name='smc_metrics.csv',mime='text/csv')

names=[r.controller for r in runs]
st.markdown('### Time histories')
tab_error,tab_cmd,tab_slide,tab_ref,tab_phase=st.tabs(['Tracking errors','Velocity commands','Sliding surfaces','Reference / geometry','Phase portraits'])

def lines(runset,series,labels,units):
    fig=make_subplots(rows=len(series),cols=1,shared_xaxes=True,vertical_spacing=0.08,
                      subplot_titles=labels)
    for idx,key in enumerate(series):
        for r in runset:
            h=r.history
            if not len(h['t']):continue
            y=h[key]*180/math.pi if units[idx]=='deg' else h[key]
            fig.add_trace(go.Scatter(x=h['t'],y=y,mode='lines',name=r.controller,
                legendgroup=r.controller,showlegend=idx==0),row=idx+1,col=1)
        fig.update_yaxes(title_text=units[idx],row=idx+1,col=1)
    fig.update_xaxes(title_text='Simulation time (s)',row=len(series),col=1)
    fig.update_layout(height=250*len(series),margin=dict(l=20,r=20,b=20,t=40),
                      legend=dict(orientation='h',y=-0.12))
    return fig

with tab_error:
    st.plotly_chart(lines(runs,['ex','ey','etheta','path_error'],['Longitudinal ex','Lateral ey','Heading eθ','Geometric path error'],['m','m','deg','m']),use_container_width=True)
with tab_cmd:
    st.plotly_chart(lines(runs,['v','omega','desired_v','desired_omega'],['Applied linear speed','Applied angular speed','Unclamped requested linear speed','Unclamped requested angular speed'],['m/s','rad/s','m/s','rad/s']),use_container_width=True)
with tab_slide:
    st.caption('For the one-surface full law: s1 = eθ + λy ey + λx ex. For two-surface full law: s1 = ex, s2 = eθ + λy ey. Truncated versions show s2 only.')
    st.plotly_chart(lines(runs,['s1','s2','denom','switch_omega_term','switch_v_term'],
        ['Sliding variable s1','Sliding variable s2','1 + lambda_y ex denominator',
         'Angular switching numerator term','Longitudinal ex switching term'],
        ['mixed','mixed','-','rad/s','m/s']),use_container_width=True)
    st.caption('Angular switching term is shown before division by the full-law denominator D. '
        'The one-surface full controller also couples the ex switching term into its angular numerator.')
with tab_ref:
    st.caption('Actual geometric target rates are finite differences of consecutive carrot positions/headings. '
        'The full SMC formulas currently receive **nominal** vR and omegaR, NOT these measured target rates.')
    st.plotly_chart(lines(runs,
        ['vR','omegaR','actual_ref_longitudinal','actual_ref_omega','actual_ref_lateral',
         'kappa_ref','kappa_pp','lookahead_effective','carrot_radial_distance','reference_s'],
        ['Nominal reference vR','Nominal angular feedforward omegaR',
         'Measured carrot longitudinal speed','Measured carrot angular rate',
         'Measured carrot lateral speed (unicycle mismatch)',
         'Three-point PATH curvature for SMC',
         'RPP steering curvature from carrot','Lookahead setting',
         'Euclidean robot-carrot distance','Reference path arc position'],
        ['m/s','rad/s','m/s','rad/s','m/s','1/m','1/m','m','m','m']),use_container_width=True)


with tab_phase:
    st.caption('Phase portraits show how each **simulated controller trajectory** moves through error/state space. '
        'Start = circle, end = X, arrows = direction of time. These are observed trajectories, not a vector field or a stability proof.')
    plane = st.selectbox('Phase plane', PHASE_PLANES, key='smc_phase_plane')
    arrows = st.checkbox('Show progression arrows', True, key='smc_phase_arrows')
    ideal = st.checkbox('Show ideal sliding reaching law', False, key='smc_phase_ideal',
        disabled=(plane != 'Angular sliding surface vs rate'),
        help='The theoretical ds/dt = -ks*s - eta*sat(s/phi); not generally the true derivative of the PP carrot tracking error.')
    portrait = go.Figure()
    palette = ['#636efa', '#ef553b', '#00cc96', '#ab63fa']
    rendered = 0
    for index, r in enumerate(runs):
        data = phase_portrait(r.history, r.controller, plane)
        xx, yy, tt = data['x'], data['y'], data['t']
        if len(xx) == 0:
            continue
        color = palette[CONTROLLERS.index(r.controller) % len(palette)]
        boundaries = np.r_[0, np.flatnonzero(data['break_before']), len(xx)]
        for j, (lo, hi) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            if hi <= lo: continue
            valid = np.isfinite(xx[lo:hi]) & np.isfinite(yy[lo:hi])
            if not np.any(valid): continue
            portrait.add_trace(go.Scattergl(
                x=np.where(valid, xx[lo:hi], np.nan),
                y=np.where(valid, yy[lo:hi], np.nan),
                customdata=tt[lo:hi], mode='lines',
                line=dict(width=2.5, color=color),
                name=r.controller, legendgroup=r.controller, showlegend=(j==0),
                hovertemplate='x=%{x:.3f}<br>y=%{y:.3f}<br>t=%{customdata:.2f} s<extra>%{fullData.name}</extra>'))
            rendered += 1
            if arrows and hi-lo > 2:
                # Use arrows in DATA coordinates, so their tips indicate actual
                # phase trajectory progression, including differing axis scales.
                for k in np.unique(np.linspace(lo+1, hi-1, min(7, hi-lo-1), dtype=int)):
                    previous = max(lo, k - max(1, (hi-lo)//75))
                    if not (np.isfinite(xx[k]) and np.isfinite(yy[k]) and
                            np.isfinite(xx[previous]) and np.isfinite(yy[previous])):
                        continue
                    if math.hypot(xx[k]-xx[previous], yy[k]-yy[previous]) < 1e-9:
                        continue
                    portrait.add_annotation(x=float(xx[k]), y=float(yy[k]),
                        ax=float(xx[previous]), ay=float(yy[previous]),
                        xref='x', yref='y', axref='x', ayref='y',
                        showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.5,
                        arrowcolor=color, opacity=0.85)
        for which, symbol, size in ((0, 'circle-open', 12), (-1, 'x', 11)):
            if np.isfinite(xx[which]) and np.isfinite(yy[which]):
                portrait.add_trace(go.Scatter(
                    x=[xx[which]], y=[yy[which]], mode='markers',
                    marker=dict(symbol=symbol, size=size, color=color, line=dict(width=2,color=color)),
                    name=('Start' if which==0 else 'End') + ': ' + r.controller,
                    legendgroup=r.controller, showlegend=False,
                    hovertemplate=('Start' if which==0 else 'End') +
                        '<br>x=%{x:.3f}<br>y=%{y:.3f}<extra>%{fullData.name}</extra>'))
    portrait.add_hline(y=0, line_width=1, line_dash='dot', line_color='#8993a5')
    portrait.add_vline(x=0, line_width=1, line_dash='dot', line_color='#8993a5')
    if plane == 'Angular sliding surface vs rate':
        portrait.add_vrect(x0=-cfg.phi, x1=cfg.phi, fillcolor='#6b7280',
            opacity=0.09, line_width=0,
            annotation_text='Boundary layer ±φ', annotation_position='top left')
        if ideal and rendered:
            magnitude = max((float(np.nanmax(np.abs(phase_portrait(r.history, r.controller, plane)['x'])))
                             for r in runs if len(r.history['t'])), default=1.)
            values = np.linspace(-max(magnitude, cfg.phi), max(magnitude, cfg.phi), 250)
            predicted = -cfg.k_s * values
            if cfg.use_saturation:
                predicted = predicted - cfg.eta * np.clip(values / cfg.phi, -1., 1.)
            portrait.add_trace(go.Scatter(x=values, y=predicted, mode='lines',
                line=dict(color='#666', width=2, dash='dash'),
                name='Ideal reaching law (not PP target dynamics)'))
    portrait.update_layout(height=590, margin=dict(l=15,r=15,b=15,t=20),
        xaxis_title=data['x_label'] if rendered else 'Phase X',
        yaxis_title=data['y_label'] if rendered else 'Phase Y',
        legend=dict(orientation='h',y=-0.18), hovermode='closest')
    st.plotly_chart(portrait, use_container_width=True)
    if not rendered:
        st.info('No valid phase samples: the selected controller may have stopped at initialization.')
    if 'rate' in plane.lower():
        st.caption('Observed rates are numerical time derivatives of simulated histories. '
            'A path replan can jump the carrot, so derivatives crossing the update are omitted; '
            'wrapped heading is unwrapped before differentiation. Sharp corners can still create abrupt changes.')
    if plane == 'Angular sliding surface vs rate':
        st.caption('Truncated controllers and full two-surface SMC use s = eθ + λy ey; '
            'full one-surface SMC uses s = eθ + λy ey + λx ex. '
            'The gray band shows |s| <= φ. Because the reference is a PP carrot, the ideal reaching law '
            'is a conceptual comparison, not a guaranteed trajectory.')
    if plane == 'Lateral error vs heading error':
        st.caption('Because the target is a positive-lookahead carrot, the phase origin need not be the '
            'equilibrium of geometric path following. Compare trajectories with path RMSE as well.')

with st.expander('Download full data and save/replay comparison'):
    all_hist=[]
    for r in runs:
        frame=pd.DataFrame(r.history)
        frame.insert(0,'controller',r.controller)
        all_hist.append(frame)
    st.download_button('Download trajectory histories CSV',pd.concat(all_hist).to_csv(index=False),
                       file_name='smc_trajectories.csv',mime='text/csv')
    st.download_button('Download configuration JSON',json.dumps(asdict(cfg),indent=2),
                       file_name='smc_config.json',mime='application/json')
    if 'saved_comparisons' not in st.session_state:st.session_state.saved_comparisons=[]
    if st.button('Save this comparison to session'):
        st.session_state.saved_comparisons.append({'config':asdict(cfg),'metrics':rows})
        st.success('Saved in this browser session (not on disk).')
    saved=st.session_state.saved_comparisons
    st.caption(f'{len(saved)} comparisons saved in this browser session')
    if saved:
        st.download_button('Export saved comparisons JSON',json.dumps(saved,indent=2,default=str),
                           file_name='smc_saved_comparisons.json',mime='application/json')
        if st.button('Clear saved comparisons'):st.session_state.saved_comparisons=[];st.rerun()

st.divider()
st.markdown('### Batch benchmark (4 paths × 4 starting poses × 4 controllers)')
st.caption('64 simulations for the selected sampled path resolution and carrot mode. Singular runs are retained.')
if st.button('Run all 64 cases',type='primary'):
    with st.spinner('Running benchmark...'):
        table=pd.DataFrame(batch(cfg))
    st.session_state['batch_table']=table
if 'batch_table' in st.session_state:
    table=st.session_state['batch_table']
    st.dataframe(table.round(4),use_container_width=True,hide_index=True)
    chart=go.Figure()
    for name in CONTROLLERS:
        sub=table[table['controller']==name]
        chart.add_trace(go.Bar(name=name,x=[f"{p} / {c}" for p,c in zip(sub['path'],sub['case'])],
                               y=sub['path_rmse_m']))
    chart.update_layout(barmode='group',height=460,yaxis_title='Path RMSE (m)',
                        xaxis_tickangle=-35,margin=dict(l=15,r=15,b=25,t=15))
    st.plotly_chart(chart,use_container_width=True)
    st.download_button('Download all 64 metrics CSV',table.to_csv(index=False),
                       file_name='smc_batch_64.csv',mime='text/csv')

st.caption('Kinematic simulation only. Dynamic replanning demo uses a synthetic lateral path detour; '
    'there is no live Nav2/Gazebo integration or collision-avoidance planner.')