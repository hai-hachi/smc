"""Reproducible six-controller SMC study with discrete 5 cm paths and 1 ms RK4.

The reference is a robot-dependent discrete lookahead waypoint with nominal
path-curvature feedforward, NOT a feasible differentiable reference trajectory.
The mathematical reaching proofs in docs/smc_math.tex therefore do not directly
apply to these simulations. Controller singularities are reported, not patched.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal
import numpy as np

try:
    from numba import njit
except ImportError:  # the reference implementation remains functional without JIT
    def njit(*args, **kwargs):
        def identity(fn):
            return fn
        return identity

PATHS = ("point", "straight", "rectilinear", "circle", "sine")
STARTS = {
    "a": (-1.0, 0.0, 0.0),
    "b": (-2.0, 1.0, -5.0),
    "c": (0.0, 1.0, 15.0),
    "d": (-2.0, -1.0, -135.0),
    "e": (0.0, 0.0, 180.0),
}
START_LABELS = {
    "a": "x offset",
    "b": "diagonal offset",
    "c": "y offset",
    "d": "negative diagonal",
    "e": "reverse heading",
}
CONTROLLERS = ("I.3", "I.4", "I.5", "II.2", "II.3", "II.4")
CONTROLLER_LABELS = {
    "I.3": "e_x-2nd order",
    "I.4": "e_y-2nd order",
    "I.5": "e_theta-2nd order",
    "II.2": "e_x-1st order",
    "II.3": "e_y-1st order",
    "II.4": "e_theta-1st order",
}

SURFACES = {
    "I.3": (r"\dot e_x+c_xe_x", r"e_\theta+\lambda e_y"),
    "I.4": (r"\dot e_y+c_ye_y", r"e_\theta+\lambda e_x"),
    "I.5": (r"\dot e_\theta+c_\theta e_\theta", r"e_x+\mu e_y"),
    "II.2": (r"e_x", r"e_\theta+\lambda e_y"),
    "II.3": (r"e_y", r"e_\theta+\lambda e_x"),
    "II.4": (r"e_\theta", r"e_y+\mu e_x"),
}
WHEEL_RADIUS_M = 0.05
WHEEL_BASE_M = 0.420
WHEEL_MAX_RPM = 100.0
WHEEL_MAX_MPS = 2.0 * math.pi * WHEEL_RADIUS_M * WHEEL_MAX_RPM / 60.0
WHEEL_ACCEL_MAX = WHEEL_MAX_MPS / 0.25


@njit(cache=True)
def clamp(x: float, a: float, b: float) -> float:
    return min(b, max(a, x))


def wrap(x: float) -> float:
    return math.atan2(math.sin(x), math.cos(x))


@dataclass(frozen=True)
class StudyConfig:
    # Do not couple path resolution or RK4 physics steps to controller updates.
    path_spacing: float = 0.05
    dt: float = 0.001
    control_dt: float = 0.01
    duration: float = 90.0
    v_ref: float = 0.30
    lookahead: float = 0.60
    limit_physical: bool = False  # rated wheel speed / acceleration envelope
    ignore_singularity: bool = False  # guarded denominator continuation; requires physical limits
    reaching_saturation: bool = False  # -k*s - eta*sat(s/phi), default pure exponential
    eta1: float = 0.3
    eta2: float = 0.3
    phi1: float = 0.2
    phi2: float = 0.2
    pos_tolerance: float = 0.10
    heading_tolerance_deg: float = 5.0
    initial_heading: bool = False  # one-shot alignment to carrot bearing
    k_initial: float = 3.0
    initial_heading_tolerance_deg: float = 5.0
    terminal_heading: bool = False  # optional hard switch inside final position radius
    k_h: float = 3.0  # independent final heading reaching gain
    c_x: float = 1.0
    c_y: float = 1.0
    c_theta: float = 1.4
    lam: float = 2.0
    mu: float = 1.0
    k_d: float = 1.8
    k_a: float = 2.0
    k_x: float = 1.2
    k_y: float = 1.2
    k_theta: float = 1.8
    k_s: float = 2.0
    singular_guard: float = 0.01
    log_dt: float = 0.02

    def validate(self) -> "StudyConfig":
        for key in ("dt", "control_dt", "duration", "path_spacing", "lookahead", "pos_tolerance",
                    "c_x", "c_y", "c_theta", "lam", "k_d", "k_a", "k_x", "k_y",
                    "k_theta", "k_s", "k_h", "k_initial", "singular_guard", "log_dt"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if not 0 < self.path_spacing <= 0.05 + 1e-10:
            raise ValueError("Study fixes path pose resolution to <= 0.05 m")
        if self.v_ref < 0 or not math.isfinite(self.v_ref):
            raise ValueError("v_ref must be nonnegative")
        if not isinstance(self.initial_heading, bool):
            raise ValueError('initial_heading must be a boolean')
        if not 0 < self.initial_heading_tolerance_deg <= 180:
            raise ValueError('Initial heading tolerance must lie in (0,180] degrees')
        if not isinstance(self.terminal_heading, bool):
            raise ValueError('terminal_heading must be a boolean')
        if not isinstance(self.limit_physical, bool):
            raise ValueError('limit_physical must be a boolean')
        if not isinstance(self.ignore_singularity, bool) or not isinstance(self.reaching_saturation, bool):
            raise ValueError('Controller toggles must be booleans')
        if self.ignore_singularity and not self.limit_physical:
            raise ValueError('Ignoring singularities requires physical wheel limits')
        if not all(math.isfinite(x) and x >= 0.0 for x in (self.eta1,self.eta2)):
            raise ValueError('Reaching switching gains must be nonnegative')
        if not all(math.isfinite(x) and x > 0.0 for x in (self.phi1,self.phi2)):
            raise ValueError('Reaching boundary layers must be positive')
        if self.mu == 0 or not math.isfinite(self.mu):
            raise ValueError("mu must be nonzero")
        if not 0 < self.heading_tolerance_deg <= 180:
            raise ValueError("Heading tolerance must lie in (0,180] degrees")
        if abs(self.control_dt / self.dt - round(self.control_dt / self.dt)) > 1e-9:
            raise ValueError("control_dt must be an integer multiple of RK4 dt")
        if abs(self.log_dt / self.dt - round(self.log_dt / self.dt)) > 1e-9:
            raise ValueError("log_dt must be an integer multiple of RK4 dt")
        return self


@dataclass(frozen=True)
class PathData:
    kind: str
    xy: np.ndarray             # (N,2); closed shapes include duplicate end pose
    yaw: np.ndarray            # tangent headings
    arc: np.ndarray            # cumulative polyline chord length
    kappa: np.ndarray          # signed curvature from adjacent path poses
    closed: bool

    @property
    def length(self) -> float:
        return float(self.arc[-1])

    @property
    def last_segment(self) -> int:
        return max(0, len(self.xy)-2)


@dataclass
class Run:
    path: str
    start: str
    controller: str
    config: StudyConfig
    path_data: PathData
    history: dict[str, np.ndarray]
    # fine[k] is recorded every RK4 physics step; no graph-decimation bias.
    fine: dict[str, np.ndarray]
    failure: str = ""
    failure_time: float = math.nan
    command_type: str = ""
    limit_fraction: float = 0.0
    carrot_jumps: int = 0
    stop_time: float = math.nan
    regularization_events: int = 0
    guarded_updates: int = 0
    controller_updates: int = 0


def _chord_resample(polyline: np.ndarray, spacing: float, closed: bool) -> np.ndarray:
    """Resample input polyline at <= spacing chord length, keeping vertices."""
    out = [np.asarray(polyline[0], dtype=float)]
    for a,b in zip(polyline[:-1], polyline[1:]):
        d = math.dist(a,b)
        for k in range(1, max(1, math.ceil(d / spacing)) + 1):
            count = max(1, math.ceil(d / spacing))
            out.append(np.asarray(a, dtype=float) + (np.asarray(b)-np.asarray(a)) * (k / count))
    arr = np.asarray(out)
    if closed and np.linalg.norm(arr[0] - arr[-1]) > 1e-8:
        raise ValueError("Closed path needs explicit closing vertex")
    return arr


def _kappa_at(points: np.ndarray, i: int, closed: bool) -> float:
    n = len(points)
    if n < 3:
        return 0.0
    if closed:
        unique = n - 1
        j = i % unique
        a,b,c = points[(j-1)%unique], points[j], points[(j+1)%unique]
    else:
        j = min(max(i, 1), n-2)
        a,b,c = points[j-1],points[j],points[j+1]
    ab=b-a;bc=c-b;ac=c-a
    den = float(np.linalg.norm(ab)*np.linalg.norm(bc)*np.linalg.norm(ac))
    return float(2*(ab[0]*ac[1]-ab[1]*ac[0])/den) if den>1e-12 else 0.0


def make_path(kind: str, spacing: float = 0.05) -> PathData:
    if kind not in PATHS:
        raise ValueError(f"Unknown path {kind}")
    if not 0 < spacing <= 0.05 + 1e-10:
        raise ValueError("Path spacing must be <= 0.05 m")
    if kind == "point":
        return PathData(kind, np.array([[0.,0.]]), np.array([0.]),
                        np.array([0.]), np.array([0.]), False)
    if kind == "straight":
        vertices = np.array([[0.,0.],[8.,0.]])
    elif kind == "rectilinear":
        # Open stepped polyline: _|¯|_ (four exact 90-degree turns).
        # Start and finish have different positions; there is no lap.
        vertices = np.array([[0.,0.],[2.,0.],[2.,2.],[4.,2.],[4.,0.],[6.,0.]])
    elif kind == "circle":
        # One actual discrete pose every <=5 cm of arc, not a 5 cm map grid.
        n = max(16, math.ceil(2*math.radians(300)/spacing))
        t = np.linspace(0.,math.radians(300),n+1)
        vertices = np.column_stack([2.0*np.sin(t),2.0*(1-np.cos(t))])
    else:
        # Evaluate the smooth curve densely, then resample at approximately
        # uniform 5 cm *arc length*, rather than retaining every dense vertex.
        xs = np.linspace(0.,8.,max(1001, math.ceil(8/(spacing/8))+1))
        dense = np.column_stack((xs, 0.75*np.sin(math.pi*xs/2)))
        cum = np.r_[0., np.cumsum(np.hypot(np.diff(dense[:,0]),np.diff(dense[:,1])))]
        arc_samples = np.linspace(0.,cum[-1],math.ceil(cum[-1]/spacing)+1)
        vertices = np.column_stack((np.interp(arc_samples,cum,dense[:,0]),
                                    np.interp(arc_samples,cum,dense[:,1])))
    closed=False
    pts=_chord_resample(vertices,spacing,closed)
    ds=np.hypot(np.diff(pts[:,0]),np.diff(pts[:,1]))
    if np.min(ds)<=1e-9 or np.max(ds)>spacing+1e-8:
        raise ValueError("Degenerate or too widely spaced generated path")
    arc=np.r_[0.,np.cumsum(ds)]
    tangent=np.unwrap(np.arctan2(np.diff(pts[:,1]),np.diff(pts[:,0])))
    if kind == "circle":
        # Exact continuous tangent of the underlying analytic circle.
        yaw=np.linspace(0.,math.radians(300),len(pts))
    elif closed:
        # Heading is the outgoing tangent at every vertex, including the seam.
        yaw=np.r_[tangent, tangent[0]]
    else:
        yaw=np.r_[tangent,tangent[-1]]
    kappa=np.asarray([_kappa_at(pts,i,closed) for i in range(len(pts))])
    return PathData(kind,pts,yaw,arc,kappa,closed)


def start_pose(path: PathData, case: str) -> tuple[float,float,float]:
    dx,dy,dtheta=STARTS[case]
    x,y=map(float,path.xy[0])
    theta=float(path.yaw[0])
    return (x+dx*math.cos(theta)-dy*math.sin(theta),
            y+dx*math.sin(theta)+dy*math.cos(theta),
            theta+math.radians(dtheta))


@njit(cache=True)
def _project_numeric(xy, arc, x, y, last, first_call):
    n = xy.shape[0]
    if n==1:
        return math.hypot(x-xy[0,0],y-xy[0,1]),0.,0
    lo=max(0,last-(0 if first_call else 4))
    hi=min(n-2,last+35)
    best=1e99
    bs=0.
    bi=last
    for j in range(lo,hi+1):
        ax=xy[j,0];ay=xy[j,1]
        dx=xy[j+1,0]-ax;dy=xy[j+1,1]-ay
        den=dx*dx+dy*dy
        if den<=1e-15:
            continue
        frac=((x-ax)*dx+(y-ay)*dy)/den
        if frac<0.:frac=0.
        elif frac>1.:frac=1.
        ddx=x-ax-frac*dx;ddy=y-ay-frac*dy
        d2=ddx*ddx+ddy*ddy
        if d2<best:
            best=d2
            bi=j
            bs=arc[j]+frac*(arc[j+1]-arc[j])
    return math.sqrt(best),bs,bi


def _project(path: PathData, x: float, y: float, last: int,
             first_call: bool=False) -> tuple[float,float,int]:
    return _project_numeric(path.xy,path.arc,x,y,last,first_call)


def _carrot_index(path: PathData, x: float, y: float, nearest_idx: int,
                  lookahead: float) -> int:
    """Select *sampled* first waypoint beyond radius, no interpolation."""
    if len(path.xy)==1:return 0
    nuniq=len(path.xy)-1 if path.closed else len(path.xy)
    begin=max(0,nearest_idx)
    for k in range(begin, begin+nuniq+1 if path.closed else nuniq):
        j=k % nuniq if path.closed else k
        if (path.xy[j,0]-x)**2+(path.xy[j,1]-y)**2 >= lookahead**2:
            return j
    return min(begin,nuniq-1) if path.closed else nuniq-1


def carrot_reference(path, x, y, nearest_idx, lookahead, speed):
    """First forward exit intersection; outside-path fallback is nearest forward projection."""
    if len(path.xy)==1:
        return _reference(path,0,speed)
    j0=min(max(0,nearest_idx),len(path.xy)-2)
    for j in range(j0,len(path.xy)-1):
        a,b=path.xy[j],path.xy[j+1]
        d=b-a; f=a-np.array([x,y])
        aa=float(d@d); bb=float(f@d); cc=float(f@f)-lookahead**2
        disc=bb*bb-aa*cc
        if disc>=-1e-12:
            u=(-bb+math.sqrt(max(0.,disc)))/aa
            if -1e-9<=u<=1+1e-9:
                return _interpolated_reference(path,j,clamp(u,0.,1.),speed)
    # No forward exit: use endpoint if inside radius, otherwise projection.
    if math.dist(path.xy[-1],(x,y))<=lookahead:
        return _interpolated_reference(path,len(path.xy)-2,1.,speed)
    a,b=path.xy[j0],path.xy[j0+1]; d=b-a
    u=float((np.array([x,y])-a)@d/(d@d))
    return _interpolated_reference(path,j0,clamp(u,0.,1.),speed)


def _interpolated_reference(path,j,u,speed):
    a,b=path.xy[j],path.xy[j+1]
    p=a+u*(b-a)
    # i is the upper endpoint of the intersected segment (i-1,i).
    left=path.xy[max(0,j-1)]; right=path.xy[min(len(path.xy)-1,j+2)]
    ab=p-left; ac=right-left; bc=right-p
    den=float(np.linalg.norm(ab)*np.linalg.norm(ac)*np.linalg.norm(bc))
    k=float(2*(ab[0]*ac[1]-ab[1]*ac[0])/den) if den>1e-12 else float(path.kappa[j if u<.5 else j+1])
    heading=float(path.yaw[j]+u*wrap(float(path.yaw[j+1]-path.yaw[j])))
    return Ref(j+1,float(p[0]),float(p[1]),heading,speed,speed*k,k)


def _error(x: float,y:float,theta:float,rx:float,ry:float,rth:float):
    dx=rx-x;dy=ry-y
    c=math.cos(theta);s=math.sin(theta)
    return (c*dx+s*dy,-s*dx+c*dy,wrap(rth-theta))


@dataclass(frozen=True)
class Ref:
    idx: int
    x: float
    y: float
    heading: float
    v: float
    omega: float
    curvature: float


def _reference(path: PathData, idx: int, speed: float) -> Ref:
    rv=0.0 if path.kind=="point" else speed
    return Ref(idx,float(path.xy[idx,0]),float(path.xy[idx,1]),
               float(path.yaw[idx]),rv,float(rv*path.kappa[idx]),float(path.kappa[idx]))


class SingularController(ArithmeticError):
    pass


@dataclass
class _CommandMemory:
    vint: float = 0.0
    wint: float = 0.0
    regularizations: int = 0


def _reaching_term(s:float,k:float,eta:float,phi:float,enabled:bool) -> tuple[float,float]:
    """Return R(s) and dR/ds for ds/dt = -R(s).

    sat(z)=clip(z,-1,1); the derivative is piecewise, with the
    interior slope selected at |z|==1 as a documented numerical convention.
    """
    if not enabled:
        return k*s,k
    z=s/phi
    sat_value=clamp(z,-1.0,1.0)
    slope=1.0/phi if abs(z)<1.0 else 0.0
    return k*s+eta*sat_value,k+eta*slope


def _safe_denominator(value:float,cfg:StudyConfig,memory:_CommandMemory,
                      label:str) -> float:
    """Regularize only in the opt-in physically limited experiment.

    This is NOT the exact inverse reaching law near a singularity. Every
    intervention is counted for the final experiment diagnostics.
    """
    if abs(value)>=cfg.singular_guard:
        return value
    if not cfg.ignore_singularity:
        raise SingularController(label)
    memory.regularizations+=1
    return math.copysign(cfg.singular_guard,value if value != 0 else 1.0)


def controller_command(name: str, cfg: StudyConfig, pose: tuple[float,float,float],
                       v: float, w: float, ref: Ref, memory: _CommandMemory,
                       update_dt: float) -> dict[str,float]:
    """Six surface inversions: exponential or explicit boundary-layer reaching.

    Reference vR,omegaR are held over each control interval. The switching
    law is optional and extends the equations of docs/smc_math.tex.
    """
    ex,ey,eth=_error(*pose,ref.x,ref.y,ref.heading)
    vr,wr=ref.v,ref.omega
    dex=vr*math.cos(eth)-v+w*ey
    dey=vr*math.sin(eth)-w*ex
    deth=wr-w
    Fx=-vr*wr*math.sin(eth)+2*vr*w*math.sin(eth)-w*w*ex
    Fy=vr*wr*math.cos(eth)-2*vr*w*math.cos(eth)+w*v-w*w*ey
    s1=s2=0.;dcv=dcw=0.;method="direct"
    def reach1(val,k):
        return _reaching_term(val,k,cfg.eta1,cfg.phi1,cfg.reaching_saturation)
    def reach2(val,k):
        return _reaching_term(val,k,cfg.eta2,cfg.phi2,cfg.reaching_saturation)
    if name=="I.3":
        s1=dex+cfg.c_x*ex;s2=eth+cfg.lam*ey
        r1,_=reach1(s1,cfg.k_d);r2,dr2=reach2(s2,cfg.k_a)
        D=_safe_denominator(1+cfg.lam*ex,cfg,memory,
                            "D = 1 + lambda*e_x near zero")
        wc=(wr+cfg.lam*vr*math.sin(eth)+r2)/D
        # d(r2)/dt = -(dR2/ds2)*r2 on each smooth segment.
        dw_alg=(cfg.lam*vr*math.cos(eth)*deth-dr2*r2-cfg.lam*wc*dex)/D
        dcv=Fx+ey*dw_alg+cfg.c_x*dex+r1
        memory.vint+=dcv*update_dt
        if cfg.limit_physical:
            memory.vint=clamp(memory.vint,-WHEEL_MAX_MPS,WHEEL_MAX_MPS)
        vc=memory.vint;method="integrated v_dot; direct omega"
    elif name=="I.4":
        s1=dey+cfg.c_y*ey;s2=eth+cfg.lam*ex
        r1,_=reach1(s1,cfg.k_d);r2,_=reach2(s2,cfg.k_a)
        D=_safe_denominator(ex,cfg,memory,"e_x near zero in omega_dot / e_x")
        dcw=(Fy+cfg.c_y*dey+r1)/D
        memory.wint+=dcw*update_dt
        if cfg.limit_physical:
            memory.wint=clamp(memory.wint,-2*WHEEL_MAX_MPS/WHEEL_BASE_M,
                              2*WHEEL_MAX_MPS/WHEEL_BASE_M)
        wc=memory.wint
        vc=vr*math.cos(eth)+wr/cfg.lam+(ey-1/cfg.lam)*wc+r2/cfg.lam
        method="direct v; integrated omega_dot"
    elif name=="I.5":
        s1=deth+cfg.c_theta*eth;s2=ex+cfg.mu*ey
        r1,_=reach1(s1,cfg.k_d);r2,_=reach2(s2,cfg.k_a)
        dcw=cfg.c_theta*deth+r1
        memory.wint+=dcw*update_dt
        if cfg.limit_physical:
            memory.wint=clamp(memory.wint,-2*WHEEL_MAX_MPS/WHEEL_BASE_M,
                              2*WHEEL_MAX_MPS/WHEEL_BASE_M)
        wc=memory.wint
        vc=vr*(math.cos(eth)+cfg.mu*math.sin(eth))+(ey-cfg.mu*ex)*wc+r2
        method="direct v; integrated omega_dot"
    elif name=="II.2":
        s1=ex;s2=eth+cfg.lam*ey
        r1,_=reach1(s1,cfg.k_x);r2,_=reach2(s2,cfg.k_s)
        D=_safe_denominator(1+cfg.lam*ex,cfg,memory,
                            "D = 1 + lambda*e_x near zero")
        wc=(wr+cfg.lam*vr*math.sin(eth)+r2)/D
        vc=vr*math.cos(eth)+ey*wc+r1
    elif name=="II.3":
        s1=ey;s2=eth+cfg.lam*ex
        r1,_=reach1(s1,cfg.k_y);r2,_=reach2(s2,cfg.k_s)
        D=_safe_denominator(ex,cfg,memory,"e_x near zero in omega / e_x")
        wc=(vr*math.sin(eth)+r1)/D
        vc=vr*math.cos(eth)+wr/cfg.lam+(ey-1/cfg.lam)*wc+r2/cfg.lam
    elif name=="II.4":
        s1=eth;s2=ey+cfg.mu*ex
        r1,_=reach1(s1,cfg.k_theta);r2,_=reach2(s2,cfg.k_s)
        wc=wr+r1
        vc=vr*math.cos(eth)+vr*math.sin(eth)/cfg.mu+(ey-ex/cfg.mu)*wc+r2/cfg.mu
    else:
        raise ValueError(f"Unknown controller {name}")
    if not all(math.isfinite(a) for a in (vc,wc,s1,s2,dcv,dcw)):
        raise SingularController("Nonfinite algebraic or integrated controller output")
    return dict(v_cmd=vc,w_cmd=wc,s1=s1,s2=s2,ex=ex,ey=ey,eth=eth,
                exdot=dex,eydot=dey,ethdot=deth,vdot_cmd=dcv,wdot_cmd=dcw,
                command_type=method)


def terminal_heading_command(theta: float, goal_heading: float, cfg: StudyConfig) -> tuple[float,float,float]:
    """Stationary heading surface s_h; hard switch, same wheel limiter as approach."""
    s_h=wrap(goal_heading-theta)
    return 0.0,cfg.k_h*s_h,s_h


def _wheel_targets(v: float, w: float) -> tuple[float,float,bool]:
    """Wheel-space envelope; no endpoint-dependent speed regulation."""
    load=abs(v)+0.5*WHEEL_BASE_M*abs(w)
    scale=min(1.0,WHEEL_MAX_MPS/load) if load>0 else 1.0
    v*=scale;w*=scale
    return (v-0.5*WHEEL_BASE_M*w,v+0.5*WHEEL_BASE_M*w,scale<1-1e-12)


@njit(cache=True)
def _rk4_step(state: tuple[float,float,float,float,float],
              a_left: float,a_right:float, dt:float, limit_wheels:bool=True) -> tuple[float,float,float,float,float]:
    """Classical RK4 of chassis pose plus two accelerating wheel states."""
    x,y,th,ul,ur=state
    def f(theta,left,right):
        vel=(left+right)*0.5
        return vel*math.cos(theta),vel*math.sin(theta),(right-left)/WHEEL_BASE_M
    k1x,k1y,k1th=f(th,ul,ur)
    k2x,k2y,k2th=f(th+0.5*dt*k1th,ul+0.5*dt*a_left,ur+0.5*dt*a_right)
    k3x,k3y,k3th=f(th+0.5*dt*k2th,ul+0.5*dt*a_left,ur+0.5*dt*a_right)
    k4x,k4y,k4th=f(th+dt*k3th,ul+dt*a_left,ur+dt*a_right)
    return (x+dt*(k1x+2*k2x+2*k3x+k4x)/6,
            y+dt*(k1y+2*k2y+2*k3y+k4y)/6,
            th+dt*(k1th+2*k2th+2*k3th+k4th)/6,
            clamp(ul+dt*a_left,-WHEEL_MAX_MPS,WHEEL_MAX_MPS) if limit_wheels else ul+dt*a_left,
            clamp(ur+dt*a_right,-WHEEL_MAX_MPS,WHEEL_MAX_MPS) if limit_wheels else ur+dt*a_right)


def simulate(path_name: str, start: str, controller: str,
             cfg: StudyConfig|None=None) -> Run:
    cfg=(cfg or StudyConfig()).validate()
    if path_name not in PATHS or start not in STARTS or controller not in CONTROLLERS:
        raise ValueError("Unknown experiment")
    path=make_path(path_name,cfg.path_spacing)
    x,y,theta=start_pose(path,start)
    state=(x,y,theta,0.0,0.0)
    command_memory=_CommandMemory()
    nearest_segment=0
    progress=0.0
    prev_carrot=-1
    last_inversion=None
    carrot_jumps=0
    sign_crossings=0
    guarded_updates=0
    guard_active=False
    limit_count=0; control_count=0
    control_steps=int(round(cfg.control_dt/cfg.dt))
    log_steps=int(round(cfg.log_dt/cfg.dt))
    max_steps=int(round(cfg.duration/cfg.dt))
    end_goal_x,end_goal_y=map(float,path.xy[-1]);end_goal_heading=float(path.yaw[-1])
    # Save full-resolution statistics to allow changing tolerances without rerunning.
    fine_keys=("goal_distance","heading_distance","progress","integral_e2")
    full={k:[] for k in fine_keys}
    keys=("t","x","y","theta","v","omega","v_cmd","omega_cmd","vR","omegaR",
          "kappaR","kappaPP","ex","ey","etheta","exdot","eydot","ethetadot",
          "s1","s2","initial_active","s_initial","terminal_active","s_h","vdot_cmd","wdot_cmd","cross_track","signed_cross_track","goal_distance",
          "heading_distance","progress","carrot_index","carrot_x","carrot_y",
          "carrot_heading","carrot_jump","wheel_l","wheel_r","limited","guard_active", "integral_e2")
    hist={k:[] for k in keys}
    failure="";failure_time=math.nan
    stop_time=math.nan
    cumulative_e2=0.0
    car=_reference(path,0,cfg.v_ref)
    current_cmd=dict(v_cmd=0.,w_cmd=0.,s1=math.nan,s2=math.nan,ex=math.nan,
                     ey=math.nan,eth=math.nan,exdot=math.nan,eydot=math.nan,
                     ethdot=math.nan,vdot_cmd=0.,wdot_cmd=0.,command_type="")
    a_l=a_r=0.0; limited=False;jump_now=0
    terminal_active=False
    initial_pending=cfg.initial_heading
    initial_active=False
    for step in range(max_steps+1):
        t=step*cfg.dt
        x,y,theta,ul,ur=state
        v=(ul+ur)*0.5;w=(ur-ul)/WHEEL_BASE_M
        # Nearest segment search and RMSE use the geometric polyline, not the carrot.
        crosstrack,s_proj,segment=_project(path,x,y,nearest_segment)
        nearest_segment=max(nearest_segment,segment)  # progress cannot jump backwards
        # Constrain progress jumps from abrupt nearest-branch changes on loops.
        allowed_step=0.03+3.0*abs(v)*cfg.dt
        progress=max(progress,min(s_proj,progress+allowed_step))
        gdist=math.hypot(x-end_goal_x,y-end_goal_y)
        hdist=abs(wrap(end_goal_heading-theta))
        err_metric=gdist if path_name=="point" else crosstrack
        if step:
            cumulative_e2+=err_metric**2*cfg.dt
        for k,val in zip(fine_keys,(gdist,hdist,progress,cumulative_e2)):
            full[k].append(float(val))
        # Final-pose stop gate, not moving-carrot proximity.
        # Test terminal body-frame ex, ey, etheta and require a completed
        # lap on closed paths. Then cut both wheel commands immediately.
        goal_ex,goal_ey,goal_eth=_error(x,y,theta,end_goal_x,end_goal_y,end_goal_heading)
        lap_ok=not path.closed or progress>=0.985*path.length
        position_ready=(gdist<=cfg.pos_tolerance and abs(goal_ex)<=cfg.pos_tolerance
                        and abs(goal_ey)<=cfg.pos_tolerance and lap_ok)
        goal_ok=position_ready and abs(goal_eth)<=math.radians(cfg.heading_tolerance_deg)
        if goal_ok:
            stop_time=t
            state=(x,y,theta,0.0,0.0)
            v=w=ul=ur=0.0
            a_l=a_r=0.0
            current_cmd.update(v_cmd=0.0,w_cmd=0.0,
                               vdot_cmd=0.0,wdot_cmd=0.0)
        if not goal_ok and step%control_steps==0 and step<max_steps:
            was_terminal=terminal_active
            was_initial=initial_active
            terminal_active=bool(cfg.terminal_heading and position_ready)
            # Terminal alignment takes precedence if already at the final position.
            if terminal_active:
                initial_pending=False
            candidate=carrot_reference(path,x,y,nearest_segment,cfg.lookahead,cfg.v_ref)
            candidate_idx=candidate.idx
            initial_bearing=None
            if initial_pending:
                cx,cy=candidate.x,candidate.y
                dx_i,dy_i=cx-x,cy-y
                if math.hypot(dx_i,dy_i)<=1e-9:
                    initial_pending=False  # no bearing exists at a coincident carrot
                else:
                    initial_bearing=math.atan2(dy_i,dx_i)
                    initial_error=wrap(initial_bearing-theta)
                    # First stop rotation within the initial heading tolerance.
                    # Physical wheels must settle before approach takes over.
                    aligned=abs(initial_error)<=math.radians(cfg.initial_heading_tolerance_deg)
                    stopped=not cfg.limit_physical or max(abs(ul),abs(ur))<=1e-8
                    if aligned and stopped:
                        initial_pending=False
            initial_active=initial_pending
            if was_initial and not initial_active:
                command_memory.vint=v
                command_memory.wint=w
                last_inversion=None
            if was_terminal and not terminal_active:
                # Return to approach if residual motion carries us outside the radius.
                # Reinitialize only the integrated velocities; keep diagnostic counts.
                command_memory.vint=v
                command_memory.wint=w
                last_inversion=None
            idx=len(path.xy)-1 if terminal_active else candidate_idx
            jump_now=int(prev_carrot>=0 and prev_carrot!=idx)
            carrot_jumps+=jump_now
            prev_carrot=idx
            car=_reference(path,idx,0.0) if terminal_active else candidate
            if initial_active:
                car=Ref(idx,car.x,car.y,initial_bearing,0.,0.,0.)
            before_guard=command_memory.regularizations+sign_crossings
            try:
                if initial_active:
                    ex_i,ey_i,sh_i=_error(x,y,theta,car.x,car.y,car.heading)
                    # Zero angular target once aligned; do not switch to the main
                    # controller until physical wheel motion has stopped.
                    wc=0.0 if abs(sh_i)<=math.radians(cfg.initial_heading_tolerance_deg) else cfg.k_initial*sh_i
                    current_cmd=dict(v_cmd=0.,w_cmd=wc,s1=math.nan,s2=math.nan,
                        ex=ex_i,ey=ey_i,eth=sh_i,
                        exdot=-v+w*ey_i,eydot=-w*ex_i,ethdot=-w,
                        vdot_cmd=0.,wdot_cmd=0.,command_type="initial heading SMC")
                elif terminal_active:
                    vc,wc,sh=terminal_heading_command(theta,end_goal_heading,cfg)
                    # No original two-surface inversion in terminal mode (including
                    # singular e_x-based designs). Keep its diagnostics separate.
                    current_cmd=dict(v_cmd=vc,w_cmd=wc,s1=math.nan,s2=math.nan,
                        ex=goal_ex,ey=goal_ey,eth=goal_eth,
                        exdot=-v+w*goal_ey,eydot=-w*goal_ex,ethdot=-w,
                        vdot_cmd=0.,wdot_cmd=0.,command_type="terminal heading SMC")
                else:
                    if controller in ("I.3","II.2","I.4","II.3"):
                        current_ex=_error(x,y,theta,car.x,car.y,car.heading)[0]
                        denominator=(1.0+cfg.lam*current_ex if controller in ("I.3","II.2")
                                     else current_ex)
                        if last_inversion is not None and last_inversion*denominator < 0:
                            if not cfg.ignore_singularity:
                                raise SingularController("Singular denominator sign crossed between control updates")
                            sign_crossings+=1
                        last_inversion=denominator
                    current_cmd=controller_command(controller,cfg,(x,y,theta),v,w,car,
                                                   command_memory,cfg.control_dt)
            except SingularController as exc:
                failure=str(exc);failure_time=t
                # The current step still appears in decimated history below.
                current_cmd.update(v_cmd=float('nan'),w_cmd=float('nan'))
            guard_active=command_memory.regularizations+sign_crossings>before_guard
            guarded_updates+=int(guard_active)
            if not failure:
                if cfg.limit_physical:
                    target_l,target_r,speed_limited=_wheel_targets(
                        current_cmd["v_cmd"],current_cmd["w_cmd"])
                    a_l=clamp((target_l-ul)/cfg.control_dt,-WHEEL_ACCEL_MAX,WHEEL_ACCEL_MAX)
                    a_r=clamp((target_r-ur)/cfg.control_dt,-WHEEL_ACCEL_MAX,WHEEL_ACCEL_MAX)
                    limited=bool(speed_limited or abs(target_l-ul)>WHEEL_ACCEL_MAX*cfg.control_dt+1e-10
                                 or abs(target_r-ur)>WHEEL_ACCEL_MAX*cfg.control_dt+1e-10)
                else:
                    # Direct wheel velocity step; 1ms RK4 still integrates pose.
                    target_l=current_cmd["v_cmd"]-0.5*WHEEL_BASE_M*current_cmd["w_cmd"]
                    target_r=current_cmd["v_cmd"]+0.5*WHEEL_BASE_M*current_cmd["w_cmd"]
                    state=(x,y,theta,target_l,target_r)
                    a_l=a_r=0.0
                    limited=False
                limit_count+=int(limited);control_count+=1
        if step%log_steps==0 or step==max_steps or failure or goal_ok:
            ex,ey,eth=_error(x,y,theta,car.x,car.y,car.heading)
            dex=car.v*math.cos(eth)-v+w*ey
            dey=car.v*math.sin(eth)-w*ex
            deth=car.omega-w
            dx=car.x-x;dy=car.y-y
            yb=-math.sin(theta)*dx+math.cos(theta)*dy
            r2=dx*dx+dy*dy
            kpp=2*yb/r2 if r2>1e-3 else 0.0
            if path_name=="point":
                signed_track=0.0
            else:
                a_xy,b_xy=path.xy[segment],path.xy[segment+1]
                segdx=float(b_xy[0]-a_xy[0]);segdy=float(b_xy[1]-a_xy[1])
                signed_track=((x-a_xy[0])*(-segdy)+(y-a_xy[1])*segdx)/math.hypot(segdx,segdy)
            values=(t,x,y,theta,v,w,current_cmd["v_cmd"],current_cmd["w_cmd"],
                    car.v,car.omega,car.curvature,kpp,ex,ey,eth,dex,dey,deth,
                    current_cmd["s1"],current_cmd["s2"],initial_active,
                    eth if initial_active else math.nan,terminal_active,
                    goal_eth if terminal_active else math.nan,current_cmd["vdot_cmd"],
                    current_cmd["wdot_cmd"],crosstrack,signed_track,gdist,hdist,progress,
                    car.idx,car.x,car.y,car.heading,jump_now,ul,ur,limited,guard_active,cumulative_e2)
            for k,val in zip(keys,values):hist[k].append(float(val))
        if failure or goal_ok:
            break
        if step<max_steps:
            state=_rk4_step(state,a_l,a_r,cfg.dt,cfg.limit_physical)
            if not all(math.isfinite(z) for z in state) or any(abs(z)>1e5 for z in state[:3]):
                failure="Nonfinite or diverging numerical state";failure_time=t+cfg.dt
                break
    return Run(path_name,start,controller,cfg,path,
               {k:np.asarray(v,dtype=np.float64) for k,v in hist.items()},
               {k:np.asarray(v,dtype=np.float32) for k,v in full.items()},
               failure,failure_time,current_cmd["command_type"],
               limit_count/max(1,control_count),carrot_jumps,stop_time,
               command_memory.regularizations+sign_crossings,guarded_updates,control_count)


def evaluate(run: Run, position_tolerance:float|None=None,
             heading_tolerance_deg:float|None=None) -> dict[str,float|str|bool]:
    c=run.config
    pt=c.pos_tolerance if position_tolerance is None else position_tolerance
    ht=c.heading_tolerance_deg if heading_tolerance_deg is None else heading_tolerance_deg
    if pt<=0 or ht<=0:raise ValueError("Tolerances must be positive")
    gd=run.fine["goal_distance"]
    heading=run.fine["heading_distance"]
    progress=run.fine["progress"]
    # Fine histories use float32 for memory; comparisons get a tiny rounding
    # tolerance. The simulator's actual goal-stop event is authoritative when
    # scoring under its original physical stopping thresholds.
    valid=(gd<=pt+1e-7)&(heading<=math.radians(ht)+1e-7)
    if run.path_data.closed:
        valid &= (progress >= 0.985*run.path_data.length-1e-7)
    indices=np.flatnonzero(valid)
    success=bool(len(indices))
    idx=int(indices[0]) if success else len(gd)-1
    same_threshold=(abs(pt-c.pos_tolerance)<=1e-12
                    and abs(ht-c.heading_tolerance_deg)<=1e-12)
    if same_threshold and math.isfinite(run.stop_time):
        success=True
        idx=min(len(gd)-1,max(0,int(round(run.stop_time/c.dt))))
    duration=idx*c.dt
    integral=float(run.fine["integral_e2"][idx])
    rmse=math.sqrt(integral/duration) if duration>0 else (float(gd[0]) if len(gd) else math.nan)
    status="SUCCESS" if success else ("SINGULAR" if run.failure and
                                    ("near zero" in run.failure or "Singular denominator" in run.failure)
                                    else "FAILED" if run.failure else "TIMEOUT")
    return {"status":status,"success":success,"success_s":duration if success else math.nan,
            "evaluated_s":duration,"rmse_m":rmse,"final_goal_error_m":float(gd[idx]),
            "final_heading_error_deg":float(math.degrees(heading[idx])),
            "failure":run.failure,"post_success_failure":bool(success and run.failure),
            "ise_m2s":integral,"settling_s":duration if success else math.nan,
            "carrot_jumps":run.carrot_jumps,
            "regularization_events":run.regularization_events,
            "guarded_updates":run.guarded_updates,"controller_updates":run.controller_updates,
            "limited_pct":100*run.limit_fraction}


def cumulative_rmse(run:Run) -> tuple[np.ndarray,np.ndarray]:
    t=np.arange(len(run.fine["integral_e2"]),dtype=float)*run.config.dt
    val=np.asarray(run.fine["integral_e2"],dtype=float)
    rmse=np.sqrt(val/np.maximum(t,run.config.dt))
    rmse[0]=float(run.fine["goal_distance"][0]) if run.path=="point" else float(run.history["cross_track"][0])
    return t,rmse

