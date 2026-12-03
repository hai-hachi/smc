"""SMC differential-drive kinematic comparison laboratory.

Boundary-layer saturation switching is available in every SMC law.
Physical actuator clamps are separate. The PP-circle carrot is robot-dependent, so
nominal feedforward does not represent its actual derivatives; see README.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import math
import numpy as np
from .nav2_carrot import MODES as CARROT_MODES, nav2_lookahead_point, lookahead_distance

CONTROLLERS = (
    'Truncated: fixed speed',
    'Truncated: scaled speed',
    'Full: one surface (all 3)',
    'Full: two surfaces',
)
PATHS = ('straight', 'circle', 'zigzag', 'smooth')
CASES = {
    'Aligned': (0.0, 0.0, 0.0),
    'Lateral offset': (0.0, 2.0, 0.0),
    'Heading offset': (0.0, 0.0, 150.0),
    'Combined offsets': (-1.5, 2.0, 150.0),
}


def wrap(x):
    return math.atan2(math.sin(x), math.cos(x))


def clip(x, a, b):
    return max(a, min(b, x))


def sat(x):
    """Continuous SMC boundary-layer saturation, independent of actuator limits."""
    return clip(x, -1.0, 1.0)


@dataclass
class Config:
    path: str = 'smooth'
    dx0: float = 0.0
    dy0: float = 2.0
    dtheta_deg: float = 0.0
    duration: float = 30.0
    dt: float = 0.05
    v_ref: float = 0.40
    lookahead: float = 0.60
    path_resolution: float = 0.04  # approximate distance between planner poses
    carrot_mode: str = 'legacy'
    velocity_scaled_lookahead: bool = False
    lookahead_time: float = 1.5
    min_lookahead_dist: float = 0.3
    max_lookahead_dist: float = 0.9
    nav2_max_search_dist: float = 10.0
    nav2_local_extent: float = 10.0
    curvature_window: float = 0.14
    replan_time: float = 0.0  # 0 disables replanning demo
    replan_offset: float = 0.75  # metres, peak lateral path deformation
    length: float = 14.0
    circle_radius: float = 2.0
    zigzag_angle_deg: float = 90.0
    zigzag_leg: float = 2.5
    zigzag_turns: int = 5
    smooth_radius_min: float = 0.9
    smooth_radius_max: float = 4.0
    smooth_period: float = 6.0
    lambda_y: float = 2.5
    lambda_x: float = 0.6
    k_s: float = 1.2
    k_x: float = 0.8
    use_saturation: bool = True
    eta: float = 0.40   # angular sliding-surface switching strength [rad/s]
    phi: float = 0.30   # angular sliding-surface boundary layer
    eta_x: float = 0.25 # full-law ex reaching strength [m/s]
    phi_x: float = 0.30 # full-law ex boundary layer [m]
    k_rho: float = 0.8
    heading_stop_deg: float = 70.0
    v_max: float = 0.60
    w_max: float = 1.50
    a_max: float = 1.0
    alpha_max: float = 2.0
    allow_reverse: bool = False
    slowdown_dist: float = 0.75
    settle_distance: float = 0.15
    settle_heading_deg: float = 10.0
    settle_hold: float = 1.5
    warmup: float = 3.0
    singular_guard: float = 0.06

    def validate(self):
        if self.path not in PATHS:
            raise ValueError('Invalid path or reference mode')
        for name in ('duration','dt','length','circle_radius','zigzag_leg',
                     'smooth_radius_min','smooth_radius_max','smooth_period','lambda_y',
                     'k_s','k_x','k_rho','phi','phi_x','curvature_window','v_max','w_max','a_max','alpha_max','singular_guard'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
        if self.eta < 0 or self.eta_x < 0:
            raise ValueError('Switching gains eta and eta_x must be nonnegative')
        if not isinstance(self.use_saturation, bool):
            raise ValueError('use_saturation must be a boolean')
        if self.smooth_radius_min > self.smooth_radius_max:
            raise ValueError('smooth_radius_min must not exceed smooth_radius_max')
        if not 5 <= self.zigzag_angle_deg <= 165 or self.zigzag_turns < 1:
            raise ValueError('Invalid zigzag geometry')
        if self.replan_time < 0 or self.replan_offset < -3 or self.replan_offset > 3:
            raise ValueError('Invalid replan configuration')
        if self.v_ref < 0 or self.lookahead < 0 or self.slowdown_dist < 0:
            raise ValueError('Negative reference or slowdown parameter')
        if not 0 < self.path_resolution <= 2.0:
            raise ValueError('Path resolution must lie in (0, 2.0] metres')
        if self.carrot_mode not in CARROT_MODES:
            raise ValueError('Unknown carrot selection mode')
        if self.min_lookahead_dist < 0 or self.max_lookahead_dist < self.min_lookahead_dist:
            raise ValueError('Invalid adaptive lookahead bounds')
        if self.lookahead_time <= 0 or self.nav2_max_search_dist <= 0 or self.nav2_local_extent <= 0:
            raise ValueError('Nav2 lookahead/search parameters must be positive')
        return self


@dataclass
class Path:
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    kappa: np.ndarray
    closed: bool = False
    sharp_corners: bool = False

    @property
    def length(self):
        return float(self.s[-1])

    def sample(self, distance):
        if self.closed:
            laps = math.floor(distance / self.length)
            d = distance - laps * self.length
        else:
            laps = 0
            d = clip(distance, 0.0, self.length)
        # For a sharp polyline the path tangent jumps at each vertex.
        # Never interpolate the heading across an incoming straight leg.
        if self.sharp_corners:
            idx = min(int(np.searchsorted(self.s, d + 1e-10, side='right') - 1), len(self.s) - 1)
            heading = float(self.theta[max(idx, 0)])
        else:
            heading = float(np.interp(d, self.s, self.theta))
        return (float(np.interp(d,self.s,self.x)), float(np.interp(d,self.s,self.y)),
                heading + (2*math.pi*laps if self.closed else 0.0),
                float(np.interp(d,self.s,self.kappa)))

    def project(self, x, y):
        dx, dy = np.diff(self.x), np.diff(self.y)
        ax, ay = self.x[:-1], self.y[:-1]
        den = np.maximum(dx*dx + dy*dy, 1e-16)
        u = np.clip(((x-ax)*dx + (y-ay)*dy)/den,0.0,1.0)
        px, py = ax+u*dx, ay+u*dy
        d2 = (x-px)**2 + (y-py)**2
        i = int(np.argmin(d2))
        ss = float(self.s[i] + u[i]*(self.s[i+1]-self.s[i]))
        th = math.atan2(float(dy[i]),float(dx[i]))
        signed = -(x-float(px[i]))*math.sin(th)+(y-float(py[i]))*math.cos(th)
        return ss, signed


def make_path(c: Config, ds=None):
    c.validate()
    if ds is None:
        ds = c.path_resolution
    if ds <= 0:
        raise ValueError('Path sampling resolution must be positive')
    if c.path == 'straight':
        s=np.linspace(0,c.length,max(3,math.ceil(c.length/ds)+1))
        return Path(s,s.copy(),np.zeros_like(s),np.zeros_like(s),np.zeros_like(s))
    if c.path == 'circle':
        r=c.circle_radius
        s=np.linspace(0,2*math.pi*r,max(12,math.ceil(2*math.pi*r/ds)+1))
        return Path(s,r*np.sin(s/r),r*(1-np.cos(s/r)),s/r,np.full_like(s,1/r),True)
    if c.path == 'smooth':
        s=np.linspace(0,c.length,max(4,math.ceil(c.length/ds)+1))
        low,high=1/c.smooth_radius_max,1/c.smooth_radius_min
        modulation=0.5+0.5*np.sin(2*math.pi*s/(0.63*c.smooth_period))
        k=np.sin(2*math.pi*s/c.smooth_period)*(low+(high-low)*modulation)
        th=np.zeros_like(s); x=np.zeros_like(s); y=np.zeros_like(s)
        for j in range(1,len(s)):
            step=s[j]-s[j-1]
            th[j]=th[j-1]+0.5*(k[j-1]+k[j])*step
            mid=(th[j]+th[j-1])*0.5
            x[j]=x[j-1]+step*math.cos(mid)
            y[j]=y[j-1]+step*math.sin(mid)
        return Path(s,x,y,th,k)
    # Sharp-cornered polyline: ALL segments straight, no circular fillets.
    # The user-selected angle is a heading change, not a rounded radius.
    # Exact vertex curvature is undefined; the PP carrot estimates an
    # effective curvature over its finite three-point sampling window.
    points = [[0., 0., 0., 0., 0.]]
    beta = math.radians(c.zigzag_angle_deg)
    headings = (0., beta, 0., -beta)
    count = max(1, math.ceil(c.zigzag_leg / ds))
    for leg in range(c.zigzag_turns + 1):
        heading = headings[leg % 4]
        # Store the outgoing tangent at this vertex; no duplicate distance.
        points[-1][3] = heading
        for _ in range(count):
            ss, x, y, _, _ = points[-1]
            step = c.zigzag_leg / count
            points.append([ss + step,
                           x + step * math.cos(heading),
                           y + step * math.sin(heading), heading, 0.])
    arr = np.asarray(points)
    return Path(arr[:,0], arr[:,1], arr[:,2], arr[:,3], arr[:,4],
                sharp_corners=True)


def make_replanned_path(original: Path, lateral_offset: float) -> Path:
    """Illustrative path update: a lateral detour that preserves start/end.

    The offset is sin^2(pi*s/total) along the normal and goes to zero at
    both endpoints. Recompute arc length, tangent and curvature after update.
    This is not a collision-aware planner; it is a repeatable replan stress test.
    """
    fraction = original.s / original.length
    lateral = lateral_offset * np.sin(math.pi * fraction) ** 2
    # Use the geometric secant tangent, including at sharp vertices.
    # This prevents a jump in the lateral offset when segment heading changes.
    tx = np.gradient(original.x, original.s)
    ty = np.gradient(original.y, original.s)
    tangent = np.arctan2(ty, tx)
    xx = original.x - np.sin(tangent) * lateral
    yy = original.y + np.cos(tangent) * lateral
    ds = np.hypot(np.diff(xx), np.diff(yy))
    if np.any(ds < 1e-9):
        raise ValueError('Replan produced coincident samples')
    ss = np.r_[0., np.cumsum(ds)]
    tangent = np.unwrap(np.arctan2(np.gradient(yy), np.gradient(xx)))
    # np.gradient above uses unit-index spacing; the ratio is valid for heading.
    curvature = np.gradient(tangent, ss)
    return Path(ss, xx, yy, tangent, curvature, original.closed)


def circle_carrot(path: Path, robot_x: float, robot_y: float, radius: float,
                  closest_s: float | None = None):
    """Find the first forward path/circle intersection, using exact segment roots.

    Returns (arc_length, reason). ``closest_s`` is the projection onto the
    path. Search starts there so earlier path intersections are not selected.
    A closed path is searched for up to one full circuit, including across
    its stored seam. This is *radial*, not a fixed distance along the path.

    No-intersection fallback is explicit: choose the endpoint for an open path
    whose endpoint is within the circle, otherwise choose closest projection.
    For a closed path entirely inside the circle, choose a point about one
    quarter lap ahead (labelled as a fallback, not an exact intersection).
    """
    if closest_s is None:
        closest_s, _ = path.project(robot_x, robot_y)
    if radius <= 0.0:
        return float(closest_s), 'nearest_fallback'
    end_s = closest_s + path.length if path.closed else path.length
    if end_s <= closest_s + 1e-12:
        return float(closest_s), 'end_fallback'

    grid = (np.r_[path.s, path.s[1:] + path.length]
            if path.closed else path.s)
    interior = grid[(grid > closest_s + 1e-10) & (grid < end_s - 1e-10)]
    distances = np.r_[closest_s, interior, end_s]
    if path.closed:
        d = np.mod(distances, path.length)
    else:
        d = distances
    px = np.interp(d, path.s, path.x)
    py = np.interp(d, path.s, path.y)
    vx, vy = np.diff(px), np.diff(py)
    ox, oy = px[:-1] - robot_x, py[:-1] - robot_y
    aa = vx * vx + vy * vy
    bb = ox * vx + oy * vy
    cc = ox * ox + oy * oy - radius * radius
    disc = bb * bb - aa * cc
    valid = (aa > 1e-14) & (disc >= -1e-12)
    if np.any(valid):
        indices = np.flatnonzero(valid)
        root = np.sqrt(np.maximum(disc[indices], 0.0))
        aa_i, bb_i = aa[indices], bb[indices]
        candidates = []
        for fraction in ((-bb_i - root) / aa_i, (-bb_i + root) / aa_i):
            possible = (fraction >= -1e-8) & (fraction <= 1.0 + 1e-8)
            if np.any(possible):
                ii = indices[possible]
                uu = np.clip(fraction[possible], 0., 1.)
                sc = distances[ii] + uu * (distances[ii+1] - distances[ii])
                candidates.extend(sc[sc > closest_s + 1e-7])
        if candidates:
            return float(min(candidates)), 'intersection'

    if not path.closed:
        distance_to_end = math.hypot(path.x[-1] - robot_x,
                                     path.y[-1] - robot_y)
        if distance_to_end < radius + 1e-7:
            return float(path.length), 'end_fallback'
        return float(closest_s), 'nearest_fallback'
    # A large circle may contain the entire closed path: no exact carrot.
    start_dist = math.hypot(path.sample(closest_s)[0] - robot_x,
                            path.sample(closest_s)[1] - robot_y)
    if start_dist < radius:
        return float(closest_s + path.length * 0.25), 'loop_fallback'
    return float(closest_s), 'nearest_fallback'


def sampled_curvature(path: Path, s: float, window: float):
    """Estimate signed kappa at s from three neighboring *positions*.

    Two positions only determine a chord/tangent, not curvature. We use
    points a,b,c along arc length and the signed circumcircle curvature
    2*cross(b-a,c-a)/(|b-a|*|c-b|*|c-a|).
    Also returns local tangent angle from a -> c, for e_theta.
    A window naturally smooths abrupt corner curvature at its scale.
    """
    half = min(window, path.length / 2.0)
    if path.closed:
        ds = (s - half, s, s + half)
    else:
        begin = clip(s - half, 0., max(0., path.length - 2 * half))
        ds = (begin, begin + half, begin + 2 * half)
    a, b, c = (path.sample(v)[:2] for v in ds)
    abx, aby = b[0] - a[0], b[1] - a[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    acx, acy = c[0] - a[0], c[1] - a[1]
    cross = abx * acy - aby * acx
    divisor = math.hypot(abx, aby) * math.hypot(bcx, bcy) * math.hypot(acx, acy)
    kappa = (2 * cross / divisor) if divisor > 1e-12 else 0.
    heading = math.atan2(acy, acx) if math.hypot(acx, acy) > 1e-12 else path.sample(s)[2]
    return heading, kappa


def initial_pose(c,p):
    x,y,th,_=p.sample(0.)
    return np.array([x+c.dx0*math.cos(th)-c.dy0*math.sin(th),
                     y+c.dx0*math.sin(th)+c.dy0*math.cos(th),
                     wrap(th+math.radians(c.dtheta_deg))],dtype=float)


def reference(c, p, t, s_near, pose=None, carrot=None):
    """Geometric carrot with nominal speed and three-point path curvature.

    The time argument is retained for compatibility with callers, but does
    NOT advance the reference. A pose or a precomputed carrot is required.
    """
    if carrot is None:
        if pose is None:
            raise ValueError('PP circle reference requires robot pose or precomputed carrot')
        carrot = circle_carrot(p, float(pose[0]), float(pose[1]), c.lookahead, s_near)
    s = carrot[0]
    if not p.closed:
        s = min(p.length, s)
    x, y = p.sample(s)[:2]
    th, k = sampled_curvature(p, s, c.curvature_window)
    if p.closed:
        v = c.v_ref
    else:
        remaining = max(0., p.length - s_near)
        v = c.v_ref * (min(1., remaining / c.slowdown_dist) if c.slowdown_dist else 1.)
        if remaining <= 0.025:
            v = 0.
    return (x, y, th, v, v * k, s)


def errors(pose,ref):
    dx,dy=ref[0]-pose[0],ref[1]-pose[1]
    ct,st=math.cos(pose[2]),math.sin(pose[2])
    ex=ct*dx+st*dy
    ey=-st*dx+ct*dy
    eth=wrap(ref[2]-pose[2])
    rho=math.hypot(dx,dy)
    alpha=wrap(math.atan2(dy,dx)-pose[2]) if rho>1e-10 else 0.
    return ex,ey,eth,rho,alpha


def switching_terms(c, method, ex, s1, s2):
    """Return (longitudinal switch [m/s], angular numerator switch [rad/s]).

    Full controllers use a separate boundary layer for e_x. The angular
    switch acts on the active sliding surface: s1 for full-one-surface,
    s2 for all other variants. For full controllers it is divided by D
    inside the computed angular velocity, like the other numerator terms.
    """
    if not c.use_saturation:
        return 0.0, 0.0
    linear = c.eta_x * sat(ex / c.phi_x) if method in CONTROLLERS[2:] else 0.0
    angular_surface = s1 if method == CONTROLLERS[2] else s2
    return linear, c.eta * sat(angular_surface / c.phi)


def control(c,method,ref,e):
    """Return desired v, omega, s1, s2, D.

    Saturation means continuous boundary-layer switching feedback,
    *not* the physical velocity clamp. Truncated variants deliberately
    omit omegaR feedforward and denominator D.
    """
    if method not in CONTROLLERS: raise ValueError('Unknown SMC version')
    ex,ey,eth,rho,alpha=e
    vr,wr=ref[3:5]
    s2=eth+c.lambda_y*ey
    if method==CONTROLLERS[0]:
        _, angular_switch = switching_terms(c,method,ex,0.,s2)
        return vr,c.lambda_y*vr*math.sin(eth)+c.k_s*s2+angular_switch,0.,s2,1.
    if method==CONTROLLERS[1]:
        v=c.k_rho*rho*math.cos(alpha)
        if abs(alpha)>=math.radians(c.heading_stop_deg): v=0.
        _, angular_switch = switching_terms(c,method,ex,0.,s2)
        return max(0.,v),c.lambda_y*vr*math.sin(eth)+c.k_s*s2+angular_switch,0.,s2,1.
    denom=1+c.lambda_y*ex
    if abs(denom)<=c.singular_guard:
        raise ArithmeticError(f'Singular full SMC: 1+lambda*ex={denom:.4f}')
    if method==CONTROLLERS[2]:
        s=s2+c.lambda_x*ex
        linear_switch, angular_switch = switching_terms(c,method,ex,s,0.)
        longitudinal_correction = c.k_x*ex + linear_switch
        w=(wr+c.lambda_y*vr*math.sin(eth)
           -c.lambda_x*longitudinal_correction+c.k_s*s+angular_switch)/denom
        v=vr*math.cos(eth)+ey*w+longitudinal_correction
        return v,w,s,0.,denom
    linear_switch, angular_switch = switching_terms(c,method,ex,ex,s2)
    w=(wr+c.lambda_y*vr*math.sin(eth)+c.k_s*s2+angular_switch)/denom
    v=vr*math.cos(eth)+ey*w+c.k_x*ex+linear_switch
    return v,w,ex,s2,denom


@dataclass
class Run:
    config: Config
    controller: str
    path: Path
    history: dict
    metrics: dict
    status: str


def _settle(t,condition,hold):
    began=None
    for ti,ok in zip(t,condition):
        if ok and began is None: began=float(ti)
        if not ok: began=None
        if began is not None and ti-began>=hold-1e-8:return began
    return math.nan


def simulate(c,method,p=None):
    c=replace(c).validate()
    p=make_path(c) if p is None else p
    pose=initial_pose(c,p)
    alternate=make_replanned_path(p,c.replan_offset) if c.replan_time>0 else None
    active_path=p
    v_old=w_old=0.
    nav2_progress_index=0
    previous_path=active_path
    names=('t','x','y','theta','rx','ry','rtheta','vR','omegaR','ex','ey',
           'etheta','rho','s1','s2','denom','v','omega','desired_v','desired_omega',
           'path_s','path_error','path_heading_error','reference_s','limited',
           'kappa_ref','carrot_radial_distance','carrot_fallback','path_revision',
           'switch_v_term','switch_omega_term','lookahead_effective','kappa_pp',
           'carrot_nearest_index','carrot_segment_start','carrot_segment_end',
           'carrot_segment_fraction','carrot_status_code')
    hist={name:[] for name in names}
    status='completed'
    previous_den=None
    for i in range(round(c.duration/c.dt)+1):
        t=i*c.dt
        if alternate is not None and t >= c.replan_time:
            active_path=alternate
        if active_path is not previous_path:
            nav2_progress_index = 0
            previous_path = active_path
        nearest,signed=active_path.project(float(pose[0]),float(pose[1]))
        effective_lookahead = lookahead_distance(
            c.lookahead, v_old,
            c.velocity_scaled_lookahead and c.carrot_mode != 'legacy',
            c.lookahead_time, c.min_lookahead_dist, c.max_lookahead_dist)
        if c.carrot_mode == 'legacy':
            carrot = circle_carrot(active_path, float(pose[0]), float(pose[1]),
                                   effective_lookahead, nearest)
            sample_idx = int(np.searchsorted(active_path.s, nearest, side='left'))
            carrot_nearest = float(sample_idx)
            # The legacy circle intersection also lies on a sampled segment.
            local_carrot_s = (carrot[0] % active_path.length
                              if active_path.closed else carrot[0])
            upper = min(len(active_path.s)-1, int(np.searchsorted(
                active_path.s, local_carrot_s, side='right')))
            lower = max(0, upper-1)
            carrot_start, carrot_end = float(lower), float(upper)
            segment_ds = float(active_path.s[upper]-active_path.s[lower])
            carrot_fraction = (float((local_carrot_s-active_path.s[lower])/segment_ds)
                               if segment_ds > 1e-12 else 0.0)
            carrot_status_code = 0.0 if carrot[1] == 'intersection' else 2.0
        else:
            target = nav2_lookahead_point(
                active_path, (float(pose[0]), float(pose[1]), float(pose[2])),
                effective_lookahead, mode=c.carrot_mode,
                last_index=nav2_progress_index,
                max_search_distance=c.nav2_max_search_dist,
                local_extent=c.nav2_local_extent)
            nav2_progress_index = target.nearest_index
            carrot = (target.s, target.status)
            carrot_nearest = float(target.nearest_index)
            carrot_start = float(target.segment_start_index)
            carrot_end = float(target.segment_end_index)
            carrot_fraction = float(target.fraction)
            carrot_status_code = float({
                'circle_intersection': 0, 'arc_interpolation': 0,
                'sampled_waypoint': 1, 'first_pose': 2, 'end_pose': 3,
            }.get(target.status, 4))
        ref = reference(c, active_path, t, nearest, pose=pose, carrot=carrot)
        k_ref = sampled_curvature(active_path, ref[5], c.curvature_window)[1]
        dx_carrot, dy_carrot = ref[0] - pose[0], ref[1] - pose[1]
        car_y = -math.sin(pose[2])*dx_carrot + math.cos(pose[2])*dy_carrot
        car_d2 = dx_carrot*dx_carrot + dy_carrot*dy_carrot
        kappa_pp = 2.0*car_y/car_d2 if car_d2 > 0.001 else 0.0
        carrot_radial = math.sqrt(car_d2)
        carrot_fallback = float(carrot_status_code >= 2)
        e=errors(pose,ref)
        try:
            v_des,w_des,s1,s2,den=control(c,method,ref,e)
            if method in CONTROLLERS[2:] and previous_den is not None and den*previous_den<0:
                raise ArithmeticError('Full SMC denominator crossed zero')
            previous_den=den
            switch_v_term,switch_omega_term=switching_terms(c,method,e[0],s1,s2)
        except ArithmeticError as exc:
            status=str(exc);break
        v_min=-c.v_max if c.allow_reverse and method in CONTROLLERS[2:] else 0.
        v_limit=clip(v_des,v_min,c.v_max)
        w_limit=clip(w_des,-c.w_max,c.w_max)
        limited=abs(v_limit-v_des)>1e-8 or abs(w_limit-w_des)>1e-8
        v=v_old+clip(v_limit-v_old,-c.a_max*c.dt,c.a_max*c.dt)
        w=w_old+clip(w_limit-w_old,-c.alpha_max*c.dt,c.alpha_max*c.dt)
        path_th=active_path.sample(nearest)[2]
        values=(t,*pose,*ref[:3],ref[3],ref[4],e[0],e[1],e[2],e[3],s1,s2,den,
                v,w,v_des,w_des,nearest,abs(signed),wrap(path_th-pose[2]),ref[5],float(limited),
                k_ref,carrot_radial,carrot_fallback,float(alternate is not None and t>=c.replan_time),
                switch_v_term,switch_omega_term,effective_lookahead,kappa_pp,
                carrot_nearest,carrot_start,carrot_end,carrot_fraction,carrot_status_code)
        if not all(math.isfinite(z) for z in values):
            status='Non-finite state or command';break
        for name,val in zip(names,values): hist[name].append(float(val))
        mid=pose[2]+w*c.dt/2
        pose[0]+=v*c.dt*math.cos(mid)
        pose[1]+=v*c.dt*math.sin(mid)
        pose[2]=wrap(pose[2]+w*c.dt)
        v_old,w_old=v,w
    h={name:np.asarray(vals) for name,vals in hist.items()}
    # Finite-difference geometric target motion for diagnostics only.
    # This is not fed into the four existing SMC control laws, which use
    # nominal feedforward. A carrot tied to robot projection can jump or
    # move laterally, violating the reference unicycle model.
    n_ref = len(h['t'])
    if n_ref > 1:
        interval = np.diff(h['t'])
        vx = np.diff(h['rx']) / interval
        vy = np.diff(h['ry']) / interval
        angle = h['rtheta'][:-1]
        vlong = vx*np.cos(angle) + vy*np.sin(angle)
        vlat = -vx*np.sin(angle) + vy*np.cos(angle)
        wactual = np.arctan2(np.sin(np.diff(h['rtheta'])),
                             np.cos(np.diff(h['rtheta']))) / interval
        h['actual_ref_longitudinal'] = np.r_[vlong, vlong[-1]]
        h['actual_ref_lateral'] = np.r_[vlat, vlat[-1]]
        h['actual_ref_omega'] = np.r_[wactual, wactual[-1]]
    else:
        for key in ('actual_ref_longitudinal','actual_ref_lateral','actual_ref_omega'):
            h[key] = np.zeros(n_ref)
    if not len(h['t']):
        return Run(c,method,p,h,{'status':status,'path_rmse_m':math.nan},status)
    mask=h['t']>=c.warmup
    if not np.any(mask):mask=np.ones_like(h['t'],dtype=bool)
    within=(h['path_error']<=c.settle_distance)&(np.abs(h['path_heading_error'])<=math.radians(c.settle_heading_deg))
    settle=_settle(h['t'],within,c.settle_hold)
    metrics=dict(status=status,
        path_rmse_m=float(np.sqrt(np.mean(h['path_error'][mask]**2))),
        max_path_m=float(np.max(h['path_error'])),
        final_path_m=float(h['path_error'][-1]),
        reference_rmse_m=float(np.sqrt(np.mean(h['ex'][mask]**2+h['ey'][mask]**2))),
        final_ex_m=float(h['ex'][-1]),final_ey_m=float(h['ey'][-1]),
        final_etheta_deg=float(math.degrees(h['etheta'][-1])),
        final_path_heading_deg=float(math.degrees(h['path_heading_error'][-1])),
        settle_s=settle,converged=bool(math.isfinite(settle)),
        travel_m=float(np.sum(np.abs(h['v']))*c.dt),
        angular_effort_rad=float(np.sum(np.abs(h['omega']))*c.dt),
        limited_pct=float(np.mean(h['limited'])*100),
        min_abs_den=float(np.min(np.abs(h['denom']))),
        elapsed_s=float(h['t'][-1]),
        replanned=bool(np.any(h['path_revision']>0)),
        carrot_fallback_pct=float(np.mean(h['carrot_fallback'])*100),
        carrot_radius_rmse_m=float(np.sqrt(np.mean((h['carrot_radial_distance']-h['lookahead_effective'])**2))))
    return Run(c,method,p,h,metrics,status)


def batch(c,methods=CONTROLLERS,paths=PATHS,cases=CASES):
    output=[]
    for name in paths:
        cfg=replace(c,path=name)
        p=make_path(cfg)
        for case in cases:
            offsets=cases[case]
            cc=replace(cfg,dx0=offsets[0],dy0=offsets[1],dtheta_deg=offsets[2])
            for method in methods:
                result=simulate(cc,method,p)
                output.append({'path':name,'case':case,'controller':method,
                               **result.metrics})
    return output