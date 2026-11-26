"""Scripted, privileged FULL-POSE (x, y, yaw) PushT expert (data-generation ONLY; reads ground-truth T poses that the
deployed policy never sees). Pure numpy, CPU.

Action interface identical to the policy / wrapper (isaac_env_wrappers.step: action xyz, gripper forced closed):
a_xy = commanded EE displacement / (M_PER_UNIT * GAIN) clipped to [-1, 1], a_z = 0. No teleporting: the T moves only
because the EE disc pushes it. M_PER_UNIT = 0.125 m and the executed/commanded ratio GAIN = 0.87 are the values
measured for the cube teacher (experiments/v2/corrective/teacher_v3.py); the 1T demos give 0.106 m per action unit
(median), consistent with 0.125 * 0.87 = 0.109.

Planner (re-solved every control step from the measured state):
  contact set     : points every 5 mm on the T outline (body frame, from assets/urdf/t_block.urdf), each with its
                    outward normal; kept only if the EE disc at the pre-contact point q = c + n (R_EE + STANDOFF) and
                    the whole outward approach ray from q are clear of the T (removes the concave bar/stem corners).
                    Push directions: -n rotated by {0, +-PHI}.
  push model      : quasi-static point pushing with Coulomb contact friction and an ellipsoidal limit surface about
                    the centre of friction (Lynch & Mason motion cone; uniform pressure -> COF = area centroid,
                    x = +13.8 mm in the body frame, c = mean |r - COF|). Sticking inside the motion cone, sliding on its
                    edge otherwise.
  contact choice  : pose error E = (dx, dy, RHO * dyaw) about the COF, cost J = |dp|^2 + RHO^2 dyaw^2. Every
                    candidate (contact, direction) gets its first-order descent rate from the model; the best TOP_K
                    are line-searched with the internal model over push lengths PUSH_S (from the current EE if it is
                    already at the pre-contact point, else from q) and scored by (J - J_after) / (1 + transit steps).
                    The committed contact is kept unless a new one scores > SWITCH x better (no chattering).
  transit         : straight to q if the segment clears every T by R_EE + CLR; otherwise orbit the active T on a
                    circle of radius R_ORB about its COF (shorter clear direction, chord <= STEP), exit the orbit on
                    the contact's approach ray, then go straight in. Commanded transit segments never intersect a T.
  multi-T         : Ts are handled one at a time (largest normalised error first); non-active Ts are obstacles for
                    transit and for the swept push segment. T-T contact is NOT modelled.
  done            : all Ts within (POS_TOL, YAW_TOL) -> zero action (re-engage at POS_RE / YAW_RE, hysteresis);
                    tolerances are tighter than the metric (0.02 m, 0.3 rad) to leave margin for drift.

Limits of the kinematic stand-in (see test_fullpose_expert.py): planar, quasi-static, no inertia/sliding-after-release,
no tipping, no T-T or T-table-edge contact, EE is a rigid disc of radius R_EE (measured cube contact footprint 4.2 cm
minus the cube half-width 1.75 cm; the real fingertips are two pads, not a disc), uniform friction pressure. The
real simulator (PhysX) is the arbiter; this file is the planning logic only.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fullpose_metric import t_convex_parts, wrap_angle  # noqa: E402

M_PER_UNIT, GAIN = 0.125, 0.87
REACH = np.array([0.2675, 0.3175]); TABLE = np.array([0.25, 0.30])
R_EE = 0.0245                 # effective pusher radius (m)
STANDOFF, CLR = 0.012, 0.006  # pre-contact gap; transit clearance beyond R_EE
STEP = 0.09                   # max commanded transit displacement per control step (m)
ALIGN = 0.012                 # EE within ALIGN of q -> push from the current EE position
PHI = 0.35                    # push-direction offsets (rad)
PUSH_S = (0.004, 0.01, 0.02, 0.035)   # line-searched push lengths past contact (m)
TOP_K, SWITCH, BAN_STEPS = 5, 1.5, 6
RHO = 0.06                    # m per rad in the pose cost
POS_TOL, YAW_TOL, POS_RE, YAW_RE = 0.010, 0.10, 0.016, 0.22
MU_C = 0.3                    # nominal pusher-T friction coefficient (unknown in PhysX; varied in the test)
PHASES = ("PUSH", "TRANSIT", "ESCAPE", "DONE", "BLOCKED")

BOXES = np.array([[p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()] for p in t_convex_parts()])  # x0 x1 y0 y1


def _rot(v, a):
    c, s = np.cos(a), np.sin(a)
    v = np.asarray(v, float)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


def _u(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.zeros_like(v)


def friction_params(weight_fn=None, step=0.001):
    """COF (body frame) and limit-surface ratio c = m_max / f_max for a pressure distribution over the footprint
    (uniform if weight_fn is None)."""
    pts = []
    for x0, x1, y0, y1 in BOXES:
        xs = np.arange(x0 + step / 2, x1, step); ys = np.arange(y0 + step / 2, y1, step)
        X, Y = np.meshgrid(xs, ys); pts.append(np.stack([X.ravel(), Y.ravel()], -1))
    pts = np.concatenate(pts)
    w = np.ones(len(pts)) if weight_fn is None else np.maximum(weight_fn(pts), 0)
    w = w / w.sum(); cof = (w[:, None] * pts).sum(0)
    return dict(cof=cof, c=float((w * np.linalg.norm(pts - cof, axis=1)).sum()), mu=MU_C)


NOMINAL = friction_params()
R_T = float(max(np.linalg.norm(np.array([[x, y] for x0, x1, y0, y1 in BOXES for x in (x0, x1) for y in (y0, y1)])
                               - NOMINAL["cof"], axis=1)))
R_ORB = R_T + R_EE + CLR + 0.006


# ----------------------------------------------------------------------------- geometry
def to_body(pose, q):
    return _rot(np.asarray(q, float) - pose[:2], -pose[2])


def to_world(pose, qb):
    return _rot(qb, pose[2]) + pose[:2]


def sdf_body(qb):
    """Signed distance of body-frame points [..., 2] to the T footprint (exact outside)."""
    qb = np.asarray(qb, float); out = None
    for x0, x1, y0, y1 in BOXES:
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2]); h = np.array([(x1 - x0) / 2, (y1 - y0) / 2])
        d = np.abs(qb - c) - h
        s = np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(np.max(d, -1), 0)
        out = s if out is None else np.minimum(out, s)
    return out


def contact_body(qb):
    """(distance, closest boundary point, outward unit normal) for one body-frame point."""
    best = None
    for x0, x1, y0, y1 in BOXES:
        cp = np.array([np.clip(qb[0], x0, x1), np.clip(qb[1], y0, y1)])
        if np.allclose(cp, qb):   # inside this box: nearest face
            dists = [qb[0] - x0, x1 - qb[0], qb[1] - y0, y1 - qb[1]]; k = int(np.argmin(dists))
            n = [np.array([-1., 0]), np.array([1., 0]), np.array([0, -1.]), np.array([0, 1.])][k]
            cp = qb - n * dists[k]; d = -dists[k]
        else:
            d = np.linalg.norm(qb - cp); n = (qb - cp) / d
        if best is None or d < best[0]:
            best = (d, cp, n)
    return best


def seg_clear(a, b, poses, margin, n=12):
    """True if the EE disc swept from a to b keeps sdf >= margin to every pose in poses."""
    pts = a + (b - a) * np.linspace(0, 1, n)[:, None]
    return all(np.min(sdf_body(to_body(p, pts))) >= margin for p in poses)


def reachable(p, m=0.003):
    return bool(np.all(np.abs(p) <= REACH - m))


CORNERS = np.array([[x, y] for x0, x1, y0, y1 in BOXES for x in (x0, x1) for y in (y0, y1)])
EDGE_KEEP = 0.045             # keep T corners this far from the table edge (EE needs room behind the T) ...
EDGE_SLACK = 0.02             # ... except up to EDGE_KEEP - EDGE_SLACK (goal corners reach 0.025 m from the edge)


def on_table(pose, m=0.0):
    return bool(np.all(np.abs(to_world(pose, CORNERS)) <= TABLE - m))


def edge_violation(pose):
    return float(np.max(np.maximum(np.abs(to_world(pose, CORNERS)) - (TABLE - EDGE_KEEP), 0.0)))


def _candidates(spacing=0.005):
    """Body-frame contact points on the outline + outward normals, kept if pre-contact point and approach ray clear."""
    cs, ns = [], []
    for x0, x1, y0, y1 in BOXES:
        for (p0, p1, n) in (((x0, y0), (x1, y0), (0, -1)), ((x1, y0), (x1, y1), (1, 0)),
                            ((x1, y1), (x0, y1), (0, 1)), ((x0, y1), (x0, y0), (-1, 0))):
            p0, p1, n = np.array(p0, float), np.array(p1, float), np.array(n, float)
            L = np.linalg.norm(p1 - p0); k = max(int(L / spacing), 1)
            for t in (np.arange(k) + 0.5) / k:
                c = p0 + (p1 - p0) * t
                if abs(sdf_body(c[None])[0]) > 1e-9:  # interior junction segment
                    continue
                ray = c + n * (R_EE + STANDOFF + np.linspace(0, 0.12, 16))[:, None]
                if np.min(sdf_body(ray)) >= R_EE + CLR - 1e-9 and sdf_body(ray[:1])[0] >= R_EE + STANDOFF - 1e-6:
                    cs.append(c); ns.append(n)
    return np.array(cs), np.array(ns)


CAND_C, CAND_N = _candidates()


# ----------------------------------------------------------------------------- quasi-static push model
def qs_twist(r, n, v, mu, c):
    """Twist (vx, vy, w) of the COF for pusher velocity v at contact r (rel. COF, world axes), inward normal n."""
    if n @ v <= 1e-12:
        return np.zeros(3)
    Hi = np.array([1.0, 1.0, 1.0 / c ** 2])

    def V_of(f):
        return Hi * np.array([f[0], f[1], r[0] * f[1] - r[1] * f[0]])

    def vc(V):
        return np.array([V[0] - V[2] * r[1], V[1] + V[2] * r[0]])
    a = np.arctan(mu)
    Vl, Vr = V_of(_rot(n, a)), V_of(_rot(n, -a)); vl, vr = vc(Vl), vc(Vr)
    M = np.stack([vl, vr], 1)
    if abs(np.linalg.det(M)) > 1e-14:
        al, ar = np.linalg.solve(M, v)
        if al >= 0 and ar >= 0:
            return al * Vl + ar * Vr                       # sticking
        Ve = Vr if al < 0 else Vl                          # sliding on the cone edge nearer to v
    else:
        Ve = V_of(n)
    vn = n @ vc(Ve)
    return Ve * (n @ v) / vn if vn > 1e-12 else np.zeros(3)


def _apply(pose, cof_b, V, k):
    cof = to_world(pose, cof_b) + V[:2] * k; th = pose[2] + V[2] * k
    return np.array([*(cof - _rot(cof_b, th)), th])


def sim_push(pose, ee, d, params, sub=0.003, iters=4):
    """Move the EE disc by d (world) in sub-metre substeps; the T responds quasi-statically. Returns (pose, ee, moved)."""
    pose = np.array(pose, float); ee = np.array(ee, float); n_sub = max(int(np.ceil(np.linalg.norm(d) / sub)), 1)
    dd = np.asarray(d, float) / n_sub; moved = False; cof_b = params["cof"]
    for _ in range(n_sub):
        ee = ee + dd
        for _ in range(iters):
            dist, cpb, nb = contact_body(to_body(pose, ee))
            pen = R_EE - dist
            if pen <= 1e-7:
                break
            n_in = -_rot(nb, pose[2]); cp = to_world(pose, cpb); r = cp - to_world(pose, cof_b)
            v = dd if n_in @ dd > 1e-12 else n_in * 1e-3
            V = qs_twist(r, n_in, v, params["mu"], params["c"])
            vn = n_in @ np.array([V[0] - V[2] * r[1], V[1] + V[2] * r[0]])
            if vn <= 1e-12:
                break
            pose = _apply(pose, cof_b, V, pen / vn); moved = True
    return pose, ee, moved


def pose_cost(pose, goal, cof_b=None):
    cof_b = NOMINAL["cof"] if cof_b is None else cof_b
    dp = to_world(goal, cof_b) - to_world(pose, cof_b); dth = wrap_angle(goal[2] - pose[2])
    return float(dp @ dp + (RHO * dth) ** 2), dp, float(dth)


# ----------------------------------------------------------------------------- expert
class FullPoseExpert:
    def __init__(self, n_obj=1, params=None):
        self.n = n_obj; self.p = NOMINAL if params is None else params
        self.active = None; self.commit = None; self.done = np.zeros(n_obj, bool); self.orbit_dir = None
        self.ban = {}; self.t = 0

    # --- bookkeeping
    def _errors(self, poses, goals):
        pe = np.linalg.norm(poses[:, :2] - goals[:, :2], axis=1); ye = np.abs(wrap_angle(poses[:, 2] - goals[:, 2]))
        return pe, ye

    def _update_done(self, poses, goals):
        pe, ye = self._errors(poses, goals)
        for i in range(self.n):
            if self.done[i] and (pe[i] > POS_RE or ye[i] > YAW_RE):
                self.done[i] = False
            elif not self.done[i] and pe[i] <= POS_TOL and ye[i] <= YAW_TOL:
                self.done[i] = True
        return pe, ye

    # --- transit
    def _transit(self, ee, q, n_out, j, poses):
        """Next commanded EE target towards pre-contact q (approach normal n_out) of T j; never cuts through a T."""
        m = R_EE + CLR
        if seg_clear(ee, q, poses, m):
            self.orbit_dir = None
            return ee + _u(q - ee) * min(STEP, np.linalg.norm(q - ee)), "TRANSIT"
        cof = to_world(poses[j], self.p["cof"])
        d_ee = np.linalg.norm(ee - cof)
        if d_ee < R_ORB - 0.004:   # escape outward (away from the nearest T point), never towards the T
            dist, cpb, nb = contact_body(to_body(poses[j], ee))
            out = _u(_rot(nb, poses[j][2]) + 0.5 * _u(ee - cof))
            for s in (0.03, 0.02, 0.01):
                t = ee + out * s
                if reachable(t) and seg_clear(ee, t, poses, min(m, sdf_body(to_body(poses[j], ee[None]))[0] - 1e-4)):
                    return t, "ESCAPE"
            return ee.copy(), "BLOCKED"
        # orbit exit point on the approach ray
        b = q - cof; nb_ = n_out; B = b @ nb_; C = b @ b - R_ORB ** 2
        L = -B + np.sqrt(max(B * B - C, 0.0))
        p_app = q + n_out * max(L, 0.0)
        if seg_clear(ee, p_app, poses, m) and reachable(p_app):
            return ee + _u(p_app - ee) * min(STEP, np.linalg.norm(p_app - ee)), "TRANSIT"
        ae = np.arctan2(*(ee - cof)[::-1]); at = np.arctan2(*(p_app - cof)[::-1]); diff = wrap_angle(at - ae)
        dirs = [np.sign(diff) or 1.0, -(np.sign(diff) or 1.0)]
        if self.orbit_dir is not None and self.orbit_dir in dirs:
            dirs = [self.orbit_dir] + [x for x in dirs if x != self.orbit_dir]
        rad = max(d_ee, R_ORB)
        for sgn in dirs:
            for frac in (1.0, 0.6, 0.3):
                da = frac * STEP / rad
                t = cof + rad * np.array([np.cos(ae + sgn * da), np.sin(ae + sgn * da)])
                t = np.clip(t, -(REACH - 0.004), REACH - 0.004)
                if seg_clear(ee, t, poses, m):
                    self.orbit_dir = sgn
                    return t, "TRANSIT"
        return ee.copy(), "BLOCKED"

    # --- contact selection
    def _plan(self, ee, poses, goals, j, relaxed=False):
        pose, goal = poses[j], goals[j]; others = [poses[k] for k in range(self.n) if k != j]
        J0, dp, dth = pose_cost(pose, goal, self.p["cof"]); ev0 = edge_violation(pose)
        cof = to_world(pose, self.p["cof"]); cw = to_world(pose, CAND_C); nw = _rot(CAND_N, pose[2])
        qw = cw + nw * (R_EE + STANDOFF)
        rows = []
        for i in range(len(cw)):
            if not reachable(qw[i]):
                continue
            for k, ph in enumerate((0.0, PHI, -PHI)):
                if self.ban.get((i, k), -1) >= self.t:
                    continue
                u = _rot(-nw[i], ph)
                V = qs_twist(cw[i] - cof, -nw[i], u, self.p["mu"], self.p["c"])
                rate = dp @ V[:2] + RHO ** 2 * dth * V[2]
                if rate > 0:
                    rows.append((rate, i, k, u))
        rows.sort(key=lambda r: -r[0])
        best = None
        for rate, i, k, u in rows[:(len(rows) if relaxed else TOP_K)] + ([r for r in rows if self.commit is not None and (r[1], r[2]) == self.commit[:2]][:1]):
            at_q = np.linalg.norm(ee - qw[i]) < ALIGN or (self.commit is not None and (i, k) == self.commit[:2]
                                                          and sdf_body(to_body(pose, ee[None]))[0] < R_EE + STANDOFF + 0.004)
            start = ee if at_q else qw[i]
            gap = max(sdf_body(to_body(pose, start[None]))[0] - R_EE, 0.0)
            tr = 0 if at_q else int(np.ceil(np.linalg.norm(qw[i] - ee) * (1.3 if not seg_clear(ee, qw[i], poses, R_EE + CLR) else 1.0) / STEP))
            for s in PUSH_S:
                d = u * (gap + s); end = start + d
                if not reachable(end) or (others and not seg_clear(start, end, others, R_EE + CLR)):
                    continue
                pn, _, _ = sim_push(pose, start, d, self.p)
                if not on_table(pn, 0.005) or (not relaxed and edge_violation(pn) > max(ev0, EDGE_SLACK) + 1e-4):
                    continue
                gain = J0 - pose_cost(pn, goal, self.p["cof"])[0]
                score = gain / (1 + tr)
                if (i, k) == (self.commit[:2] if self.commit else None):
                    score *= SWITCH
                if gain > 0 and (best is None or score > best[0]):
                    best = (score, i, k, u, d, at_q, qw[i], nw[i])
        return best

    def act(self, ee, poses, goals):
        """ee: (2,) EE xy; poses/goals: (n, 3) T body-origin (x, y, yaw). Returns (action (3,), phase)."""
        ee = np.asarray(ee, float); poses = np.asarray(poses, float).reshape(self.n, 3)
        goals = np.asarray(goals, float).reshape(self.n, 3)
        pe, ye = self._update_done(poses, goals)
        if self.done.all():
            self.commit = None
            return np.zeros(3, np.float32), "DONE"
        if self.active is None or self.done[self.active]:
            score = np.where(self.done, -1, pe / POS_TOL + ye / YAW_TOL); self.active = int(np.argmax(score))
            self.commit = None
        j = self.active; self.t += 1
        best = self._plan(ee, poses, goals, j)
        if best is None:                     # nothing passes the edge rule / top-K: widen the search once
            best = self._plan(ee, poses, goals, j, relaxed=True)
        if best is None:
            self.commit = None
            tgt, ph = ee.copy(), "BLOCKED"
        else:
            _, i, k, u, d, at_q, q, n_out = best
            self.commit = (i, k)
            if at_q:
                tgt, ph = ee + d, "PUSH"
            else:
                tgt, ph = self._transit(ee, q, n_out, j, poses)
                if ph == "BLOCKED":          # contact unreachable from here: ban it for a while
                    self.ban[(i, k)] = self.t + BAN_STEPS; self.commit = None
        if ph == "BLOCKED":                  # back off towards the table centre if that is collision-free
            t = ee + _u(-ee) * 0.04
            if seg_clear(ee, t, poses, min(R_EE + 1e-3, min(sdf_body(to_body(p, ee[None]))[0] for p in poses) - 1e-4)):
                tgt = t
        tgt = np.clip(tgt, -(REACH - 0.003), REACH - 0.003)
        a = np.zeros(3, np.float32); a[:2] = np.clip((tgt - ee) / (M_PER_UNIT * GAIN), -1, 1)
        return a, ph
