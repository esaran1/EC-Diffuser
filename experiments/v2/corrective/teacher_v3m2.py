"""v3m2 = teacher v3m with ONE registered change (gates_prev2.json): push directions, the push-point reachability test
and the recoverability guard use the shared contact model (contact_model.py: P_OFF 4.5 cm push point, measured
workspace x >= -0.17, +-60 deg, other-cube clearance, edge rules) -- the same definition the prevention trigger and the
scorer use. Generated mechanically from teacher_v3m.py; everything else (planner, phases, clips, short teacher) identical."""
"""v3m = teacher v3 with TWO registered changes only (gates_prev.json): (1) the MEASURED asymmetric workspace x >= -0.17
(toward the robot base) replaces the symmetric reach box in every clip / reachability test; (2) a push direction is
allowed only if a 5 cm push keeps the cube recoverable. Generated mechanically from teacher_v3.py; everything else identical."""
"""Corrective TEACHER v3 (dev iteration 3; earlier iterations kept in teacher_v3_dev1.py / teacher_v3_dev2.py) (training-label generation ONLY; privileged ground-truth xy, never seen by the deployed policy).

Evidence from the failed short-teacher run (V4/V5 traces, results/corrective/sval_*): the v1 state machine lost its
reach budget to DISENGAGE<->ORBIT chattering (disengage drove to a 7.5 cm circle, orbit then stepped on a 5.5 cm
circle, re-triggering disengage), 35-deg orbit chords, and stalls against the reach box. OSC tracking is linear
(executed/commanded 0.85-0.91 for 0.5-12.5 cm commands, measured on policy rollouts), so slow motion was not a
controller limit (the policy moves ~9 cm/step; v1 capped steps at 5 cm).

v3 replaces the state machine with ONE geometric planner re-solved every control step from the measured state:
  push direction u : unit(goal - cube), rotated <= 80 deg only if the push point is out of the reach box, never
                     reducing the cube's edge distance below min(current, 5 cm) (v1 rule, unchanged)
  push point p     : cube - P_OFF * u
  path             : shortest collision-free path EE -> p around the target-cube disc (radius RHO; tangent-arc-
                     tangent, either side), reach-box feasible, sides scored by length + proximity to other cubes;
                     side kept (hysteresis) unless the other is >= SWITCH shorter or the current side is blocked
  command          : pure pursuit -- the point LOOK ahead along the path, shrunk until the straight EE->target
                     segment clears the target cube (R_MIN) and the other cubes (R_OTHER) and stays in reach
  inside the disc  : (EE closer than RHO, not behind) the first path leg is an outward-tangential departure; the
                     commanded motion never has a component toward the target cube (no wrong-side pushing)
  PUSH             : EE within ALIGN of p (or already pushing and still behind, cos > 0.6) -> drive through the
                     cube along u by min(goal distance, PUSH_MAX)
Phases: PUSH / DEPART / PATH / RETREAT / DONE / INFEASIBLE ('BLOCKED' = no collision-free command either side).
Action interface identical to the policy: a_xy = displacement / 0.125 m (clipped to [-1, 1]), a_z = 0."""
import numpy as np
import contact_model as CM

M_PER_UNIT = 0.125
REACH = np.array([0.2675, 0.3175]); TABLE = np.array([0.25, 0.30])
X_MIN_WS = -0.17                          # v3m: MEASURED workspace limit toward the robot base (hover_teacher_diag.json)
LO = np.array([X_MIN_WS, -REACH[1]]); HI = REACH.copy()
C_CONTACT, P_OFF = 0.030, 0.045           # EE-cube centre distance at contact; push-point offset
# dev iteration 3: clearances from the MEASURED contact footprint (policy rollouts: P(cube moves > 3 mm | min EE-cube
# distance on the step) = 0.38 / 0.15 / 0.04 / 0.01 at 3.5-4 / 4-4.5 / 4.5-5 / 5-5.5 cm); dev-2 DEPART steps at 4.3-5 cm
# dragged the cube 1-3 cm/step. (dev-1/2 values: RHO 0.050, R_MIN 0.040, R_OTHER 0.045, R_OTHER_HARD 0.036)
RHO, R_MIN, R_OTHER = 0.060, 0.050, 0.050  # planning radius; min clearance of a commanded segment (target / other cubes)
R_OTHER_HARD, BRAKE = 0.042, 0.06          # hard clearance to other cubes; contact pull-back length
R_PASS = 0.040                             # tightest planned pass between a near-edge cube and the reach limit (penalised)
LOOK, PUSH_MAX, ALIGN, SOLVED = 0.075, 0.05, 0.012, 0.015
SWITCH = 0.04
PHASES = ("PUSH", "DEPART", "PATH", "RETREAT", "DONE", "INFEASIBLE", "BLOCKED")


def _u(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros_like(v)


def _rot(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def edge_dist(p):
    return float(np.min(TABLE - np.abs(p)))


def reachable(p, margin=0.003):
    return CM.reachable(p, margin)


def push_direction(c, g, others=()):
    """v3m2: the first direction (0, +-10, .., +-60 deg) admissible under the shared contact model whose 5 cm push keeps
    the cube recoverable under the same model (contact_model.py)"""
    for uu in CM.directions(c, g):
        if CM.admissible(c, uu, g, others) and CM.recoverable(c + 0.05 * uu, g, others):
            return uu
    return None


def seg_clear(a, b, q, r):
    """min distance from point q to segment ab >= r"""
    d = b - a; L2 = d @ d
    s = 0.0 if L2 < 1e-12 else np.clip((q - a) @ d / L2, 0.0, 1.0)
    return np.linalg.norm(a + s * d - q) >= r


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def path_around(e, p, c, side, rho=RHO, n_arc=24):
    """Polyline from e to p going around disc (c, rho) on `side` (+1 CCW, -1 CW). e may be inside the disc
    (then it first departs outward-tangentially). Returns list of points (excluding e)."""
    re, rp = np.linalg.norm(e - c), np.linalg.norm(p - c)
    if seg_clear(e, p, c, min(R_MIN, rp - 0.002)) and re >= R_MIN:     # direct (closest approach is the push point)
        return [p]
    pts = []
    th_e = np.arctan2(*(e - c)[::-1])
    if re < rho:                                   # departure: outward + tangential toward the chosen side
        th_t = th_e + side * np.deg2rad(35)
        e2 = c + rho * np.array([np.cos(th_t), np.sin(th_t)]); pts.append(e2); th_start = th_t
    else:
        th_start = th_e + side * np.arccos(min(1.0, rho / re))      # tangent point
    rp_ = max(rp, 1e-6); th_p = np.arctan2(*(p - c)[::-1])
    th_end = th_p - side * np.arccos(min(1.0, rho / rp_)) if rp_ > rho else th_p
    dth = _wrap(th_end - th_start)
    if np.sign(dth) != side and abs(dth) > 1e-6:
        dth += side * 2 * np.pi
    n = max(1, int(np.ceil(abs(dth) / (2 * np.pi / n_arc))))
    for k in range(1, n + 1):
        th = th_start + dth * k / n
        pts.append(c + rho * np.array([np.cos(th), np.sin(th)]))
    pts.append(p)
    return pts


def poly_len(e, pts):
    q = [e] + list(pts)
    return float(sum(np.linalg.norm(q[i + 1] - q[i]) for i in range(len(q) - 1)))


def to_action(d):
    a = np.zeros(3, np.float32); a[:2] = np.clip(d / M_PER_UNIT, -1, 1)
    return a


class TeacherV3:
    """One instance per segment; act() once per control step from measured ground-truth xy."""

    def __init__(self, j):
        self.j, self.side, self.phase, self.retreat_left, self.stuck, self.switched = j, None, None, 1, 0, False
        self.prev_ee = None; self._u_push = None

    def _others(self, cubes):
        return [cubes[k] for k in range(len(cubes)) if k != self.j]

    def _side_cost(self, e, p, c, cubes, side):
        # arc points outside the reach box are projected onto it; the side is feasible only if every projected
        # point still clears the cube (R_MIN) -- near an edge the EE can pass between the cube and the box limit
        pts = [np.clip(q, LO + 0.002, HI - 0.002) for q in path_around(e, p, c, side)]
        # near an edge the only way behind the cube may be a tight pass (>= R_PASS) between cube and reach limit
        if not all(np.linalg.norm(q - c) >= R_PASS - 1e-6 for q in pts[:-1]) or not reachable(pts[-1], 0.0):
            return np.inf, pts
        pen = sum(max(0.0, R_OTHER + 0.01 - np.linalg.norm(q - o)) * 10 for q in pts for o in self._others(cubes))
        pen += sum(max(0.0, R_MIN - np.linalg.norm(q - c)) * 20 for q in pts[:-1])
        return poly_len(e, pts) + pen, pts

    def _pursue(self, e, pts, c, cubes, away_ok):
        """walk LOOK along the polyline, shrink until the straight command is collision-free"""
        q = [e] + list(pts); L = LOOK
        while L >= 0.008:
            rem, tgt = L, q[-1]
            for i in range(len(q) - 1):
                sl = np.linalg.norm(q[i + 1] - q[i])
                if rem <= sl:
                    tgt = q[i] + (q[i + 1] - q[i]) * (rem / max(sl, 1e-9)); break
                rem -= sl
            tgt = np.clip(tgt, LO + 0.002, HI - 0.002)
            # other cubes: keep R_OTHER, but if the EE is already closer (wedged between cubes) only require that
            # it does not get closer (dev iteration 1: 22% of segments were BLOCKED from such starts)
            ok = all(seg_clear(e, tgt, o, min(R_OTHER, max(R_OTHER_HARD, np.linalg.norm(e - o)) - 0.002) if np.linalg.norm(e - o) >= R_OTHER_HARD
                              else np.linalg.norm(e - o) - 0.002) for o in self._others(cubes))
            if np.linalg.norm(e - c) >= R_MIN:
                # final leg into the push point (inside R_MIN, behind the cube within 20 deg of the push line):
                # allowed if the segment's closest approach is the target itself
                rt = np.linalg.norm(tgt - c); behind_t = self._u_push is not None and rt > 1e-6 and ((tgt - c) / rt) @ (-self._u_push) > np.cos(np.deg2rad(20))
                r_path = min([R_MIN] + [np.linalg.norm(x - c) for x in pts[:-1]])      # tight edge pass, if planned
                ok = ok and seg_clear(e, tgt, c, min(r_path, rt - 0.002) if behind_t else r_path - 0.002)
            else:                                  # inside: never move toward the cube
                ok = ok and (tgt - e) @ (e - c) >= -1e-9 and away_ok
            if ok:
                return tgt
            L *= 0.6
        return None

    def act(self, ee, cubes, goals):
        j = self.j; c, g = cubes[j], goals[j]; rel = ee - c; r = np.linalg.norm(rel); dg = np.linalg.norm(g - c)
        moved = None if self.prev_ee is None else np.linalg.norm(ee - self.prev_ee)
        self.prev_ee = ee.copy()
        if dg <= SOLVED:
            if self.retreat_left <= 0:
                self.phase = "DONE"; return np.zeros(3, np.float32), self.phase
            self.retreat_left -= 1; self.phase = "RETREAT"
            t = np.clip(c + _u(rel) * RHO, LO + 0.002, HI - 0.002)
            return to_action(t - ee), self.phase
        u = push_direction(c, g, self._others(cubes))
        if u is None:
            self.phase = "INFEASIBLE"; return np.zeros(3, np.float32), self.phase
        p = c - u * P_OFF; self._u_push = u
        cos_b = (rel / max(r, 1e-9)) @ (-u)
        if (np.linalg.norm(ee - p) < ALIGN) or (self.phase == "PUSH" and cos_b > 0.6 and r < P_OFF + 0.02):
            self.phase = "PUSH"
            s = min(max(dg * (u @ _u(g - c)), 0.0) + 0.005, PUSH_MAX)
            # aim along u through the cube, correcting lateral offset of the EE w.r.t. the cube's push line
            lat = rel - (rel @ u) * u
            t = c - u * C_CONTACT + u * s - 0.5 * lat
            return to_action(np.clip(t, LO + 0.002, HI - 0.002) - ee), self.phase
        # stall feedback (EE pinned, e.g. by the reach box): switch side once
        if moved is not None and self.phase in ("PATH", "DEPART") and moved < 0.004:
            self.stuck += 1
        else:
            self.stuck = 0
        costs = {s: self._side_cost(ee, p, c, cubes, s) for s in (1, -1)}
        if self.side is None or not np.isfinite(costs[self.side][0]) or costs[-self.side][0] < costs[self.side][0] - SWITCH:
            self.side = min(costs, key=lambda s: costs[s][0])
        if self.stuck >= 2 and not self.switched and np.isfinite(costs[-self.side][0]):
            self.side, self.switched, self.stuck = -self.side, True, 0
        # contact pull-back (dev iteration 1: the 35-deg departure retracted only ~1 cm while the cube was still sliding)
        if r < R_MIN and cos_b < 0.85:
            for side in (self.side, -self.side):
                tgt = np.clip(ee + BRAKE * _rot(_u(rel), side * np.deg2rad(25)), LO + 0.002, HI - 0.002)
                if (tgt - ee) @ rel > 0 and all(np.linalg.norm(tgt - o) >= min(R_OTHER_HARD, np.linalg.norm(ee - o)) and
                                                seg_clear(ee, tgt, o, min(R_OTHER_HARD, np.linalg.norm(ee - o)) - 0.002) for o in self._others(cubes)):
                    self.side = side; self.phase = "DEPART"
                    return to_action(tgt - ee), self.phase
        for side in (self.side, -self.side):
            cost, pts = costs[side]
            if not np.isfinite(cost):
                continue
            tgt = self._pursue(ee, pts, c, cubes, away_ok=True)
            if tgt is not None:
                self.side = side
                self.phase = "DEPART" if r < RHO and cos_b < 0.85 else "PATH"
                return to_action(tgt - ee), self.phase
        self.phase = "BLOCKED"
        return np.zeros(3, np.float32), self.phase


REACH_MAX, N_PUSH = 12, 3


class ShortTeacherV3:
    """Shortened intervention with v3 planning: depart -> reach the push point -> N_PUSH push steps -> hand back.
    status: pushed / solved / no_reach (REACH_MAX steps without PUSH) / infeasible / blocked / timeout"""

    def __init__(self, j):
        self.t = TeacherV3(j); self.j = j; self.steps = 0; self.n_push = 0; self.t_reach = None; self.status = None

    def act(self, ee, cubes, goals):
        if self.status is not None:
            return None, self.status
        a, ph = self.t.act(ee, cubes, goals)
        if ph == "DONE":
            self.status = "solved"; return None, ph
        if ph in ("INFEASIBLE", "BLOCKED"):
            self.status = ph.lower(); return None, ph
        if ph == "PUSH":
            if self.t_reach is None:
                self.t_reach = self.steps
            self.n_push += 1
        elif self.t_reach is None and self.steps >= REACH_MAX:
            self.status = "no_reach"; return None, ph
        if self.steps >= REACH_MAX + N_PUSH + 2:
            self.status = "timeout"; return None, ph
        self.steps += 1
        if self.n_push >= N_PUSH:
            self.status = "pushed"
        return a, ph
