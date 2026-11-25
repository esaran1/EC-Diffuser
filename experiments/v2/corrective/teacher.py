"""Scripted corrective TEACHER (v2 = one correction after validation on V0/V1: progress-conditioned push
continuation (strict near edges) and at most one orbit reversal; v1 preserved in teacher_v1.py) for wrong-side contact (training-label generation ONLY; uses ground-truth
simulator positions, never used by the deployed policy).

Interface (same as the policy): action a in R^3, executed as an OSC target displacement 0.125 m * clip(a) from
the current measured EE position (z pinned by the controller's table limits; teacher sends a_z = 0, the demo
median). Geometry (env config / measurements):
  table half-extent 0.25 x 0.30 m, EE target reach limits 0.2675 x 0.3175 m, cube 3.5 cm,
  EE-cube centre distance at contact ~3.0 cm (policy push-onset p10), executed/commanded displacement ~0.86.
State machine per control step (re-evaluated every step from the current state, so it reassesses after contact):
  RETREAT   target cube within SOLVED of its goal -> move radially away from it, then DONE
  PUSH      EE behind the cube w.r.t. the push direction and near the push point -> push along u, re-aimed every
            step at the current cube/goal; continues while cos(EE side) > 0.6, or > 0.3 while the previous step
            still moved the cube >= 5 mm toward its goal; within 4 cm of an edge only while cos > 0.85 (v2)
  DISENGAGE EE closer than the clearance radius and not behind -> move radially away (never pushes the cube)
  APPROACH  EE at clearance radius within 20 deg of the push-point bearing -> move to the push point
  ORBIT     otherwise -> step <= 35 deg around the cube at the clearance radius (7.5 cm; 5.5 / 4.5 cm when the
            wider circle leaves the reach box near an edge), shortest feasible way, avoiding other cubes
Push direction u = unit(goal - cube); if its push point is out of reach (near an edge) the direction is rotated
(up to 80 deg, keeping a goal-reducing component, and never reducing the cube's edge distance below
min(current, 5 cm)) to the nearest admissible one; if none exists the state is INFEASIBLE (no label)."""
import numpy as np

M_PER_UNIT = 0.125
REACH = np.array([0.2675, 0.3175]); TABLE = np.array([0.25, 0.30])
C_CONTACT, P_OFF, R_CLEAR = 0.030, 0.045, 0.075
STEP_MAX, PUSH_MAX, SOLVED = 0.05, 0.05, 0.015
OTHER_CLEAR = 0.055
ORBIT_RADII = (R_CLEAR, 0.055, 0.045)      # clearance radii tried in order (contact at 0.030)
PHASES = ("PUSH", "DISENGAGE", "APPROACH", "ORBIT", "RETREAT", "DONE", "INFEASIBLE")


def _u(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros_like(v)


def _rot(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def reachable(p, margin=0.005):
    return bool(np.all(np.abs(p) <= REACH - margin))


def push_direction(c, g):
    """Goal-directed push direction with a reachable push point, or None (infeasible)."""
    u = _u(g - c)
    for k in range(0, 9):
        for sgn in ((1,) if k == 0 else (1, -1)):
            uu = _rot(u, sgn * np.deg2rad(10 * k))
            safe = edge_dist(c + 0.05 * uu) >= min(edge_dist(c), 0.05) - 0.002     # never drive it toward an edge
            if uu @ u > 0.17 and reachable(c - uu * P_OFF) and safe:
                return uu
    return None


def clamp_target(t):
    return np.clip(t, -(REACH - 0.002), REACH - 0.002)


def to_action(ee, target, step_max):
    d = target - ee; n = np.linalg.norm(d)
    if n > step_max:
        d = d * step_max / n
    a = np.zeros(3, np.float32); a[:2] = np.clip(d / M_PER_UNIT, -1, 1)
    return a


class Teacher:
    """One instance per environment / segment. act() is called once per control step."""

    def __init__(self, j):
        self.j, self.retreat_left, self.phase, self.orbit_dir, self.prev_c, self.reversals = j, 1, None, None, None, 0

    def act(self, ee, cubes, goals):
        j = self.j; c, g = cubes[j], goals[j]
        dg = np.linalg.norm(g - c); rel = ee - c; r = np.linalg.norm(rel)
        if dg <= SOLVED:
            if self.retreat_left <= 0:
                self.phase = "DONE"; return np.zeros(3, np.float32), self.phase
            self.retreat_left -= 1; self.phase = "RETREAT"
            return to_action(ee, clamp_target(c + _u(rel) * R_CLEAR), STEP_MAX), self.phase
        u = push_direction(c, g)
        if u is None:
            self.phase = "INFEASIBLE"; return np.zeros(3, np.float32), self.phase
        p = c - u * P_OFF
        behind = r > 1e-6 and (rel / r) @ (-u) > 0.85
        if self.phase != "ORBIT":
            self.orbit_dir = None
        cosb = (rel / r) @ (-u) if r > 1e-6 else -1.0
        prog = (self.prev_c is not None) and float((c - self.prev_c) @ u) > 0.005      # last step moved it toward goal
        near_edge = edge_dist(c) < 0.04                                                   # lateral error -> escape risk
        keep_push = self.phase == "PUSH" and r < P_OFF + 0.02 and (
            cosb > 0.85 if near_edge else (cosb > 0.6 or (cosb > 0.3 and prog)))          # v2
        self.prev_c = c.copy()
        if behind and np.linalg.norm(ee - p) < 0.02 or keep_push:
            self.phase = "PUSH"
            s = min(max(dg * (u @ _u(g - c)), 0.0) + 0.005, PUSH_MAX)
            return to_action(ee, clamp_target(c - u * C_CONTACT + u * s), PUSH_MAX + C_CONTACT), self.phase
        if r < ORBIT_RADII[-1] - 0.005 or (r < R_CLEAR - 0.01 and self._radius_ok(c, rel, cubes, R_CLEAR)):
            self.phase = "DISENGAGE"
            rad = next((q for q in ORBIT_RADII if self._radius_ok(c, rel, cubes, q)), ORBIT_RADII[-1])
            t = c + _u(rel if r > 1e-6 else -u) * rad
            t = self._avoid(t, c, cubes, ee)
            return to_action(ee, clamp_target(t), STEP_MAX), self.phase
        th_e = np.arctan2(rel[1], rel[0]); th_p = np.arctan2(-u[1], -u[0])
        dth = (th_p - th_e + np.pi) % (2 * np.pi) - np.pi
        if abs(dth) < np.deg2rad(20):
            self.phase = "APPROACH"
            return to_action(ee, clamp_target(p), STEP_MAX), self.phase
        self.phase = "ORBIT"
        first = self.orbit_dir if self.orbit_dir is not None else (np.sign(dth) or 1.0)
        for sgn in ((first, -first) if self.reversals == 0 else (first,)):   # committed direction (hysteresis);
            for rad in ORBIT_RADII:                    # reverse at most once (v2), near an edge try smaller radii
                step = min(abs(dth), np.deg2rad(35)) if sgn == np.sign(dth) else np.deg2rad(35)
                th = th_e + sgn * step
                w = c + rad * np.array([np.cos(th), np.sin(th)])
                if reachable(w, 0.0) and self._clear(w, cubes):
                    if self.orbit_dir is not None and sgn != self.orbit_dir:
                        self.reversals += 1
                    self.orbit_dir = sgn
                    return to_action(ee, w, STEP_MAX), self.phase
        self.phase = "INFEASIBLE"                      # no reachable, collision-free way around the cube
        return np.zeros(3, np.float32), self.phase

    def _radius_ok(self, c, rel, cubes, rad):
        w = c + _u(rel) * rad
        return reachable(w, 0.0) and self._clear(w, cubes)

    def _clear(self, w, cubes):
        return all(np.linalg.norm(w - cubes[k]) > OTHER_CLEAR for k in range(len(cubes)) if k != self.j)

    def _avoid(self, t, c, cubes, ee):
        if self._clear(t, cubes):
            return t
        rel = t - c; th0 = np.arctan2(rel[1], rel[0])
        for k in (1, -1, 2, -2):
            w = c + R_CLEAR * np.array([np.cos(th0 + k * np.deg2rad(30)), np.sin(th0 + k * np.deg2rad(30))])
            if self._clear(w, cubes):
                return w
        return t


def edge_dist(p):
    return float(np.min(TABLE - np.abs(p)))


def trigger(ee, cubes, goals, near_edge=0.10, on_table_only=False):
    """Privileged state-selection trigger (data collection only): unsolved cube (> 4 cm from its goal) with the
    EE within 6 cm and on its goal side (cos > 0.3), cube within `near_edge` of the table edge.
    on_table_only (teacher v3 collection, amendment 2): skip cubes whose centre is already beyond the table edge
    (fallen, unrecoverable; the original trigger re-fired on them every cooldown).
    Returns the cube index or None."""
    best = None
    for j in range(len(cubes)):
        c, g = cubes[j], goals[j]; rel = ee - c; r = np.linalg.norm(rel)
        if np.linalg.norm(g - c) > 0.04 and r < 0.06 and r > 1e-6 and (rel / r) @ _u(g - c) > 0.3 and edge_dist(c) < near_edge \
                and (not on_table_only or edge_dist(c) >= 0.0):
            if best is None or r < best[1]:
                best = (j, r)
    return None if best is None else best[0]
