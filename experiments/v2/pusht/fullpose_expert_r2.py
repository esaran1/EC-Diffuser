"""Revision r2 of the 1T full-pose PushT expert (pre-registered: gates_expert_r2.json): r1's low-level control fixes
plus a short-horizon multi-push planner over a GRADED measured workspace. fullpose_expert.py and fullpose_expert_r1.py
are untouched.

Kept from r1 (fullpose_expert_r1.py): executed-vs-commanded feedback with push escalation and escalation bans,
contact-height z control (a_z towards 1.045 m within [-0.30, 0.05]), transit-stuck bans, cycle bans, UNREACHABLE
labelling, the quasi-static push model, candidate set, pose cost and DONE tolerances.

Changed in r2:
(1) GRADED WORKSPACE instead of r1's hard cut at x = -0.19. Measured executed fraction of commanded -x motion
    (push_one_t gate runs; results/expert_r1_dev.json): about 0.10 for EE x < -0.19, 0.58 in [-0.19, -0.15), 1.0
    above. A contact / push / transit target is admissible down to x = X_HARD = -0.21 (beyond the 0.1-execution band
    the arm does not get there); the planner scales the modelled push displacement by the executed fraction of the
    region it starts in and divides transit steps by the executed fraction of the target region, so base-side
    contacts are expensive in proportion to how badly they execute, not forbidden.
(2) SHORT-HORIZON PLANNER. Each step a sequence search over up to D = 3 pushes with the quasi-static model:
    root: the K0 = 5 best descent contacts (rate x executed fraction) x push lengths ROOT_S, each a predicted
    intermediate pose; the B = 4 best root branches (by one-push value) are continued with a beam of width 2 over
    K1 = 3 contacts x 2 lengths (depth 2) and K2 = 2 contacts x 1 length (depth 3), every stage using workspace-
    admissible contacts at the predicted pose and a transit cost from the previous push end. Value of a sequence =
    (J0 - J_end) / (total steps incl. transit); a root branch is worth its best continuation (a continuation stops
    early when the DONE tolerance is reached). The first push of the best sequence is executed (commit hysteresis as
    before); the planner re-runs every step, so the expert stays reactive. A sequence whose end pose is not DONE and
    has no admissible descent contact is a dead end (value -inf); if every sequence is a dead end the best one-push
    value is used. Overshooting into the base side is
    penalised only through the lookahead (its corrections are slow / inadmissible), r1's hand-set overshoot penalty
    and dead-end rule are not used.
(3) ESCALATION CAP. Escalated push commands are capped at gap + ESC_CAP (25 mm beyond contact; >= 25 mm commands
    execute ~96% near the T), which removes r1's escalation overshoot (r1 multiplied up to x8, clipped only by |a| <= 1).
(5) BLOCKED back-off: when transit is blocked the hand backs off 4 cm along the first clear, reachable direction among
    (towards the table centre [r1/original], away from the T, +-45 deg from that, +x, +y, -y) instead of only towards
    the centre (dev run 9850: hands stayed BLOCKED at x ~ -0.205 next to the T for >100 steps).
(4) Root push lengths ROOT_S = (6, 12, 20, 35) mm beyond the contact gap (r1: 4, 10, 20, 35; 2-6 mm commands executed
    0% near the T for the original expert).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fullpose_expert as fe  # noqa: E402
import fullpose_expert_r1 as r1  # noqa: E402
from fullpose_expert import (M_PER_UNIT, GAIN, REACH, R_EE, STANDOFF, CLR, STEP, ALIGN, PHI, SWITCH, BAN_STEPS, RHO,  # noqa: E402,F401
                             POS_TOL, YAW_TOL, R_ORB, CAND_C, CAND_N, _rot, _u, to_body, to_world, sdf_body, contact_body,
                             seg_clear, on_table, edge_violation, qs_twist, sim_push, pose_cost, wrap_angle)
from fullpose_expert_r1 import (Z_TARGET, A_Z_MIN, A_Z_MAX, MIN_CMD, NEAR_MARGIN, INEFFECTIVE_RATIO, EFFECTIVE_RATIO,  # noqa: E402,F401
                                ESC_FACTOR, ESC_MAX, N_INEFF_AT_MAX, N_TRANSIT_STUCK, N_CYCLE)

PHASES = r1.PHASES
X_HARD = -0.21
LO = np.array([X_HARD, -REACH[1]]); HI = REACH.copy()
ESC_CAP = 0.025
ROOT_S = (0.006, 0.012, 0.020, 0.035)
K0, B_ROOT, K1, S1, K2, S2 = 5, 4, 3, (0.012, 0.030), 2, (0.025,)
BEAM = 2


def exec_frac(x):
    """Measured executed fraction of commanded motion toward -x at EE x."""
    return 0.10 if x < -0.19 else (0.58 if x < -0.15 else 1.0)


def reachable(p, m=0.003):
    p = np.asarray(p, float)
    return bool(np.all(p >= LO + m) and np.all(p <= HI - m))


def clip_ws(p, m):
    return np.clip(p, LO + m, HI - m)


def descent_rows(pose, goal, params, ban=None, t=0):
    """[(expected rate, i, k, u)] for contacts with positive descent rate and an admissible pre-contact point; also the
    number of positive-rate contacts dropped only by the workspace."""
    J, dp, dth = pose_cost(pose, goal, params["cof"])
    cof = to_world(pose, params["cof"]); cw = to_world(pose, CAND_C); nw = _rot(CAND_N, pose[2])
    qw = cw + nw * (R_EE + STANDOFF); rows = []; dropped = 0
    for i in range(len(cw)):
        for k, ph in enumerate((0.0, PHI, -PHI)):
            if ban is not None and ban.get((i, k), -1) >= t:
                continue
            u = _rot(-nw[i], ph)
            V = qs_twist(cw[i] - cof, -nw[i], u, params["mu"], params["c"])
            rate = dp @ V[:2] + RHO ** 2 * dth * V[2]
            if rate > 0:
                if not reachable(qw[i]):
                    dropped += 1; continue
                rows.append((rate * exec_frac(qw[i][0]), i, k, u))
    rows.sort(key=lambda r: -r[0])
    return rows, dropped, J, qw, nw


def transit_steps(a, b, poses):
    if np.linalg.norm(b - a) < ALIGN:
        return 0.0
    n = np.linalg.norm(b - a) * (1.0 if seg_clear(a, b, poses, R_EE + CLR) else 1.3) / STEP
    f = exec_frac(b[0]) if b[0] < a[0] else 1.0
    return float(np.ceil(n)) / f


def push_outcome(pose, start, u, s, params, relaxed, ev0):
    gap = max(sdf_body(to_body(pose, start[None]))[0] - R_EE, 0.0)
    d = u * (gap + s); end = start + d
    if not reachable(end):
        return None
    f = exec_frac(min(start[0], end[0])) if d[0] < 0 else 1.0
    pn, ee_end, _ = sim_push(pose, start, d * f, params)
    if not on_table(pn, 0.005) or (not relaxed and edge_violation(pn) > max(edge_violation(pose), fe.EDGE_SLACK) + 1e-4):
        return None
    return pn, start + d * f, d


def is_done(pose, goal):
    pe = np.linalg.norm(pose[:2] - goal[:2]); ye = abs(wrap_angle(pose[2] - goal[2]))
    return pe <= POS_TOL and ye <= YAW_TOL


class FullPoseExpertR2(r1.FullPoseExpertR1):
    uses_z = True

    def __init__(self, n_obj=1, params=None):
        super().__init__(n_obj, params)
        self.stats["plans"] = 0; self.stats["blocked_backoffs"] = 0

    # --- r1 transit with the graded-workspace bounds
    def _transit(self, ee, q, n_out, j, poses):
        m = R_EE + CLR
        if seg_clear(ee, q, poses, m):
            self.orbit_dir = None
            return ee + _u(q - ee) * min(STEP, np.linalg.norm(q - ee)), "TRANSIT"
        cof = to_world(poses[j], self.p["cof"])
        d_ee = np.linalg.norm(ee - cof)
        if d_ee < R_ORB - 0.004:
            dist, cpb, nb = contact_body(to_body(poses[j], ee))
            out = _u(_rot(nb, poses[j][2]) + 0.5 * _u(ee - cof))
            for s in (0.03, 0.02, 0.01):
                t = ee + out * s
                if reachable(t) and seg_clear(ee, t, poses, min(m, sdf_body(to_body(poses[j], ee[None]))[0] - 1e-4)):
                    return t, "ESCAPE"
            return ee.copy(), "BLOCKED"
        b = q - cof; B = b @ n_out; C = b @ b - R_ORB ** 2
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
                t = clip_ws(cof + rad * np.array([np.cos(ae + sgn * da), np.sin(ae + sgn * da)]), 0.004)
                if seg_clear(ee, t, poses, m):
                    self.orbit_dir = sgn
                    return t, "TRANSIT"
        return ee.copy(), "BLOCKED"

    # --- multi-push sequence planner
    def _continue(self, pose, ee_pos, goal, steps, J0, depth, relaxed):
        """Best value (J0 - J_end) / steps over continuations from (pose, ee_pos) up to `depth` more pushes."""
        best = (J0 - pose_cost(pose, goal, self.p["cof"])[0]) / max(steps, 1.0)
        if is_done(pose, goal):
            return best
        rows, _, _, qw, nw = descent_rows(pose, goal, self.p)
        if not rows:                         # dead end: not done and no admissible descent contact -> no continuation
            return -np.inf
        if depth == 0:
            return best
        K, S = (K1, S1) if depth == 2 else (K2, S2)
        kids = []
        for rate, i, k, u in rows[:K]:
            tr = transit_steps(ee_pos, qw[i], [pose])
            for s in S:
                o = push_outcome(pose, qw[i], u, s, self.p, relaxed, None)
                if o is None:
                    continue
                pn, ee_end, _ = o
                st = steps + tr + 1.0
                kids.append(((J0 - pose_cost(pn, goal, self.p["cof"])[0]) / st, pn, ee_end, st))
        kids.sort(key=lambda r: -r[0])
        for v, pn, ee_end, st in kids[:BEAM]:
            best = max(best, self._continue(pn, ee_end, goal, st, J0, depth - 1, relaxed))
        return best

    def _plan(self, ee, poses, goals, j, relaxed=False):
        pose, goal = poses[j], goals[j]
        rows, dropped, J0, qw, nw = descent_rows(pose, goal, self.p, self.ban, self.t)
        self._ws_dropped = dropped
        cand = rows[:K0]
        if self.commit is not None:
            cand += [r for r in rows[K0:] if (r[1], r[2]) == self.commit[:2]][:1]
        roots = []
        for rate, i, k, u in cand:
            at_q = np.linalg.norm(ee - qw[i]) < ALIGN or (self.commit is not None and (i, k) == self.commit[:2]
                                                          and sdf_body(to_body(pose, ee[None]))[0] < R_EE + STANDOFF + 0.004)
            start = ee if at_q else qw[i]
            tr = 0.0 if at_q else transit_steps(ee, qw[i], poses)
            for s in ROOT_S:
                o = push_outcome(pose, start, u, s, self.p, relaxed, None)
                if o is None:
                    continue
                pn, ee_end, d = o
                st = tr + 1.0
                v1 = (J0 - pose_cost(pn, goal, self.p["cof"])[0]) / st
                roots.append([v1, i, k, u, d, at_q, qw[i], nw[i], pn, ee_end, st])
        if not roots:
            return None
        roots.sort(key=lambda r: -r[0])
        scored = []
        for r in roots[:B_ROOT]:
            v = self._continue(r[8], r[9], goal, r[10], J0, 2, relaxed)
            if (r[1], r[2]) == (self.commit[:2] if self.commit else None):
                v *= SWITCH if v > 0 else 1.0
            scored.append((v, r))
        v, r = max(scored, key=lambda x: x[0])
        if not np.isfinite(v):               # every candidate sequence ends in a dead end: fall back to the best one-push value
            v, r = roots[0][0], roots[0]
        if v <= 0:
            return None
        self.stats["plans"] += 1
        return (v, r[1], r[2], r[3], r[4], r[5], r[6], r[7])

    def act(self, ee, poses, goals):
        """As FullPoseExpertR1.act with the graded workspace bounds and the escalation cap."""
        ee = np.asarray(ee, float); ez = float(ee[2]) if ee.shape[0] >= 3 else Z_TARGET; ee = ee[:2].copy()
        poses = np.asarray(poses, float).reshape(self.n, 3); goals = np.asarray(goals, float).reshape(self.n, 3)
        a_z = float(np.clip((Z_TARGET - ez) / (M_PER_UNIT * GAIN), A_Z_MIN, A_Z_MAX))
        if self.prev is not None:
            p_ee, p_cmd, p_phase, p_j = self.prev
            c = np.linalg.norm(p_cmd); ex = (ee - p_ee) @ p_cmd / c if c > 1e-9 else 0.0
            if p_phase == "PUSH" and c >= MIN_CMD:
                near = sdf_body(to_body(poses[p_j], p_ee[None]))[0] < R_EE + NEAR_MARGIN
                if near and ex < INEFFECTIVE_RATIO * c:
                    self.stats["ineffective_push"] += 1
                    if self.esc < ESC_MAX:
                        self.esc += 1; self.stats["escalations"] += 1
                    else:
                        self.n_ineff += 1
                        if self.n_ineff >= N_INEFF_AT_MAX:
                            self._ban_commit("esc_bans")
                elif ex >= EFFECTIVE_RATIO * c:
                    self.esc = max(self.esc - 1, 0); self.n_ineff = 0
            if p_phase in ("TRANSIT", "ESCAPE") and c >= MIN_CMD:
                self.n_stuck = self.n_stuck + 1 if ex < INEFFECTIVE_RATIO * c * exec_frac(p_ee[0] + p_cmd[0]) else 0
                if self.n_stuck >= N_TRANSIT_STUCK:
                    self._ban_commit("transit_stuck_bans")
        pe, ye = self._update_done(poses, goals)
        if self.done.all():
            self.commit = None; self.prev = None; self.esc = 0
            a = np.zeros(3, np.float32); a[2] = a_z
            return a, "DONE"
        if self.active is None or self.done[self.active]:
            score = np.where(self.done, -1, pe / POS_TOL + ye / YAW_TOL); self.active = int(np.argmax(score))
            self.commit = None; self.esc = 0
        j = self.active; self.t += 1
        old_commit = self.commit
        best = self._plan(ee, poses, goals, j)
        if best is None:
            best = self._plan(ee, poses, goals, j, relaxed=True)
        if best is None:
            ws_only = self._ws_dropped > 0
            self.commit = None; self.esc = 0
            tgt, ph = ee.copy(), ("UNREACHABLE" if ws_only else "BLOCKED")
        else:
            _, i, k, u, d, at_q, q, n_out = best
            if old_commit is None or (i, k) != old_commit[:2]:
                self.esc = 0; self.n_ineff = 0
            self.commit = (i, k)
            if at_q:
                if self.esc:
                    gap = max(sdf_body(to_body(poses[j], ee[None]))[0] - R_EE, 0.0)
                    L = np.linalg.norm(d); Lesc = min(L * ESC_FACTOR ** self.esc, max(L, gap + ESC_CAP))
                    d = d * (Lesc / max(L, 1e-9))
                tgt, ph = ee + d, "PUSH"
            else:
                tgt, ph = self._transit(ee, q, n_out, j, poses)
                if ph == "BLOCKED":
                    self.ban[(i, k)] = self.t + BAN_STEPS; self.commit = None
        self.n_nopush = 0 if ph == "PUSH" else self.n_nopush + (1 if ph in ("TRANSIT", "ESCAPE") else 0)
        if self.n_nopush >= N_CYCLE:
            self._ban_commit("cycle_bans")
        if ph == "BLOCKED":                  # back off along the first clear, reachable direction (r1: centre only)
            m = min(R_EE + 1e-3, min(sdf_body(to_body(p, ee[None]))[0] for p in poses) - 1e-4)
            away = _u(ee - to_world(poses[j], self.p["cof"]))
            for dvec in (_u(-ee), away, _rot(away, 0.785), _rot(away, -0.785), np.array([1.0, 0.0]),
                         np.array([0.0, 1.0]), np.array([0.0, -1.0])):
                t = ee + dvec * 0.04
                if reachable(t) and seg_clear(ee, t, poses, m):
                    tgt = t; self.stats["blocked_backoffs"] += 1
                    break
        if ph == "UNREACHABLE":
            self.stats["unreachable"] += 1
        tgt = clip_ws(tgt, 0.003)
        a = np.zeros(3, np.float32); a[:2] = np.clip((tgt - ee) / (M_PER_UNIT * GAIN), -1, 1); a[2] = a_z
        self.prev = (ee.copy(), a[:2].astype(float) * M_PER_UNIT * GAIN, ph, j)
        return a, ph
