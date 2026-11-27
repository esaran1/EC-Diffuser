"""Revision r1 of the privileged 1T full-pose PushT expert (pre-registered: gates_expert_r1.json). The original
fullpose_expert.py is untouched; geometry, push model, candidate set, cost, planner and transit logic are imported or
copied unchanged except for the three changes below (all driven by CPU analysis of the seed-9200 / 9700 gate runs,
results/expert_r1_dev.json):

(a) MOTION FEASIBILITY. Each step the executed EE displacement (measured) is compared with the previous commanded
    displacement. Near the T (sdf of the EE point < R_EE + NEAR_MARGIN) a PUSH whose executed component along the command
    is < INEFFECTIVE_RATIO of a command >= MIN_CMD counts as ineffective: the push escalation level rises by one (the
    commanded push displacement is multiplied by ESC_FACTOR ** level, level <= ESC_MAX, always within the action limit
    |a| <= 1). An effective push lowers the level by one. After N_INEFF_AT_MAX ineffective pushes at the top level the
    contact (point, direction) is banned for BAN_STEPS steps and the level resets, so the planner switches contact or
    direction. Minimum-size ineffective commands are therefore never repeated indefinitely.
    (dev data: near the T, commands of 2-6 mm executed a median 0% of the command, 10-15 mm 54%, 15-25 mm 79%,
    >= 25 mm 96%; in free space small commands execute.)
(b) CONTACT HEIGHT. The z action is no longer 0: a_z = clip((Z_TARGET - ee_z) / (M_PER_UNIT * GAIN), A_Z_MIN, A_Z_MAX)
    with Z_TARGET = 1.045 m (the OSC lower position limit = table + 0.02 m, so the controller cannot drive the hand
    lower) and a_z in [-0.30, 0.05] (inside the 1-99% range [-0.374, 0.056] of the original 1T demos). The fingertip
    boxes are centred at the grip site with half height 6.5 mm, so at the 1.045 target they span 1.0385-1.0515 m, below
    the T top (1.055 m) and above the table (1.025 m). Without it the grip site drifts to a median 1.059-1.065 m near
    the T (fingertip bottom >= 1.0525) and presses on the T's top edge.
(c) REACHABILITY. The measured workspace replaces the nominal x limit -0.2675 m on the robot-base side: commands
    toward -x execute 9-11% for EE x < -0.19, 54-62% in [-0.19, -0.15) and >= 93% above (push_one_t, both gate runs;
    PandaPush: results/hover_teacher_diag.json). Pre-contact points, push end points, transit / orbit / escape targets
    and the final target clip use x >= X_MIN_MEAS = -0.19 m (the measured base-side limit). Transit that does not execute (executed < 30% of the
    command for N_TRANSIT_STUCK steps) or an ESCAPE/TRANSIT loop without any PUSH for N_CYCLE steps bans the committed
    contact. If no admissible contact remains the phase is labelled UNREACHABLE (xy action 0, z control kept) instead
    of cycling; planning is retried every step (bans expire). One-step lookahead: an improving push whose predicted
    T pose has no workspace-feasible descent contact (a dead end, e.g. the T overshot toward the robot base so that
    only base-side contacts could correct it) is used only if every improving push leads to a dead end. When the goal's
    base-side pre-contact points are themselves outside the workspace (base_side_unreachable), predicted outcomes are
    scored with an extra overshoot penalty OVERSHOOT_W * max(goal COF x - T COF x, 0)^2, so the T is not pushed past its
    goal toward the base.
PHASES appends UNREACHABLE (indices of the original phases unchanged).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fullpose_expert as fe  # noqa: E402
from fullpose_expert import (M_PER_UNIT, GAIN, REACH, R_EE, STANDOFF, CLR, STEP, ALIGN, PHI, PUSH_S, TOP_K, SWITCH,  # noqa: E402,F401
                             BAN_STEPS, RHO, POS_TOL, YAW_TOL, POS_RE, YAW_RE, NOMINAL, R_ORB, CAND_C, CAND_N, _rot, _u,
                             to_body, to_world, sdf_body, contact_body, seg_clear, on_table, edge_violation, qs_twist,
                             sim_push, pose_cost, wrap_angle)

PHASES = fe.PHASES + ("UNREACHABLE",)
# (a)
NEAR_MARGIN = 0.010; MIN_CMD = 0.002; INEFFECTIVE_RATIO = 0.3; EFFECTIVE_RATIO = 0.6
ESC_FACTOR = 2.0; ESC_MAX = 3; N_INEFF_AT_MAX = 2
# (b)
Z_TARGET = 1.045; A_Z_MIN, A_Z_MAX = -0.30, 0.05
# (c)
X_MIN_MEAS = -0.19
N_TRANSIT_STUCK = 3; N_CYCLE = 12
OVERSHOOT_W = 10.0            # (c) penalty weight (cost units / m^2) for pushing the T past its goal toward the base
LO = np.array([X_MIN_MEAS, -REACH[1]]); HI = REACH.copy()


def reachable(p, m=0.003):
    p = np.asarray(p, float)
    return bool(np.all(p >= LO + m) and np.all(p <= HI - m))


def clip_ws(p, m):
    return np.clip(p, LO + m, HI - m)


def base_side_unreachable(goal):
    """True if, at the goal pose, base-side (-x) pre-contact points would lie outside the measured workspace, i.e. an
    overshoot toward the robot base could not be corrected."""
    return float(to_world(goal, fe.CORNERS)[:, 0].min()) - (R_EE + STANDOFF) < X_MIN_MEAS + 0.03


def ws_cost(pose, goal, params, penal):
    J = pose_cost(pose, goal, params["cof"])[0]
    if penal:
        over = to_world(goal, params["cof"])[0] - to_world(pose, params["cof"])[0]
        J += OVERSHOOT_W * max(over, 0.0) ** 2
    return J


def has_feasible_descent(pose, goal, params):
    """True if some contact whose pre-contact point lies in the measured workspace has a positive first-order
    descent rate for the pose cost (the T is not in a workspace dead end). Used as a one-step lookahead."""
    J, dp, dth = pose_cost(pose, goal, params["cof"])
    if np.sqrt(dp @ dp) <= POS_TOL and abs(dth) <= YAW_TOL:
        return True
    cof = to_world(pose, params["cof"]); cw = to_world(pose, CAND_C); nw = _rot(CAND_N, pose[2])
    qw = cw + nw * (R_EE + STANDOFF)
    ok = np.all(qw >= LO + 0.003, axis=1) & np.all(qw <= HI - 0.003, axis=1)
    for i in np.where(ok)[0]:
        for ph in (0.0, PHI, -PHI):
            V = qs_twist(cw[i] - cof, -nw[i], _rot(-nw[i], ph), params["mu"], params["c"])
            if dp @ V[:2] + RHO ** 2 * dth * V[2] > 0:
                return True
    return False


class FullPoseExpertR1(fe.FullPoseExpert):
    uses_z = True     # collect_fullpose passes the EE xyz

    def __init__(self, n_obj=1, params=None):
        super().__init__(n_obj, params)
        self.esc = 0; self.n_ineff = 0; self.prev = None; self.n_stuck = 0; self.n_nopush = 0
        self.stats = dict(ineffective_push=0, escalations=0, esc_bans=0, transit_stuck_bans=0, cycle_bans=0, unreachable=0)

    # --- transit: identical to fe.FullPoseExpert._transit except reachable / clipping use the measured workspace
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
                t = clip_ws(t, 0.004)
                if seg_clear(ee, t, poses, m):
                    self.orbit_dir = sgn
                    return t, "TRANSIT"
        return ee.copy(), "BLOCKED"

    # --- contact selection: identical to fe.FullPoseExpert._plan except the measured-workspace reachable(); also
    #     returns how many gain-positive candidates were dropped only because of the workspace
    def _plan(self, ee, poses, goals, j, relaxed=False):
        pose, goal = poses[j], goals[j]; others = [poses[k] for k in range(self.n) if k != j]
        J0, dp, dth = pose_cost(pose, goal, self.p["cof"]); ev0 = edge_violation(pose)
        penal = base_side_unreachable(goal); J0 = ws_cost(pose, goal, self.p, penal)
        cof = to_world(pose, self.p["cof"]); cw = to_world(pose, CAND_C); nw = _rot(CAND_N, pose[2])
        qw = cw + nw * (R_EE + STANDOFF)
        rows = []; self._ws_dropped = 0; dead = []
        for i in range(len(cw)):
            for k, ph in enumerate((0.0, PHI, -PHI)):
                if self.ban.get((i, k), -1) >= self.t:
                    continue
                u = _rot(-nw[i], ph)
                V = qs_twist(cw[i] - cof, -nw[i], u, self.p["mu"], self.p["c"])
                rate = dp @ V[:2] + RHO ** 2 * dth * V[2]
                if rate > 0:
                    if not reachable(qw[i]):
                        self._ws_dropped += 1; continue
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
                if not on_table(pn, 0.005) or (not relaxed and edge_violation(pn) > max(ev0, fe.EDGE_SLACK) + 1e-4):
                    continue
                gain = J0 - ws_cost(pn, goal, self.p, penal)
                score = gain / (1 + tr)
                if (i, k) == (self.commit[:2] if self.commit else None):
                    score *= SWITCH
                if gain > 0 and (best is None or score > best[0]):
                    if not has_feasible_descent(pn, goal, self.p):     # (c) workspace dead-end lookahead
                        dead.append((score, i, k, u, d, at_q, qw[i], nw[i])); continue
                    best = (score, i, k, u, d, at_q, qw[i], nw[i])
        if best is None and dead:                                      # every improving push leads to a dead end
            best = max(dead, key=lambda r: r[0])
        return best

    def _ban_commit(self, key):
        if self.commit is not None:
            self.ban[self.commit[:2]] = self.t + BAN_STEPS
            self.stats[key] += 1
        self.commit = None; self.esc = 0; self.n_ineff = 0; self.n_stuck = 0; self.n_nopush = 0

    def act(self, ee, poses, goals):
        """ee: (3,) EE xyz (or (2,) xy: z control then assumes Z_TARGET); poses/goals: (n, 3). Returns (action, phase)."""
        ee = np.asarray(ee, float); ez = float(ee[2]) if ee.shape[0] >= 3 else Z_TARGET; ee = ee[:2].copy()
        poses = np.asarray(poses, float).reshape(self.n, 3); goals = np.asarray(goals, float).reshape(self.n, 3)
        a_z = float(np.clip((Z_TARGET - ez) / (M_PER_UNIT * GAIN), A_Z_MIN, A_Z_MAX))
        # ---- (a)/(c) feedback from the previous command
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
                self.n_stuck = self.n_stuck + 1 if ex < INEFFECTIVE_RATIO * c else 0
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
                d = d * ESC_FACTOR ** self.esc
                tgt, ph = ee + d, "PUSH"
            else:
                tgt, ph = self._transit(ee, q, n_out, j, poses)
                if ph == "BLOCKED":
                    self.ban[(i, k)] = self.t + BAN_STEPS; self.commit = None
        self.n_nopush = 0 if ph == "PUSH" else self.n_nopush + (1 if ph in ("TRANSIT", "ESCAPE") else 0)
        if self.n_nopush >= N_CYCLE:
            self._ban_commit("cycle_bans")
        if ph == "BLOCKED":
            t = ee + _u(-ee) * 0.04
            if seg_clear(ee, t, poses, min(R_EE + 1e-3, min(sdf_body(to_body(p, ee[None]))[0] for p in poses) - 1e-4)):
                tgt = t
        if ph == "UNREACHABLE":
            self.stats["unreachable"] += 1
        tgt = clip_ws(tgt, 0.003)
        a = np.zeros(3, np.float32); a[:2] = np.clip((tgt - ee) / (M_PER_UNIT * GAIN), -1, 1); a[2] = a_z
        self.prev = (ee.copy(), a[:2].astype(float) * M_PER_UNIT * GAIN, ph, j)
        return a, ph
