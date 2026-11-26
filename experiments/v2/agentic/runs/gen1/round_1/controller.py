"""Corrective controller for PandaPush-3 (training-time data generation only), round 1.

Changes relative to round 0 (driven by the round-0 physics development feedback):

1. Fewer false `infeasible` verdicts at step 0.  Round 0 rejected 29/37 infeasible
   states with the target-SWEEP clearance test (8 cm straight sweep, 4.7-5.2 cm clearance
   to every other cube, plus a 4.5 cm EE-sweep test), although an edge-safe, unoccluded
   push point existed in 32/37.  Now the sweep horizon is the first stroke only
   (<= 5 cm, re-checked before every later stroke), and clearances are cube-geometry based:
   3.5 cm = face contact between cubes, so unsolved cubes need 4.2 / 3.9 / 3.7 cm
   (tiers 0/1/2) from the cube sweep; SOLVED cubes keep the strict 5.0-5.2 cm.  A third
   candidate tier relaxes the push-point-to-other-cube clearance for unsolved cubes to
   4.6 cm (P(move) at 4.5-5 cm is 0.04) for the 6 "push point within 5 cm" declines, and
   the EE-sweep clearance to solved cubes to 4.6 cm.  A neighbour that the target starts
   >= 4 cm from and only moves away from does not block the sweep (cluster states where
   the target already sits next to another cube).  A last tier 3 lets the push shove an
   UNSOLVED touching neighbour along, only if that neighbour's own sweep is edge-safe and
   stays 5 cm from every solved cube.  Solved cubes are never allowed in a sweep.
   Repositioning clearances around other cubes in tiers 0/1 are unchanged (safety kept).
2. Fewer `no_reach` (all 19 used the full 12-step budget, cube ~6 cm from the edge, i.e.
   the push point lies in the narrow strip between cube and table edge).  In round 0 a
   push point closer than 5 cm to the target could only be entered via one pre-push node
   Q, which was dropped when Q fell outside the reach box, and arrival needed < 1.2 cm.
   Now (a) any segment that lies entirely in the half-plane BEHIND the target w.r.t. the
   push direction (>= 3 cm behind its centre) may pass as close as 3.9 cm to it (contact
   there can only push it goal-ward / sideways, never from the goal side), (b) extra
   waypoints on a behind arc at 4.2-5.2 cm and Q clipped into the reach box, (c) arrival
   accepted within 1.8 cm of P or anywhere in a 20 deg behind cone at 3.3-6.8 cm.
3. Longer pushes (median 3 strokes, 4.5 cm gain).  Strokes are now up to 5.5 cm of cube
   travel (bounded by the remaining goal distance), up to 9 strokes within the 17-step
   budget, ending early at 1.5 cm from goal ("solved").  Every stroke is re-checked for
   edge safety and other-cube clearance; the goal-side guard (requirement 1) is unchanged.
"""
import math
import numpy as np

TX, TY = 0.25, 0.30          # table half extents
RX, RY = 0.2675, 0.3175      # EE reach box half extents
STEP = 0.125                 # action scale (m per unit action)
GAIN = 0.88                  # executed fraction of commanded displacement
CONTACT = 0.0275             # EE-centre to cube-centre distance at face contact
SOLVED = 0.04

MAX_REACH_STEPS = 12
MAX_TOTAL = 17
MAX_PUSH = 9
STROKE = 0.055

ANGLES = [0, 10, -10, 20, -20, 30, -30, 40, -40, 50, -50, 60, -60, 70, -70]
PUSH_DISTS = [0.055, 0.047, 0.040]

# per tier: (reposition thr unsolved, reposition thr solved,
#            cube-sweep thr unsolved, cube-sweep thr solved, EE-sweep thr unsolved, EE-sweep thr solved)
TIERS = [
    (0.056, 0.060, 0.042, 0.052, 0.045, 0.052),
    (0.051, 0.055, 0.039, 0.050, 0.042, 0.050),
    (0.046, 0.055, 0.037, 0.050, 0.040, 0.046),
    (0.046, 0.055, 0.000, 0.050, 0.030, 0.046),   # tier 3: may shove UNSOLVED neighbours
]
TARGET_THR = 0.050           # clearance to the target outside the behind zone
BEHIND_THR = 0.039           # clearance to the target inside the behind zone
BEHIND_OFF = 0.030           # behind zone: dot(x - c, v) <= -BEHIND_OFF


def _rot(v, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def _in_box(p, hx, hy, m=0.0):
    p = np.asarray(p)
    return (np.abs(p[..., 0]) <= hx - m) & (np.abs(p[..., 1]) <= hy - m)


def _clip_reach(p, m=0.003):
    return np.clip(np.asarray(p, float), [-RX + m, -RY + m], [RX - m, RY - m])


def _seg_min_dist(A, B, c):
    d = B - A
    L2 = (d * d).sum(-1)
    t = np.clip(((c - A) * d).sum(-1) / np.maximum(L2, 1e-12), 0.0, 1.0)
    p = A + t[..., None] * d
    return np.linalg.norm(p - c, axis=-1)


def _seg_ok(A, B, c, thr):
    """Segment keeps >= thr from c, or starts inside thr and moves monotonically away."""
    md = _seg_min_dist(A, B, c)
    da = np.linalg.norm(A - c, axis=-1)
    away = ((B - A) * (A - c)).sum(-1) >= 0.0
    return (md >= thr) | ((da < thr) & away)


def _edge_safe(c, v, L):
    """Cube swept from c along v by L stays on the table and never heads toward a near edge."""
    end = c + v * L
    if not _in_box(end, TX, TY, 0.015):
        return False
    for i, lim in ((0, TX), (1, TY)):
        if abs(c[i]) > lim - 0.07 and np.sign(c[i]) * v[i] > 0.05 and abs(end[i]) > lim - 0.04:
            return False
    return True


class Controller:
    def __init__(self, j: int):
        self.j = int(j)
        self.t = 0
        self.t_reach = None
        self.phase = "reach"
        self.choice = None        # (v, d_p, tier)
        self.pushes = 0
        self.d0 = None
        self.last_v = None

    # ------------------------------------------------------------------ helpers
    def _solved_mask(self, cubes, goals):
        return [bool(np.linalg.norm(cubes[k] - goals[k]) < SOLVED) for k in range(len(cubes))]

    def _thresholds(self, cubes, goals, tier):
        tr = TIERS[tier]
        sm = self._solved_mask(cubes, goals)
        thr = np.zeros(len(cubes))
        for k in range(len(cubes)):
            if k == self.j:
                thr[k] = TARGET_THR
            else:
                thr[k] = tr[1] if sm[k] else tr[0]
        return thr

    def _sweep_clear(self, cubes, goals, tier, c, v, L, ee_from, ee_to):
        tr = TIERS[tier]
        sm = self._solved_mask(cubes, goals)
        end = c + v * L
        for k in range(len(cubes)):
            if k == self.j:
                continue
            lc = tr[3] if sm[k] else tr[2]
            le = tr[5] if sm[k] else tr[4]
            md = float(_seg_min_dist(c, end, cubes[k]))
            d_start = float(np.linalg.norm(c - cubes[k]))
            if md < lc and not (d_start >= 0.040 and float(np.dot(v, c - cubes[k])) >= 0.0):
                # too close, unless the target starts clear of contact and only moves away from it
                return False
            if lc == 0.0 and md < 0.045:
                # tier 3: an unsolved neighbour may be shoved along v; it must stay safely on
                # the table and must not be shoved into a solved cube.
                nb = cubes[k] + v * L
                if not _edge_safe(cubes[k], v, L):
                    return False
                for m in range(len(cubes)):
                    if m != k and m != self.j and sm[m] and \
                            _seg_min_dist(cubes[k], nb, cubes[m]) < 0.050:
                        return False
            if _seg_min_dist(ee_from, ee_to, cubes[k]) < le:
                return False
        return True

    def _plan(self, ee, cubes, goals, v, d_p, tier):
        j = self.j
        c = cubes[j]
        thr = self._thresholds(cubes, goals, tier)
        P = c - v * d_p
        Q = _clip_reach(c - v * (d_p + 0.022))
        nodes = [ee, P, Q]
        for r in (0.060, 0.074, 0.092):
            for k in range(16):
                a = 2 * math.pi * k / 16.0
                nodes.append(c + r * np.array([math.cos(a), math.sin(a)]))
        # behind arc (inside the relaxed behind zone)
        for r in (0.042, 0.052):
            for ang in (-50, -30, -15, 15, 30, 50):
                nodes.append(c - r * _rot(v, ang))
        for k in range(len(cubes)):
            if k == j:
                continue
            for i in range(12):
                a = 2 * math.pi * i / 12.0 + 0.13
                nodes.append(cubes[k] + (thr[k] + 0.016) * np.array([math.cos(a), math.sin(a)]))
        N = np.array(nodes, dtype=float)
        valid = _in_box(N, RX, RY, 0.003)
        behind = ((N - c) @ v) <= -BEHIND_OFF
        for k in range(len(cubes)):
            dk = np.linalg.norm(N - cubes[k], axis=1)
            if k == j:
                valid &= (dk >= thr[k]) | (behind & (dk >= BEHIND_THR))
            else:
                valid &= dk >= thr[k] + 0.003
        valid[0] = True
        valid[1] = bool(_in_box(P, RX, RY, 0.002))
        dee = np.linalg.norm(N - ee, axis=1)
        valid[3:] &= dee[3:] > 0.012
        idx = np.nonzero(valid)[0]
        M = N[idx]
        n = len(idx)
        A = np.repeat(M[:, None, :], n, axis=1)
        B = np.repeat(M[None, :, :], n, axis=0)
        ok = np.ones((n, n), dtype=bool)
        bm = ((M - c) @ v) <= -BEHIND_OFF
        both_behind = bm[:, None] & bm[None, :]
        for k in range(len(cubes)):
            okk = _seg_ok(A, B, cubes[k], thr[k])
            if k == j:
                relaxed = both_behind & (_seg_min_dist(A, B, c) >= BEHIND_THR - 1e-6)
                okk = okk | relaxed
                iq = np.nonzero(idx == 2)[0]
                ip = np.nonzero(idx == 1)[0]
                if len(iq) and len(ip):
                    okk[iq[0], ip[0]] = okk[iq[0], ip[0]] or \
                        bool(_seg_min_dist(M[iq[0]], M[ip[0]], c) >= BEHIND_THR - 1e-6)
            ok &= okk
        np.fill_diagonal(ok, False)
        L = np.linalg.norm(A - B, axis=-1) + 0.02
        cost = np.where(ok, L, np.inf)
        src = int(np.nonzero(idx == 0)[0][0])
        tgt = np.nonzero(idx == 1)[0]
        if len(tgt) == 0:
            return None, np.inf
        tgt = int(tgt[0])
        dist = np.full(n, np.inf)
        prev = -np.ones(n, dtype=int)
        done = np.zeros(n, dtype=bool)
        dist[src] = 0.0
        for _ in range(n):
            cand = np.where(done, np.inf, dist)
            u = int(np.argmin(cand))
            if not np.isfinite(cand[u]):
                break
            if u == tgt:
                break
            done[u] = True
            nd = dist[u] + cost[u]
            better = nd < dist
            dist[better] = nd[better]
            prev[better] = u
        if not np.isfinite(dist[tgt]):
            return None, np.inf
        path = [tgt]
        while path[-1] != src:
            path.append(int(prev[path[-1]]))
        path.reverse()
        return [M[i] for i in path], float(dist[tgt])

    def _push_candidates(self, cubes, goals, tier):
        j = self.j
        c = cubes[j]
        g = goals[j]
        dist = float(np.linalg.norm(g - c))
        u = _unit(g - c)
        thr = self._thresholds(cubes, goals, tier)
        L = min(0.05, dist)
        out = []
        for ang in ANGLES:
            v = _rot(u, ang)
            if not _edge_safe(c, v, L):
                continue
            for d_p in PUSH_DISTS:
                P = c - v * d_p
                if not _in_box(P, RX, RY, 0.002):
                    continue
                if any(np.linalg.norm(P - cubes[k]) < thr[k] for k in range(len(cubes)) if k != j):
                    continue
                if not self._sweep_clear(cubes, goals, tier, c, v, L, P, c + v * (L - CONTACT)):
                    continue
                pen = 0.002 * abs(ang) + (0.03 if abs(ang) > 50 else 0.0) + \
                    (0.01 if d_p < 0.05 else 0.0) + (0.01 if d_p < 0.045 else 0.0) + 0.02 * tier
                out.append((v, d_p, pen))
        return out

    def _select(self, ee, cubes, goals):
        any_cand = False
        for tier in range(len(TIERS)):
            best = None
            for v, d_p, pen in self._push_candidates(cubes, goals, tier):
                any_cand = True
                path, cost = self._plan(ee, cubes, goals, v, d_p, tier)
                if path is None:
                    continue
                tot = cost + pen
                if best is None or tot < best[0]:
                    best = (tot, v, d_p, tier)
            if best is not None:
                self.choice = (best[1], best[2], best[3])
                return "ok"
        self.choice = None
        return "blocked" if any_cand else "infeasible"

    @staticmethod
    def _action(ee, target, gain):
        tgt = _clip_reach(target, 0.002)
        d = (tgt - ee) * gain / STEP
        m = float(np.max(np.abs(d)))
        if m > 1.0:
            d = d / m
        return np.array([d[0], d[1], 0.0])

    def _guard(self, a, ee, cubes, goals):
        """Requirement 1: never command motion toward the target from its goal side within 5 cm."""
        c = cubes[self.j]
        g = goals[self.j]
        r = ee - c
        dr = float(np.linalg.norm(r))
        if dr < 0.05 and dr > 1e-9 and float(np.dot(r, g - c)) > 0:
            rad = r / dr
            comp = float(np.dot(a[:2], -rad))
            if comp > 0:
                a = a.copy()
                a[:2] = a[:2] + comp * rad
        a = np.clip(a, -1.0, 1.0)
        a[2] = 0.0
        return a

    def _done_push(self, dist):
        return "pushed" if self.pushes >= 1 and self.d0 is not None and dist < self.d0 else "timeout"

    # ------------------------------------------------------------------ main
    def act(self, ee, cubes, goals):
        ee = np.asarray(ee, float)
        cubes = np.asarray(cubes, float)
        goals = np.asarray(goals, float)
        t = self.t
        self.t += 1
        c = cubes[self.j]
        g = goals[self.j]
        dist = float(np.linalg.norm(g - c))

        if dist < 0.015:
            return None, "solved"
        if t >= MAX_TOTAL:
            return None, self._done_push(dist)

        if self.phase == "reach":
            if self.choice is None:
                st = self._select(ee, cubes, goals)
                if st != "ok":
                    return None, st
            v, d_p, tier = self.choice
            P = c - v * d_p
            r = ee - c
            dr = float(np.linalg.norm(r))
            arrived = (np.linalg.norm(ee - P) < 0.018) or (
                0.033 < dr < 0.068 and float(np.dot(r / max(dr, 1e-9), -v)) > 0.94)
            if not arrived:
                if t >= MAX_REACH_STEPS:
                    return None, "no_reach"
                path, _ = self._plan(ee, cubes, goals, v, d_p, tier)
                if path is None:
                    st = self._select(ee, cubes, goals)
                    if st != "ok":
                        return None, st
                    v, d_p, tier = self.choice
                    P = c - v * d_p
                    path, _ = self._plan(ee, cubes, goals, v, d_p, tier)
                    if path is None:
                        return None, "blocked"
                nxt = path[1]
                final = np.linalg.norm(nxt - P) < 1e-9
                a = self._action(ee, nxt, 1.0 if final else 1.0 / GAIN)
                return self._guard(a, ee, cubes, goals), "reach"
            self.phase = "push"
            self.t_reach = t
            self.d0 = dist

        # ---------------- push phase
        if self.pushes >= MAX_PUSH:
            return None, "pushed"
        tier = self.choice[2]
        r = ee - c
        dr = float(np.linalg.norm(r))
        u = _unit(g - c)
        if dr < 1e-6 or float(np.dot(r, u)) > 0:
            return None, ("pushed" if self.pushes >= 1 and dist < self.d0 else "no_reach")
        w = (c - ee) / dr
        cos_wu = float(np.clip(np.dot(w, u), -1.0, 1.0))
        ang = math.degrees(math.acos(cos_wu))
        if ang <= 20.0:
            v_rot = u
        else:
            sgn = 1.0 if (w[0] * u[1] - w[1] * u[0]) > 0 else -1.0
            v_rot = _rot(w, sgn * 20.0)
        options = [self.choice[0]] if self.pushes == 0 else [v_rot, w, self.last_v]
        v = None
        target = None
        for delta in (min(STROKE, dist), min(0.035, dist)):
            for cand in options:
                if float(np.dot(cand, u)) <= 0.3:
                    continue
                if not (_edge_safe(c, cand, delta) and (self.pushes == 0 or _edge_safe(c, w, delta))):
                    continue
                tg = c + cand * (delta - CONTACT)
                if not self._sweep_clear(cubes, goals, tier, c, cand, delta, ee, tg):
                    continue
                v, target = cand, tg
                break
            if v is not None:
                break
        if v is None:
            return None, ("pushed" if self.pushes >= 1 else "blocked")
        self.last_v = v
        self.pushes += 1
        a = self._action(ee, target, 1.0 / GAIN)
        return self._guard(a, ee, cubes, goals), "push"
