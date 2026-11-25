"""Corrective controller for PandaPush-3 (training-time data generation only).

Strategy: pick a push direction v (goal direction, or rotated up to 50 deg when the
cube sits too close to the edge to get directly behind it) and a push point
P = c - v*d behind the target.  Reach P along a shortest collision-free path in a
visibility graph of ring waypoints (clearance-checked straight segments, segments
that start inside a clearance radius are only allowed when they move away), re-planned
every control step.  Then push in short bounded strokes toward the goal and hand back.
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
MAX_PUSH = 4

ANGLES = [0, 10, -10, 20, -20, 30, -30, 40, -40, 50, -50, 60, -60, 70, -70]
PUSH_DISTS = [0.055, 0.047, 0.040]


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
    def _thresholds(self, cubes, goals, tier):
        thr = np.zeros(len(cubes))
        for k in range(len(cubes)):
            if k == self.j:
                thr[k] = 0.050
            else:
                solved = np.linalg.norm(cubes[k] - goals[k]) < SOLVED
                if tier == 0:
                    thr[k] = 0.060 if solved else 0.056
                else:
                    thr[k] = 0.055 if solved else 0.051
        return thr

    def _plan(self, ee, cubes, goals, v, d_p, tier):
        j = self.j
        c = cubes[j]
        thr = self._thresholds(cubes, goals, tier)
        P = c - v * d_p
        Q = c - v * (d_p + 0.022)
        nodes = [ee, P, Q]
        for r in (0.060, 0.074, 0.092):
            for k in range(16):
                a = 2 * math.pi * k / 16.0
                nodes.append(c + r * np.array([math.cos(a), math.sin(a)]))
        for k in range(len(cubes)):
            if k == j:
                continue
            for i in range(12):
                a = 2 * math.pi * i / 12.0 + 0.13
                nodes.append(cubes[k] + (thr[k] + 0.016) * np.array([math.cos(a), math.sin(a)]))
        N = np.array(nodes, dtype=float)
        valid = _in_box(N, RX, RY, 0.003)
        for k in range(len(cubes)):
            dk = np.linalg.norm(N - cubes[k], axis=1)
            m = 0.0 if k == j else 0.003
            valid &= dk >= thr[k] + m
        valid[0] = True
        valid[1] = bool(_in_box(P, RX, RY, 0.002))
        # drop waypoints too close to the EE (avoid zero-length hops)
        dee = np.linalg.norm(N - ee, axis=1)
        valid[3:] &= dee[3:] > 0.012
        idx = np.nonzero(valid)[0]
        M = N[idx]
        n = len(idx)
        A = np.repeat(M[:, None, :], n, axis=1)
        B = np.repeat(M[None, :, :], n, axis=0)
        ok = np.ones((n, n), dtype=bool)
        for k in range(len(cubes)):
            okk = _seg_ok(A, B, cubes[k], thr[k])
            if k == j:
                # pre-push -> push approach from directly behind is allowed to come close
                iq = np.nonzero(idx == 2)[0]
                ip = np.nonzero(idx == 1)[0]
                if len(iq) and len(ip):
                    okk[iq[0], ip[0]] = True
            ok &= okk
        np.fill_diagonal(ok, False)
        L = np.linalg.norm(A - B, axis=-1) + 0.02
        cost = np.where(ok, L, np.inf)
        src = int(np.nonzero(idx == 0)[0][0])
        tgt = np.nonzero(idx == 1)[0]
        if len(tgt) == 0:
            return None, np.inf
        tgt = int(tgt[0])
        # Dijkstra (dense)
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
        out = []
        for ang in ANGLES:
            v = _rot(u, ang)
            if math.cos(math.radians(ang)) * min(0.04, dist) <= 0:
                continue
            for d_p in PUSH_DISTS:
                P = c - v * d_p
                if not _in_box(P, RX, RY, 0.002):
                    continue
                if any(np.linalg.norm(P - cubes[k]) < thr[k] for k in range(len(cubes)) if k != j):
                    continue
                L = min(0.08, dist)
                end = c + v * L
                if not _edge_safe(c, v, L):
                    continue
                blocked = False
                for k in range(len(cubes)):
                    if k == j:
                        continue
                    lim = 0.052 if np.linalg.norm(cubes[k] - goals[k]) < SOLVED else 0.047
                    if _seg_min_dist(c, end, cubes[k]) < lim or \
                            _seg_min_dist(P, c + v * (min(0.04, dist) - CONTACT), cubes[k]) < 0.045:
                        blocked = True
                if blocked:
                    continue
                pen = 0.002 * abs(ang) + (0.03 if abs(ang) > 50 else 0.0) + (0.015 if d_p < 0.05 else 0.0) + (0.015 if d_p < 0.045 else 0.0)
                out.append((v, d_p, pen))
        return out

    def _select(self, ee, cubes, goals):
        any_cand = False
        for tier in (0, 1):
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
        tgt = np.clip(np.asarray(target, float),
                      [-RX + 0.002, -RY + 0.002], [RX - 0.002, RY - 0.002])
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
        return a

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
            return None, ("pushed" if self.pushes >= 1 and self.d0 is not None and dist < self.d0 else "timeout")

        if self.phase == "reach":
            if self.choice is None:
                st = self._select(ee, cubes, goals)
                if st != "ok":
                    return None, st
            v, d_p, tier = self.choice
            P = c - v * d_p
            r = ee - c
            dr = float(np.linalg.norm(r))
            arrived = (np.linalg.norm(ee - P) < 0.012) or (
                0.035 < dr < 0.068 and float(np.dot(r / max(dr, 1e-9), -v)) > 0.96)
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
        if self.pushes >= MAX_PUSH or (self.pushes >= 3 and t >= MAX_TOTAL - 1):
            return None, "pushed"
        r = ee - c
        dr = float(np.linalg.norm(r))
        u = _unit(g - c)
        if dr < 1e-6 or float(np.dot(r, u)) > 0:
            # lost the behind position
            return None, ("pushed" if self.pushes >= 1 and dist < self.d0 else "no_reach")
        w = (c - ee) / dr
        cos_wu = float(np.clip(np.dot(w, u), -1.0, 1.0))
        ang = math.degrees(math.acos(cos_wu))
        if ang <= 20.0:
            v_rot = u
        else:
            sgn = 1.0 if (w[0] * u[1] - w[1] * u[0]) > 0 else -1.0
            v_rot = _rot(w, sgn * 20.0)
        delta = min(0.04, dist)
        options = [self.choice[0]] if self.pushes == 0 else [v_rot, w, self.last_v]
        v = None
        for cand in options:
            if float(np.dot(cand, u)) > 0.3 and _edge_safe(c, cand, delta) and \
                    (self.pushes == 0 or _edge_safe(c, w, delta)):
                v = cand
                break
        if v is None:
            return None, ("pushed" if self.pushes >= 1 else "infeasible")
        self.last_v = v
        end = c + v * delta
        target = c + v * (delta - CONTACT)
        # keep other cubes clear of both the cube sweep and the EE sweep
        for k in range(len(cubes)):
            if k == self.j:
                continue
            lim = 0.052 if np.linalg.norm(cubes[k] - goals[k]) < SOLVED else 0.047
            if _seg_min_dist(c, end, cubes[k]) < lim or _seg_min_dist(ee, target, cubes[k]) < 0.045:
                return None, ("pushed" if self.pushes >= 1 else "blocked")
        self.pushes += 1
        a = self._action(ee, target, 1.0 / GAIN)
        return self._guard(a, ee, cubes, goals), "push"
