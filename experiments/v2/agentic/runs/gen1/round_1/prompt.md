# Task spec: PandaPush-3 corrective controller (training-time data generation only)
## World (privileged simulator state available to the controller; never to the deployed policy)
- Table top: |x| <= 0.25 m, |y| <= 0.30 m. A cube whose centre leaves this box falls off and is unrecoverable.
- End-effector (EE) reach box: |x| <= 0.2675, |y| <= 0.3175 (commands outside are clipped).
- 3 cubes, side 3.5 cm, planar xy positions `cubes[3,2]`; goals `goals[3,2]`. A cube is solved when within 4 cm of its goal.
- EE position `ee[2]` (the hand is a ~2 cm finger pad at fixed height; it pushes cubes it touches).
## Action interface (identical to the learned policy; no teleporting, no physics shortcuts)
- Action a = [ax, ay, az] in [-1, 1]^3, az must be 0. Target = EE + 0.125 m * a_xy; the operational-space controller
  executes ~85-91% of the commanded displacement within one control step, along an approximately straight line.
## Measured contact facts (from policy rollouts in this simulator)
- P(cube moves > 3 mm during a step | min EE-cube-centre distance over the step):
  2-3 cm: 0.81, 3-3.5: 0.64, 3.5-4: 0.38, 4-4.5: 0.15, 4.5-5: 0.04, 5-5.5: 0.01.
- A cube is pushed along the EE motion direction when contacted; pushing a cube from the side between it and its goal
  drives it away from the goal.
## When you are invoked (trigger, already implemented by the framework)
- Target cube j is unsolved, < 10 cm from the table edge, still on the table, and the EE is within 6 cm of it on its GOAL
  side (cos(EE - cube, goal - cube) > 0.3): the learned policy is about to push it the wrong way, often off the table.
## Your job
Write `controller.py` defining
```python
class Controller:
    def __init__(self, j: int): ...           # j = index of the target cube
    t_reach: int | None                       # control step index at which you first start pushing the target toward its goal
    def act(self, ee, cubes, goals):          # numpy float arrays [2], [3,2], [3,2]; called once per control step
        return action, status                 # action: np.array([ax, ay, 0.]) in [-1,1]  or None when finished
```
Return `None` as the action when finished, with status one of: "pushed" (made at least ~3 push steps of progress),
"solved" (target within ~1.5 cm of goal), "no_reach" (failed to reach a pushing position within 12 steps),
"infeasible" (no safe push exists, e.g. cube too close to the edge to get behind it), "blocked" (no collision-free
motion), "timeout". While running, status may be any short phase string. Hand control back quickly: total
intervention <= ~17 steps.
## Requirements (validated automatically, gates fixed)
1. Never drive into the target from its goal side (no commanded motion toward the cube while the EE is within 5 cm of it on its goal side).
2. Never push the target off the table (escape <= 1%); do not move other cubes while repositioning (<= 2% of episodes); do not disturb solved cubes (<= 2%).
3. Reach a pushing position (behind the cube w.r.t. its goal) within 12 steps in >= 85% of trigger states; blocked+infeasible <= 15%.
4. Make goal progress once pushing (median > 0). Stay inside the reach box.
5. Allowed imports: numpy, math only. No file, network, process or system access. Deterministic.


# Previous attempt (round 0)
```python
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

```
# Its automated validation report
```json
{
 "ok": true,
 "stage": "validated",
 "result": {
  "n": 600,
  "status_counts": {
   "pushed": 522,
   "solved": 3,
   "blocked": 59,
   "infeasible": 8,
   "no_reach": 8
  },
  "errors": 0,
  "reach12": 0.9,
  "escape": 0.0,
  "blocked_or_infeasible": 0.11166666666666666,
  "toward_in_contact": 0.0,
  "other_hit": 0.0,
  "harm": 0.0,
  "progress_median": 0.06967768066482155,
  "steps_to_reach_median": 3.0,
  "gates": {
   "reach12": true,
   "escape": true,
   "blocked_or_infeasible": true,
   "toward_in_contact": true,
   "other_hit": true,
   "harm": true,
   "progress": true,
   "no_errors": true,
   "PASS": true
  },
  "failure_examples": [
   {
    "status": "blocked",
    "error": null,
    "t_reach": null,
    "reach12": false,
    "steps": 0,
    "escape": false,
    "toward": 0,
    "other_hit": false,
    "harm": false,
    "progress": 0.0,
    "start": {
     "ee": [
      -0.1889,
      -0.2782
     ],
     "cubes": [
      [
       -0.235,
       -0.285
      ],
      [
       0.0459,
       -0.0987
      ],
      [
       -0.0101,
       -0.1022
      ]
     ],
     "goals": [
      [
       -0.0873,
       -0.1355
      ],
      [
       0.0459,
       -0.0987
      ],
      [
       -0.0101,
       -0.1022
      ]
     ]
    }
   },
   {
    "status": "blocked",
    "error": null,
    "t_reach": null,
    "reach12": false,
    "steps": 0,
    "escape": false,
    "toward": 0,
    "other_hit": false,
    "harm": false,
    "progress": 0.0,
    "start": {
     "ee": [
      0.1991,
      -0.2551
     ],
     "cubes": [
      [
       0.221,
       -0.285
      ],
      [
       0.1429,
       -0.0125
      ],
      [
       0.143,
       0.0419
      ]
     ],
     "goals": [
      [
       0.1014,
       -0.1616
      ],
      [
       0.1429,
       -0.0125
      ],
      [
       0.143,
       0.0419
      ]
     ]
    }
   },
   {
    "status": "blocked",
    "error": null,
    "t_reach": null,
    "reach12": false,
    "steps": 0,
    "escape": false,
    "toward": 0,
    "other_hit": false,
    "harm": false,
    "progress": 0.0,
    "start": {
     "ee": [
      0.2055,
      0.2523
     ],
     "cubes": [
      [
       0.235,
       0.285
      ],
      [
       -0.1148,
       -0.1572
      ],
      [
       0.0269,
       0.0982
      ]
     ],
     "goals": [
      [
       0.0819,
       0.1835
      ],
      [
       -0.1148,
       -0.1572
      ],
      [
       0.0269,
       0.0982
      ]
     ]
    }
   },
   {
    "status": "blocked",
    "error": null,
    "t_reach": null,
    "reach12": false,
    "steps": 0,
    "escape": false,
    "toward": 0,
    "other_hit": false,
    "harm": false,
    "progress": 0.0,
    "start": {
     "ee": [
      0.1968,
      -0.2771
     ],
     "cubes": [
      [
       0.235,
       -0.285
      ],
      [
       -0.0007,
       0.0324
      ],
      [
       -0.0775,
       -0.1324
      ]
     ],
     "goals": [
      [
       0.1086,
       -0.1611
      ],
      [
       -0.0007,
       0.0324
      ],
      [
       -0.0775,
       -0.1324
      ]
     ]
    }
   },
   {
    "status": "blocked",
    "error": null,
    "t_reach": null,
    "reach12": false,
    "steps": 0,
    "escape": false,
    "toward": 0,
    "other_hit": false,
    "harm": false,
    "progress": 0.0,
    "start": {
     "ee": [
      -0.1838,
      0.2663
     ],
     "cubes": [
      [
       -0.2278,
       0.285
      ],
      [
       -0.0668,
       0.0098
      ],
      [
       -0.1148,
       -0.1361
      ]
     ],
     "goals": [
      [
       -0.0012,
       0.0727
      ],
      [
       -0.0668,
       0.0098
      ],
      [
       -0.1148,
       -0.1361
      ]
     ]
    }
   },
   {
    "status": "blocked",
    "error": null,
    "t_reach": null,
    "reach12": false,
    "steps": 0,
    "escape": false,
    "toward": 0,
    "other_hit": false,
    "harm": false,
    "progress": 0.0,
    "start": {
     "ee": [
      0.1226,
      0.0419
     ],
     "cubes": [
      [
       0.1524,
       0.0326
      ],
      [
       0.1265,
       0.1221
      ],
      [
       0.0672,
       0.0237
      ]
     ],
     "goals": [
      [
       -0.0587,
       0.0364
      ],
      [
       0.1265,
       0.1221
      ],
      [
       0.0672,
       0.0237
      ]
     ]
    }
   }
  ]
 }
}
```
Revise the controller to pass all gates. Explain the change in a comment at the top.


# Simulator DEVELOPMENT feedback for round 0 (physics rollouts on development scenarios V0-V3 only)
Round 0 was run as the corrective controller inside the real physics simulator (the learned policy drives; your
controller takes over at each trigger state; at most 17 steps; then the policy resumes). 150 triggers. Automated
summary (geometry classes computed at the trigger state: `geometrically_feasible` = an edge-safe push point exists
within 80 deg of goal-ward, inside the reach box, with no other cube within 5 cm of it):
```json
{
 "n_triggers": 150,
 "status_counts": {
  "solved": 13,
  "pushed": 80,
  "no_reach": 19,
  "infeasible": 37,
  "null": 1
 },
 "reach12": 0.6466666666666666,
 "declined_partition": {
  "no_reach": {
   "geometrically_feasible": 18,
   "unrecoverable": 1
  },
  "infeasible": {
   "geometrically_feasible": 32,
   "unrecoverable": 5
  }
 },
 "declined_geometrically_feasible_frac": 0.8928571428571429,
 "geometry_all_triggers": {
  "unrecoverable": 7,
  "no_edge_safe_push": 0,
  "push_point_occluded": 0,
  "geometrically_feasible": 143
 },
 "reached": {
  "n": 97,
  "push_steps_median": 3.0,
  "goal_gain_median": 0.04500669479578481,
  "gain_per_push_step_median": 0.01818691861840649,
  "motion_cos_median": 0.964639787192457
 },
 "goal_gain_all_triggers_median": 0.025209979299726168
}
```
Where declines happen (automated attribution of round 0's own candidate filters, recomputed at the trigger states):
- 35 of 37 `infeasible` verdicts are returned at step 0 by `_select` (no push candidate survives).
  In 29 of them every candidate is rejected by the target-SWEEP clearance test (another cube within 4.7-5.2 cm of the
  straight 8 cm sweep of the target cube, or of the EE sweep); in 6 the push point itself is within 5 cm of another cube.
  The task geometry admits an edge-safe, unoccluded push point in 32 of the 37.
- All 19 `no_reach` segments used the full 12-step reach budget (target edge distance median 5.9 cm).
- Reached segments: median 3 push steps, median goal gain 4.5 cm, 1.8 cm per push step, cube-motion/goal cosine 0.96:
  pushes are well aimed but short.
In the physics rollouts escape and harm were rare (they are not the problem); the problems are declined corrections
on feasible states, reach-budget exhaustion, and short pushes.
Example declined trigger states (ee, cubes, goals in metres; target index):
```json
{
"geometrically_feasible": [
{
"ee": [
-0.1879,
0.0764
],
"cubes": [
[
-0.2178,
0.0305
],
[
-0.0988,
0.1338
],
[
0.129,
-0.1361
]
],
"goals": [
[
-0.1774,
0.0496
],
[
0.1383,
-0.0727
],
[
0.0514,
0.0883
]
],
"target": 0,
"status": "no_reach",
"steps": 10
},
{
"ee": [
-0.1307,
-0.0207
],
"cubes": [
[
-0.1516,
-0.0525
],
[
0.1068,
0.003
],
[
-0.1624,
0.0082
]
],
"goals": [
[
-0.1654,
-0.0342
],
[
0.1158,
0.0144
],
[
-0.1114,
-0.1351
]
],
"target": 2,
"status": "infeasible",
"steps": 3
},
{
"ee": [
0.1539,
-0.0119
],
"cubes": [
[
-0.2317,
0.246
],
[
0.1847,
0.0214
],
[
0.1494,
0.0253
]
],
"goals": [
[
-0.1774,
0.0496
],
[
0.1383,
-0.0727
],
[
0.0514,
0.0883
]
],
"target": 1,
"status": "infeasible",
"steps": 0
},
{
"ee": [
-0.108,
0.1938
],
"cubes": [
[
-0.0454,
0.2289
],
[
0.0903,
-0.0418
],
[
-0.083,
0.221
]
],
"goals": [
[
-0.0922,
-0.1254
],
[
0.0564,
-0.1924
],
[
-0.0829,
0.1752
]
],
"target": 2,
"status": "infeasible",
"steps": 0
},
{
"ee": [
0.1678,
-0.0186
],
"cubes": [
[
0.132,
-0.0648
],
[
0.0903,
-0.0418
],
[
0.1752,
-0.0518
]
],
"goals": [
[
-0.0922,
-0.1254
],
[
0.0564,
-0.1924
],
[
-0.0829,
0.1752
]
],
"target": 2,
"status": "infeasible",
"steps": 0
},
{
"ee": [
0.1443,
-0.1292
],
"cubes": [
[
0.149,
-0.0729
],
[
-0.071,
0.1453
],
[
0.1695,
-0.1084
]
],
"goals": [
[
0.1092,
0.0766
],
[
-0.0523,
0.0849
],
[
0.1171,
-0.086
]
],
"target": 2,
"status": "infeasible",
"steps": 0
},
{
"ee": [
0.0858,
0.1638
],
"cubes": [
[
0.0607,
0.1768
],
[
0.0937,
0.2107
],
[
0.1577,
-0.0443
]
],
"goals": [
[
0.0301,
0.1652
],
[
0.1091,
0.1589
],
[
0.0927,
-0.0605
]
],
"target": 1,
"status": "infeasible",
"steps": 0
},
{
"ee": [
-0.0656,
0.2014
],
"cubes": [
[
-0.0415,
0.1759
],
[
0.074,
0.1561
],
[
-0.0208,
0.2082
]
],
"goals": [
[
-0.0142,
0.1664
],
[
0.0978,
0.1749
],
[
-0.0687,
0.0614
]
],
"target": 2,
"status": "infeasible",
"steps": 0
}
]
}
```
# Confirmation criteria (evaluated once on fresh scenarios; all triggers are the denominator)
productive correction (target ends >= 2 cm closer to its goal, no target escape, no harm to solved cubes) >= 60%;
reach push contact within 12 steps (or solve) >= 70%; escape <= 5%; harm <= 10%; safe disengage >= 90%;
hybrid episode success > policy-only. The interface/contract and the sandbox rules are unchanged.
This is round 1 (one revision). Revise the controller using the task specification and this feedback. Keep what is
safe; do not trade safety for reach. Explain the changes in a comment at the top.
