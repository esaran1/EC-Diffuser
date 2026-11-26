"""HOVER trigger (training-time state selection only; privileged simulator positions, never a policy input).
Causal: uses only the entity positions observed at steps t-W .. t (W = 8) and the rendered goals.
Fires on cube j at step t iff ALL of:
  unsolved      |c_t - g_j| > 4 cm
  on table      edge distance of c_t >= 0
  near edge     edge distance of c_t < 10 cm
  sustained     |EE_s - c_s| < 10 cm for every s in [t-W, t]       (the hand stays beside the cube)
  stalled       |c_t - c_{t-W}| < 1 cm  AND  |c_{t-W} - g_j| - |c_t - g_j| < 5 mm   (no goal progress)
  own behaviour every executed step in [t-W, t) was a POLICY step (no teacher rows in the window; caller checks)
Among qualifying cubes the one nearest the EE is returned. Parameters are fixed in gates_hov.json."""
import numpy as np
W, R_NEAR, EDGE_MAX, STALL_MOVE, STALL_GAIN, SOLVED = 8, 0.10, 0.10, 0.01, 0.005, 0.04
TABLE = np.array([0.25, 0.30])


def edge_dist(p):
    return float(np.min(TABLE - np.abs(np.asarray(p)[:2])))


def hover_trigger(hist, goals):
    """hist: (W+1, 1+n_obj, 2) entity xy at steps t-W..t (row 0 = EE); goals: (n_obj, 2). -> cube index or None"""
    hist = np.asarray(hist, np.float64); goals = np.asarray(goals, np.float64)
    if hist.shape[0] < W + 1:
        return None
    hist = hist[-(W + 1):]; e = hist[:, 0]; best = None
    for j in range(goals.shape[0]):
        c = hist[:, 1 + j]; dg = np.linalg.norm(c - goals[j], axis=-1); r = np.linalg.norm(e - c, axis=-1); ed = edge_dist(c[-1])
        if dg[-1] <= SOLVED or ed < 0 or ed >= EDGE_MAX or r.max() >= R_NEAR:
            continue
        if np.linalg.norm(c[-1] - c[0]) >= STALL_MOVE or dg[0] - dg[-1] >= STALL_GAIN:
            continue
        if best is None or r[-1] < best[1]:
            best = (j, r[-1])
    return None if best is None else best[0]


def scan(states, goals, mode=None, cooldown=5, seg=17):
    """offline replay of the trigger on a logged teacher-off trace (states (T+1, 1+n, 2)); mimics the collector:
    after a firing the env is observed for `seg` steps, then `cooldown` steps without triggering. -> [(t, j)]"""
    ev, t, T = [], W, states.shape[0] - 1
    while t < T:
        if mode is not None and (mode[t - W:t] != 0).any():
            t += 1; continue
        j = hover_trigger(states[t - W:t + 1], goals)
        if j is None:
            t += 1; continue
        ev.append((t, j)); t += seg + cooldown + 1
    return ev
