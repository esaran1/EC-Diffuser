"""ONE contact-point definition shared by the prevention trigger, the teacher (v3m2), its recoverability guard and the
stage-F scorer (gates_prev2.json). Fixes the gates_prev.json inconsistency (trigger/scorer recoverability used a 4 cm
contact offset, the teacher pushed from 4.5 cm; 163/216 triggers were declined because the 4.5 cm point was outside
the measured workspace).

Physical basis (teacher_v3.py calibration on policy rollouts): the EE-cube centre distance at contact is 3.0 cm and the
teacher's push point -- where the EE centre must stand, aligned within 1.2 cm, before the push -- is P_OFF = 4.5 cm
behind the cube (P(cube moves > 3 mm) falls to 0.04 at 4.5-5 cm, so 4.5 cm is the closest stand-off that does not
disturb the cube). The EE centre must reach that point inside the MEASURED workspace (x >= X_MIN = -0.17 toward the
robot base: results/hover_teacher_diag.json -> measured_workspace).

admissible(c, uu, g, others): push direction uu for cube c toward goal g
  - within +-60 deg of the goal direction (>= 50% of the push is goal progress)
  - push point P = c - P_OFF * uu reachable: x >= X_MIN + 3 mm, |y| <= 0.3175 - 3 mm, x <= 0.2675 - 3 mm
  - P >= 4.6 cm from every other cube centre
  - a 3 cm sweep along uu keeps the cube >= 1.5 cm inside the table, and a 5 cm push does not reduce its edge distance
    below min(current, 5 cm) - 2 mm (teacher v1/v3 edge rule)
recoverable(c, g, others): solved (<= 4 cm) or some admissible direction in ANG (0, +-10, ..., +-60 deg) exists."""
import numpy as np

X_MIN, P_OFF, OTHER, SOLVED = -0.17, 0.045, 0.046, 0.04
REACH = np.array([0.2675, 0.3175]); TABLE = np.array([0.25, 0.30])
LO = np.array([X_MIN, -REACH[1]]); HI = REACH.copy()
ANG_DEG = [0, 10, -10, 20, -20, 30, -30, 40, -40, 50, -50, 60, -60]


def _u(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros_like(v)


def _rot(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def reachable(p, margin=0.003):
    return bool(np.all(p >= LO + margin) and np.all(p <= HI - margin))


def edge_dist(p):
    return float(np.min(TABLE - np.abs(p)))


def admissible(c, uu, g, others=()):
    if uu @ _u(g - c) < np.cos(np.deg2rad(60)) - 1e-9:
        return False
    P = c - P_OFF * uu
    return (reachable(P) and all(np.linalg.norm(P - o) >= OTHER for o in others)
            and bool(np.all(np.abs(c + 0.03 * uu) <= TABLE - 0.015))
            and edge_dist(c + 0.05 * uu) >= min(edge_dist(c), 0.05) - 0.002)


def directions(c, g):
    u = _u(g - c)
    return [_rot(u, np.deg2rad(a)) for a in ANG_DEG]


def recoverable(c, g, others=()):
    c, g = np.asarray(c, float), np.asarray(g, float)
    if np.linalg.norm(c - g) <= SOLVED:
        return True
    return any(admissible(c, uu, g, others) for uu in directions(c, g))


def margin(c, g, others, step=0.005, max_d=0.06):
    """smallest -x displacement (5 mm grid, <= 6 cm) that makes the cube unrecoverable (inf if none)"""
    for d in np.arange(step, max_d + 1e-9, step):
        if not recoverable(c - np.array([d, 0.0]), g, others):
            return d
    return np.inf
