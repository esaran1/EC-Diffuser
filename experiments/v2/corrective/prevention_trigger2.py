"""PREVENTION trigger v2 (gates_prev2.json; training-time state selection only -- privileged positions, never a policy
input). Causal: state at step t only. Same rule as prevention_trigger.py, but every test uses the shared contact model
(contact_model.py, P_OFF 4.5 cm) and the trigger additionally requires that the teacher has a plan at this state
(a fresh teacher_v3m2.TeacherV3(j).act(...) is not INFEASIBLE / BLOCKED), so trigger and teacher agree by construction.
Fires on cube j iff: unsolved, on table, recoverable now, recoverability margin toward the base <= MARGIN_MAX, EE within
R_NEAR on its far (+x) side by >= SIDE_MIN, teacher plan exists. Nearest qualifying cube to the EE is returned."""
import numpy as np
import contact_model as CM
import teacher_v3m2
MARGIN_MAX, R_NEAR, SIDE_MIN = 0.03, 0.06, 0.01


def qualifies(ee, cubes, goals, j):
    c, g = cubes[j], goals[j]; others = [cubes[k] for k in range(len(cubes)) if k != j]
    if np.linalg.norm(c - g) <= CM.SOLVED or np.any(np.abs(c) > CM.TABLE):
        return False
    r = np.linalg.norm(ee - c)
    if r >= R_NEAR or ee[0] - c[0] < SIDE_MIN:
        return False
    if not CM.recoverable(c, g, others) or CM.margin(c, g, others) > MARGIN_MAX:
        return False
    _, ph = teacher_v3m2.TeacherV3(j).act(np.asarray(ee, float), np.asarray(cubes, float), np.asarray(goals, float))
    return ph not in ("INFEASIBLE", "BLOCKED")


def prevention_trigger2(ee, cubes, goals):
    best = None
    for j in range(len(cubes)):
        if qualifies(ee, cubes, goals, j):
            r = np.linalg.norm(ee - cubes[j])
            if best is None or r < best[1]:
                best = (j, r)
    return None if best is None else best[0]
