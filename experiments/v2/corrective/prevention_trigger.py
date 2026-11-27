"""PREVENTION trigger (training-time state selection only; privileged positions, never a policy input). Causal:
uses only the state at step t. Fires on cube j iff: unsolved, on table, RECOVERABLE now (prevention_feasibility.contact
with the measured workspace X_MIN), its recoverability MARGIN toward the base is small (moving it MARGIN_MAX or less in
-x makes it unrecoverable), and the EE is on its far (+x) side within R_NEAR (positioned to push it toward the base).
Nearest qualifying cube to the EE is returned."""
import numpy as np
from prevention_feasibility import contact
X_MIN, MARGIN_MAX, R_NEAR, SIDE_MIN = -0.17, 0.03, 0.06, 0.01


def margin(c, g, others, xmin=X_MIN, step=0.005, max_d=0.06):
    for d in np.arange(step, max_d + 1e-9, step):
        if not contact(c - np.array([d, 0.0]), g, others, xmin)[0]:
            return d
    return np.inf


def prevention_trigger(ee, cubes, goals, xmin=X_MIN):
    best = None
    for j in range(len(cubes)):
        c, g = cubes[j], goals[j]; others = [cubes[k] for k in range(len(cubes)) if k != j]
        if np.linalg.norm(c - g) <= 0.04 or np.any(np.abs(c) > [0.25, 0.30]):
            continue
        r = np.linalg.norm(ee - c)
        if r >= R_NEAR or ee[0] - c[0] < SIDE_MIN:
            continue
        if not contact(c, g, others, xmin)[0] or margin(c, g, others, xmin) > MARGIN_MAX:
            continue
        if best is None or r < best[1]:
            best = (j, r)
    return None if best is None else best[0]
