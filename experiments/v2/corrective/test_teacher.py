"""CPU tests for the corrective teacher with a kinematic push model:
EE moves 86% of the commanded displacement per step (measured executed/commanded ratio) along a straight line;
a cube whose centre comes within C_CONTACT of the EE path is pushed along the EE motion until contact distance.
Run: python experiments/v2/corrective/test_teacher.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from teacher import Teacher, trigger, push_direction, reachable, C_CONTACT, M_PER_UNIT, edge_dist  # noqa: E402


def sim_step(ee, cubes, a, n_sub=20):
    tgt = ee + 0.86 * M_PER_UNIT * np.clip(a[:2], -1, 1)
    cubes = cubes.copy()
    for k in range(1, n_sub + 1):
        e = ee + (tgt - ee) * k / n_sub
        for j in range(len(cubes)):
            d = cubes[j] - e; r = np.linalg.norm(d)
            if r < C_CONTACT:
                cubes[j] = e + d / max(r, 1e-9) * C_CONTACT
    return tgt, cubes


def run(ee, cubes, goals, j, T=30):
    te = Teacher(j); hist = []
    for t in range(T):
        a, ph = te.act(ee, cubes, goals)
        assert np.all(np.abs(a) <= 1.0) and a[2] == 0.0
        if ph in ("DONE", "INFEASIBLE"):
            return ph, cubes, hist
        ee2, c2 = sim_step(ee, cubes, a)
        hist.append((ph, ee.copy(), cubes.copy(), c2.copy())); ee, cubes = ee2, c2
    return "TIMEOUT", cubes, hist


def test_wrong_side_near_edge_corrected():
    # cube near the +x edge, goal inward; EE on the goal side, touching the cube (the policy's failure state)
    cubes = np.array([[0.17, 0.05], [-0.10, -0.15], [-0.05, 0.20]]); goals = np.array([[0.0, 0.05], [-0.1, -0.15], [-0.05, 0.2]])
    ee = np.array([0.14, 0.05])
    assert trigger(ee, cubes, goals) == 0
    ph, cf, hist = run(ee, cubes, goals, 0, T=40)
    assert ph == "DONE", ph
    assert np.linalg.norm(cf[0] - goals[0]) <= 0.04
    for p, e0, c0, c1 in hist:
        if p != "PUSH":
            assert np.linalg.norm(c1[0] - c0[0]) < 1e-9, ("cube moved outside PUSH phase", p)
    assert min(edge_dist(h[3][0]) for h in hist) > 0.0, "never pushed off the table"


def test_many_random_states():
    rng = np.random.RandomState(0); out = dict(corrected=0, escaped=0, timeout=0, infeasible=0, harmed_other=0)
    for i in range(400):
        g = rng.uniform([-0.15, -0.2], [0.15, 0.2], (3, 2))
        c = g + rng.uniform(-0.25, 0.25, (3, 2)); c = np.clip(c, [-0.235, -0.285], [0.235, 0.285]); c[1:] = g[1:]
        if np.linalg.norm(g[0] - c[0]) <= 0.04 or min(np.linalg.norm(c[0] - c[k]) for k in (1, 2)) < 0.07:
            continue
        u = (g[0] - c[0]) / np.linalg.norm(g[0] - c[0]); ee = c[0] + 0.032 * u       # wrong side, in contact
        ph, cf, hist = run(ee, c, g, 0, T=40)
        if edge_dist(cf[0]) < 0 or any(edge_dist(h[3][0]) < 0 for h in hist):
            out["escaped"] += 1
        elif ph == "INFEASIBLE":
            out["infeasible"] += 1; continue
        elif np.linalg.norm(cf[0] - g[0]) <= 0.04:
            out["corrected"] += 1
        else:
            out["timeout"] += 1
        out["harmed_other"] += any(np.linalg.norm(cf[k] - g[k]) > 0.04 for k in (1, 2))
    feas = out["corrected"] + out["escaped"] + out["timeout"]
    print("random wrong-side states:", out, "feasible", feas)
    assert out["escaped"] == 0 and out["corrected"] >= 0.9 * feas


def test_push_direction_validity():
    rng = np.random.RandomState(1)
    for _ in range(2000):
        c = rng.uniform([-0.25, -0.3], [0.25, 0.3]); g = rng.uniform([-0.15, -0.2], [0.15, 0.2])
        u = push_direction(c, g)
        if u is not None:
            assert reachable(c - u * 0.045) and u @ ((g - c) / np.linalg.norm(g - c)) > 0.17
            assert edge_dist(c + 0.05 * u) >= min(edge_dist(c), 0.05) - 0.002, "push never toward an edge"
    assert push_direction(np.array([0.262, 0.312]), np.array([0.0, 0.0])) is None, "corner cube, inward goal: infeasible"


def test_disengage_moves_away_without_contact():
    te = Teacher(0); cubes = np.array([[0.1, 0.1], [0.5, 0.5], [-0.5, -0.5]]); goals = np.array([[-0.1, 0.1], [0.5, 0.5], [-0.5, -0.5]])
    ee = np.array([0.07, 0.1])                                     # goal side
    a, ph = te.act(ee, cubes, goals)
    assert ph == "DISENGAGE" and a[0] < 0, "moves away from the cube (toward -x here)"


def test_other_cube_avoided_in_orbit():
    cubes = np.array([[0.0, 0.0], [0.0, 0.075], [0.3, 0.3]]); goals = np.array([[0.15, 0.0], [0.0, 0.075], [0.3, 0.3]])
    ee = np.array([-0.075 * np.cos(np.deg2rad(100)), 0.075 * np.sin(np.deg2rad(100))]) * np.array([-1, 1])
    te = Teacher(0); a, ph = te.act(ee, cubes, goals)
    w = ee + a[:2] * 0.125
    assert np.linalg.norm(w - cubes[1]) > 0.03


if __name__ == "__main__":
    fails = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            try:
                f(); print("PASS", n)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", n, repr(e))
    sys.exit(1 if fails else 0)
