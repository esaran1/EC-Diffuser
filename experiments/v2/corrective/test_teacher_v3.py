"""CPU tests for teacher v3 (kinematic push model of test_teacher.py: EE executes 87% of the command along a
straight line; a cube whose centre comes within C_CONTACT of the EE path is pushed to contact distance).
Also compares the v3 and v1 shortened interventions on the same random wrong-side near-edge states.
Run: python3 experiments/v2/corrective/test_teacher_v3.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from teacher_v3 import TeacherV3, ShortTeacherV3, push_direction, edge_dist, C_CONTACT, M_PER_UNIT, R_MIN  # noqa: E402
from teacher_short import ShortTeacher  # noqa: E402
from teacher_v1 import trigger  # noqa: E402

GAIN = 0.87
C_TEST = 0.042   # measured contact footprint (dev iteration 3)


def sim_step(ee, cubes, a, n_sub=20):
    tgt = ee + GAIN * M_PER_UNIT * np.clip(a[:2], -1, 1); cubes = cubes.copy()
    for k in range(1, n_sub + 1):
        e = ee + (tgt - ee) * k / n_sub
        for j in range(len(cubes)):
            d = cubes[j] - e; r = np.linalg.norm(d)
            if r < C_TEST:
                cubes[j] = e + d / max(r, 1e-9) * C_TEST
    return np.clip(tgt, -np.array([0.2675, 0.3175]), np.array([0.2675, 0.3175])), cubes


def run_short(cls, ee, cubes, goals, j, T=20):
    te = cls(j); hist = []
    for t in range(T):
        a, ph = te.act(ee, cubes, goals)
        if a is None:
            break
        assert np.all(np.abs(a) <= 1.0) and a[2] == 0.0
        ee2, c2 = sim_step(ee, cubes, a); hist.append((ph, ee.copy(), cubes.copy(), c2.copy())); ee, cubes = ee2, c2
    return te, cubes, hist


def random_states(n, seed):
    rng = np.random.RandomState(seed); out = []
    while len(out) < n:
        g = rng.uniform([-0.15, -0.2], [0.15, 0.2], (3, 2)); c = g + rng.uniform(-0.25, 0.25, (3, 2))
        c = np.clip(c, [-0.235, -0.285], [0.235, 0.285]); c[1:] = g[1:]
        if np.linalg.norm(g[0] - c[0]) <= 0.04 or min(np.linalg.norm(c[0] - c[k]) for k in (1, 2)) < 0.07 or edge_dist(c[0]) >= 0.10:
            continue
        u = (g[0] - c[0]) / np.linalg.norm(g[0] - c[0]); ee = c[0] + rng.uniform(0.031, 0.05) * _rot(u, rng.uniform(-0.8, 0.8))
        if trigger(ee, c, g) == 0:
            out.append((ee, c, g))
    return out


def _rot(v, a):
    cs, s = np.cos(a), np.sin(a); return np.array([cs * v[0] - s * v[1], s * v[0] + cs * v[1]])


def compare(n=400):
    res = {}
    for name, cls in (("v3", ShortTeacherV3), ("v1short", ShortTeacher)):
        S = dict(reach12=0, escape=0, infeasible=0, blocked=0, moved_before_push=0, steps_to_reach=[])
        for ee, c, g in random_states(n, 0):
            te, cf, hist = run_short(cls, ee, c, g, 0)
            if te.t_reach is not None and te.t_reach <= 12 or te.status == "solved":
                S["reach12"] += 1; S["steps_to_reach"].append(te.t_reach if te.t_reach is not None else 0)
            S["escape"] += any(edge_dist(h[3][0]) < 0 for h in hist)
            S["infeasible"] += te.status == "infeasible"; S["blocked"] += te.status == "blocked"
            pre = [h for h in hist if h[0] != "PUSH"][: (te.t_reach if te.t_reach is not None else len(hist))]
            S["moved_before_push"] += any(edge_dist(h[3][0]) < edge_dist(h[2][0]) - 0.002 for h in pre)
        S["steps_to_reach"] = float(np.median(S["steps_to_reach"])) if S["steps_to_reach"] else None
        res[name] = {k: (v / n if isinstance(v, int) else v) for k, v in S.items()}
    return res


def test_compare_v3_vs_v1():
    r = compare(); print("kinematic short-intervention comparison:", r)
    # with the measured 4.2 cm contact footprint the start states (EE 3.1-5 cm) are already in contact, so the
    # first retreat step can move the cube in either teacher; the real-simulator gates (G1-G6) are the arbiter
    assert r["v3"]["escape"] == 0 and r["v3"]["reach12"] >= 0.85 and r["v3"]["blocked"] <= 0.05
    assert r["v3"]["steps_to_reach"] < r["v1short"]["steps_to_reach"]


def test_never_moves_toward_cube_when_in_contact():
    rng = np.random.RandomState(3)
    for _ in range(300):
        ee, c, g = random_states(1, rng.randint(1 << 30))[0]
        te = TeacherV3(0); a, ph = te.act(ee, c, g)
        if ph in ("PUSH", "INFEASIBLE", "BLOCKED"):
            continue
        d = a[:2] * M_PER_UNIT
        if np.linalg.norm(ee - c[0]) < R_MIN:
            assert d @ (ee - c[0]) >= -1e-6, "commanded motion toward the cube from the wrong side"


def test_full_correction_reaches_goal():
    cubes = np.array([[0.17, 0.05], [-0.10, -0.15], [-0.05, 0.20]]); goals = np.array([[0.0, 0.05], [-0.1, -0.15], [-0.05, 0.2]])
    ee = np.array([0.14, 0.05]); te = TeacherV3(0)
    for t in range(40):
        a, ph = te.act(ee, cubes, goals)
        if ph in ("DONE", "INFEASIBLE", "BLOCKED"):
            break
        ee, cubes = sim_step(ee, cubes, a)
    assert ph == "DONE" and np.linalg.norm(cubes[0] - goals[0]) <= 0.04 and edge_dist(cubes[0]) > 0, (ph, cubes[0])


def test_other_cubes_not_hit_on_path():
    rng = np.random.RandomState(5); hits = 0; n = 0
    for _ in range(300):
        g = rng.uniform([-0.15, -0.2], [0.15, 0.2], (3, 2)); c = rng.uniform([-0.2, -0.25], [0.2, 0.25], (3, 2))
        if min(np.linalg.norm(c[a] - c[b]) for a, b in ((0, 1), (0, 2), (1, 2))) < 0.08 or np.linalg.norm(g[0] - c[0]) < 0.05:
            continue
        u = (g[0] - c[0]) / np.linalg.norm(g[0] - c[0]); ee = c[0] + 0.035 * u; te = TeacherV3(0); n += 1
        for t in range(14):
            a, ph = te.act(ee, c, g)
            if ph in ("PUSH", "DONE", "INFEASIBLE", "BLOCKED"):
                break
            ee2, c2 = sim_step(ee, c, a)
            hits += any(np.linalg.norm(c2[k] - c[k]) > 1e-9 for k in (1, 2)); ee, c = ee2, c2
    print("other-cube contacts before PUSH: %d / %d" % (hits, n)); assert hits <= 0.02 * n


if __name__ == "__main__":
    fails = 0
    for nm, f in list(globals().items()):
        if nm.startswith("test_"):
            try:
                f(); print("PASS", nm)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", nm, repr(e))
    sys.exit(1 if fails else 0)
