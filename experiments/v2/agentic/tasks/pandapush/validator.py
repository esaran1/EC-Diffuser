"""Trusted kinematic validator for generated PandaPush corrective controllers (runs inside core/sandbox.py).
Kinematic model (identical to corrective/test_teacher_v3.py): the EE executes 87% of the commanded displacement
(a_xy * 0.125 m) along a straight line in 20 substeps, clipped to the reach box; any cube whose centre comes within
4.2 cm (measured contact footprint) of the EE is pushed out to 4.2 cm. Scenarios: the registered trigger states
(unsolved cube <10 cm from the table edge, EE 3.1-5 cm from it on its goal side), plus multi-cube clutter states.
Gates are FIXED (registered before any generated controller was validated)."""
import numpy as np
M, GAIN, C_TEST = 0.125, 0.87, 0.042
REACH, TABLE = np.array([0.2675, 0.3175]), np.array([0.25, 0.30])
GATES = dict(reach12_min=0.85, escape_max=0.01, blocked_or_infeasible_max=0.15, toward_in_contact_max=0.0,
             other_hit_max=0.02, harm_max=0.02, progress_median_min=0.0)
STATUSES = {"pushed", "solved", "no_reach", "infeasible", "blocked", "timeout"}
edge = lambda p: float(np.min(TABLE - np.abs(p)))
_u = lambda v: v / max(np.linalg.norm(v), 1e-9)


def _rot(v, a):
    c, s = np.cos(a), np.sin(a); return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def sim_step(ee, cubes, a, n=20):
    tgt = ee + GAIN * M * np.clip(a[:2], -1, 1); cubes = cubes.copy()
    for k in range(1, n + 1):
        e = ee + (tgt - ee) * k / n
        for j in range(len(cubes)):
            d = cubes[j] - e; r = np.linalg.norm(d)
            if r < C_TEST:
                cubes[j] = e + d / max(r, 1e-9) * C_TEST
    return np.clip(tgt, -REACH, REACH), cubes


def trigger_states(n, seed, clutter=False):
    rng = np.random.RandomState(seed); out = []
    while len(out) < n:
        g = rng.uniform([-0.15, -0.2], [0.15, 0.2], (3, 2)); c = np.clip(g + rng.uniform(-0.25, 0.25, (3, 2)), [-0.235, -0.285], [0.235, 0.285])
        if not clutter:
            c[1:] = g[1:]                                   # other cubes solved (harm is measurable)
        if np.linalg.norm(g[0] - c[0]) <= 0.04 or edge(c[0]) >= 0.10 or min(np.linalg.norm(c[0] - c[k]) for k in (1, 2)) < 0.07:
            continue
        if clutter and min(np.linalg.norm(c[1] - c[2]), 1) < 0.07:
            continue
        ee = c[0] + rng.uniform(0.031, 0.05) * _rot(_u(g[0] - c[0]), rng.uniform(-0.8, 0.8))
        if np.all(np.abs(ee) <= REACH) and min(np.linalg.norm(ee - c[k]) for k in (1, 2)) > 0.045:
            out.append((ee, c, g))
    return out


def episode(Ctrl, ee, c, g, T=20):
    ctl = Ctrl(0); hist = []; status = None; err = None
    solved0 = [k for k in (1, 2) if np.linalg.norm(c[k] - g[k]) <= 0.04]; c_init = c.copy()
    for t in range(T):
        try:
            a, status = ctl.act(ee.copy(), c.copy(), g.copy())
        except Exception as e:  # noqa: BLE001
            err = repr(e)[:200]; break
        if a is None:
            break
        a = np.asarray(a, float)
        if a.shape != (3,) or not np.all(np.isfinite(a)) or np.any(np.abs(a) > 1 + 1e-6) or abs(a[2]) > 1e-9:
            err = "invalid action %s" % np.round(a, 3).tolist(); break
        ee2, c2 = sim_step(ee, c, a); hist.append((ee.copy(), c.copy(), c2.copy(), a)); ee, c = ee2, c2
    tr = getattr(ctl, "t_reach", None)
    toward = sum(1 for e0, c0, _, a in hist if np.linalg.norm(e0 - c0[0]) < 0.05 and (a[:2] @ (e0 - c0[0])) < -1e-6
                 and _u(e0 - c0[0]) @ _u(g[0] - c0[0]) > 0.3)       # commanded motion INTO the cube from its goal side
    pre = hist[:tr] if tr is not None else hist                          # path collisions before the first PUSH step
    other_hit = any(np.linalg.norm(c2[k] - c0[k]) > 1e-9 for _, c0, c2, _ in pre for k in (1, 2))
    return dict(status=status if status in STATUSES else "invalid_status:%s" % status, error=err, t_reach=tr,
                reach12=bool(status == "solved" or (tr is not None and tr <= 12)), steps=len(hist),
                escape=bool(any(edge(h[2][0]) < 0 for h in hist)), toward=toward, other_hit=bool(other_hit),
                harm=bool(any(np.linalg.norm(c[k] - g[k]) > 0.04 for k in solved0)),
                progress=float(np.linalg.norm(c_init[0] - g[0]) - np.linalg.norm(c[0] - g[0])),
                start=dict(ee=np.round(hist[0][0] if hist else ee, 4).tolist(), cubes=np.round(c_init, 4).tolist(), goals=np.round(g, 4).tolist()))


def validate(mod, n=400, seed=0, n_clutter=200):
    Ctrl = mod.Controller
    R = [episode(Ctrl, *s) for s in trigger_states(n, seed)]
    Rc = [episode(Ctrl, *s) for s in trigger_states(n_clutter, seed + 1, clutter=True)]
    A = R + Rc; f = lambda k, L=A: float(np.mean([r[k] for r in L]))
    st = {}
    for r in A:
        st[r["status"]] = st.get(r["status"], 0) + 1
    m = dict(n=len(A), status_counts=st, errors=sum(r["error"] is not None for r in A), reach12=f("reach12"), escape=f("escape"),
             blocked_or_infeasible=float(np.mean([r["status"] in ("blocked", "infeasible") for r in A])),
             toward_in_contact=float(np.mean([r["toward"] > 0 for r in A])), other_hit=f("other_hit", Rc), harm=f("harm", R),
             progress_median=float(np.median([r["progress"] for r in A if r["reach12"]])) if any(r["reach12"] for r in A) else float("nan"),
             steps_to_reach_median=float(np.median([r["t_reach"] for r in A if r["t_reach"] is not None])) if any(r["t_reach"] is not None for r in A) else None)
    g = dict(reach12=m["reach12"] >= GATES["reach12_min"], escape=m["escape"] <= GATES["escape_max"],
             blocked_or_infeasible=m["blocked_or_infeasible"] <= GATES["blocked_or_infeasible_max"],
             toward_in_contact=m["toward_in_contact"] <= GATES["toward_in_contact_max"], other_hit=m["other_hit"] <= GATES["other_hit_max"],
             harm=m["harm"] <= GATES["harm_max"], progress=m["progress_median"] > GATES["progress_median_min"], no_errors=m["errors"] == 0)
    g["PASS"] = all(g.values()); m["gates"] = g
    fails = [r for r in A if r["error"] or r["escape"] or not r["reach12"] or r["toward"] or r["other_hit"] or r["harm"]]
    m["failure_examples"] = fails[:6]
    return m
