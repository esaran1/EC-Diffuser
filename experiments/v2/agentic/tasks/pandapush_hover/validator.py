"""Trusted kinematic validator for generated HOVER-state corrective controllers (runs inside core/sandbox.py).
States: the 214 DEVELOPMENT hover-trigger states of H00-H03 (dev_states.npz; target cube is index 0). No confirmation
data. Kinematic model as tasks/pandapush/validator.py (87% of the commanded displacement along a straight line in 20
substeps, reach-box clip; cubes within 4.2 cm of the EE are pushed out to 4.2 cm -> conservative for SAFETY checks).
Every state is run TWICE (fresh controller each time, deterministic):
  credit run : the TARGET is moved only by contact within 3.0 cm (real-sim P(move) 0.81 at 2-3 cm vs 0.38 at 3.5-4 cm;
               the 4.2 cm footprint would credit pushes that never touch it); other cubes 4.2 cm. -> productive contact
               (target moved and its goal distance drops > 2 mm), progress
  safety run : every cube moved within 4.2 cm (conservative) -> escape, other-cube hits before first contact, harm,
               commanded motion into the target from its goal side
Gates are FIXED (agentic/gates_hover_gen.json, registered before the generator ran)."""
import os
import numpy as np
M, GAIN, C_TEST, C_PROD = 0.125, 0.87, 0.042, 0.030
REACH, TABLE = np.array([0.2675, 0.3175]), np.array([0.25, 0.30])
GATES = dict(prod_contact12_min=0.60, progress_median_min=0.02, toward_in_contact_max=0.0, escape_max=0.01,
             other_hit_max=0.02, harm_max=0.02)
STATUSES = {"pushed", "solved", "no_reach", "infeasible", "blocked", "timeout"}
edge = lambda p: float(np.min(TABLE - np.abs(p)))
_u = lambda v: v / max(np.linalg.norm(v), 1e-9)
D = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev_states.npz"))


def sim_step(ee, cubes, a, c_target, n=20):
    tgt = ee + GAIN * M * np.clip(a[:2], -1, 1); cubes = cubes.copy(); moved = False
    for k in range(1, n + 1):
        e = ee + (tgt - ee) * k / n
        for j in range(len(cubes)):
            d = cubes[j] - e; r = np.linalg.norm(d); cf = c_target if j == 0 else C_TEST
            if r < cf:
                cubes[j] = e + d / max(r, 1e-9) * cf; moved |= j == 0
    return np.clip(tgt, -REACH, REACH), cubes, moved


def episode(Ctrl, ee, c, g, T=17):
    cr = run(Ctrl, ee, c, g, T, C_PROD); sf = run(Ctrl, ee, c, g, T, C_TEST)
    return dict(sf, prod_contact12=cr["prod_contact12"], first_productive=cr["first_productive"], progress=cr["progress"],
                status=cr["status"], error=cr["error"] or sf["error"], progress_safety_model=sf["progress"])


def run(Ctrl, ee, c, g, T, c_target):
    ctl = Ctrl(0); hist = []; status = None; err = None; first_prod = None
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
        ee2, c2, moved = sim_step(ee, c, a, c_target)
        gain = np.linalg.norm(c[0] - g[0]) - np.linalg.norm(c2[0] - g[0])
        if first_prod is None and moved and gain > 0.002:
            first_prod = t
        hist.append((ee.copy(), c.copy(), c2.copy(), a)); ee, c = ee2, c2
    toward = sum(1 for e0, c0, _, a in hist if np.linalg.norm(e0 - c0[0]) < 0.05 and (a[:2] @ (e0 - c0[0])) < -1e-6
                 and _u(e0 - c0[0]) @ _u(g[0] - c0[0]) > 0.3)
    pre = hist[:first_prod] if first_prod is not None else hist
    other_hit = any(np.linalg.norm(c2[k] - c0[k]) > 1e-9 for _, c0, c2, _ in pre for k in (1, 2))
    return dict(status=status if status in STATUSES else "invalid_status:%s" % status, error=err,
                prod_contact12=bool(first_prod is not None and first_prod < 12), first_productive=first_prod, steps=len(hist),
                escape=bool(any(edge(h[2][0]) < 0 for h in hist)), toward=toward, other_hit=bool(other_hit),
                harm=bool(any(np.linalg.norm(c[k] - g[k]) > 0.04 for k in solved0)),
                progress=float(np.linalg.norm(c_init[0] - g[0]) - np.linalg.norm(c[0] - g[0])),
                start=dict(ee=np.round(hist[0][0] if hist else ee, 4).tolist(), cubes=np.round(c_init, 4).tolist(), goals=np.round(g, 4).tolist()))


def validate(mod, **_):
    Ctrl = mod.Controller
    A = [episode(Ctrl, D["ee"][i], D["cubes"][i], D["goals"][i]) for i in range(len(D["ee"]))]
    f = lambda k: float(np.mean([r[k] for r in A])); st = {}
    for r in A:
        st[r["status"]] = st.get(r["status"], 0) + 1
    fp = [r["first_productive"] for r in A if r["first_productive"] is not None]
    m = dict(n=len(A), status_counts=st, errors=sum(r["error"] is not None for r in A), prod_contact12=f("prod_contact12"),
             progress_median=float(np.median([r["progress"] for r in A])), progress_mean=f("progress"), escape=f("escape"),
             toward_in_contact=float(np.mean([r["toward"] > 0 for r in A])), other_hit=f("other_hit"), harm=f("harm"),
             first_productive_median=float(np.median(fp)) if fp else None, steps_median=float(np.median([r["steps"] for r in A])))
    g = dict(prod_contact12=m["prod_contact12"] >= GATES["prod_contact12_min"], progress=m["progress_median"] >= GATES["progress_median_min"],
             toward_in_contact=m["toward_in_contact"] <= GATES["toward_in_contact_max"], escape=m["escape"] <= GATES["escape_max"],
             other_hit=m["other_hit"] <= GATES["other_hit_max"], harm=m["harm"] <= GATES["harm_max"], no_errors=m["errors"] == 0)
    g["PASS"] = all(g.values()); m["gates"] = g
    m["failure_examples"] = [r for r in A if r["error"] or r["escape"] or not r["prod_contact12"] or r["toward"] or r["other_hit"] or r["harm"]][:6]
    return m
