"""Contact geometry and history of escaped cubes vs successful pushes (probed units; CPU).
side = cos(EE - cube, goal - cube) at step start: > 0 -> EE is on the GOAL side of the cube (a push from there
drives the cube away from its goal); a correct push has the EE behind the cube (side < 0).
History per escaped cube: initial edge / goal distance, step at which it first came within 5 cm of the edge,
outward travel before the escape and the share of it produced by EE pushes."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
U = os.path.join(V2, "../submission/results/units_v3")
RS = sys.argv[1] if len(sys.argv) > 1 else "1"
ev = json.load(open(os.path.join(V2, "results/failure_events_R%s.json" % RS.replace(",", ""))))["escape_events"]
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
HX, HY = 0.25, 0.30
edge = lambda p: np.minimum(HX - np.abs(p[..., 0]), HY - np.abs(p[..., 1]))
q = lambda v: [round(float(x), 3) for x in np.quantile(np.asarray(v, float), [.1, .25, .5, .75, .9])]
cache = {}


def load(R, s):
    if (R, s) not in cache:
        z = np.load(os.path.join(U, "s42_400k_c3_b16_euler4_fp16_probe_R%d_%s.npz" % (R, s)))
        cache[(R, s)] = dict(ent=z["ent_xyz"][..., :2].astype(np.float64), cp0=z["probe_cube_pos"][:, :, 0, :, :2].astype(np.float64),
                             ee0=z["probe_ee_pos"][:, :, 0, :2].astype(np.float64), gr=z["goal_rendered"].astype(np.float64), succ=z["success"].astype(bool))
    return cache[(R, s)]


def side_and_approach(D, e, t, j):
    c, ee, g = D["cp0"][e, t, j], D["ee0"][e, t], D["gr"][e, j]
    em = D["ent"][e, t, 0] - ee
    return float(unit(ee - c) @ unit(g - c)), float(unit(em) @ unit(c - ee))


esc_rows, hist = [], []
for r in ev:
    D = load(r["R"], r["set"]); e, j, t0 = r["ep"], r["cube"], r["t_escape"]
    traj = np.concatenate([D["cp0"][e, :1, j], D["ent"][e, :, 1 + j]], 0)        # cube xy at t=0..T
    ed = edge(traj); near = np.where(ed < 0.05)[0]
    t_near = int(near[0]) if len(near) else -1
    out_total, out_ee = 0.0, 0.0
    for t in range(t0 + 1):
        p0, p1 = D["cp0"][e, t, j], D["ent"][e, t, 1 + j]
        d_out = edge(p0) - edge(p1)                       # reduction of edge distance this step
        if d_out > 0:
            out_total += d_out
            if np.linalg.norm(p0 - D["ee0"][e, t]) < 0.06:
                out_ee += d_out
        if np.linalg.norm(p1 - p0) > 0.005 and t >= max(0, t0 - 12):
            sd, ap = side_and_approach(D, e, t, j); esc_rows.append((sd, ap))
    hist.append(dict(init_edge_d=float(ed[0]), init_goal_d=float(np.linalg.norm(traj[0] - D["gr"][e, j])),
                     t_first_within_5cm_of_edge=t_near, t_escape=t0, outward_travel=out_total, outward_share_ee=out_ee / max(out_total, 1e-9),
                     goal_edge_d=float(edge(D["gr"][e, j]))))
ref = []
for (R, s), D in cache.items():
    E, T, n = D["cp0"].shape[:3]
    for e in np.where(D["succ"])[0]:
        for t in range(T):
            for j in range(n):
                if np.linalg.norm(D["ent"][e, t, 1 + j] - D["cp0"][e, t, j]) >= 0.01 and np.linalg.norm(D["cp0"][e, t, j] - D["ee0"][e, t]) < 0.06:
                    ref.append(side_and_approach(D, e, t, j))
S = np.array(esc_rows); Rf = np.array(ref)
H = {k: [h[k] for h in hist] for k in hist[0]}
res = dict(Rs=RS,
           escape_seq=dict(n=len(S), side_cos=q(S[:, 0]), frac_ee_on_goal_side=float((S[:, 0] > 0.3).mean()), approach_cos=q(S[:, 1])),
           successful_pushes=dict(n=len(Rf), side_cos=q(Rf[:, 0]), frac_ee_on_goal_side=float((Rf[:, 0] > 0.3).mean()), approach_cos=q(Rf[:, 1])),
           escaped_cube_history={k: q(v) for k, v in H.items()},
           frac_escaped_started_within_5cm_of_edge=float(np.mean([h["init_edge_d"] < 0.05 for h in hist])))
json.dump(res, open(os.path.join(V2, "results/escape_geometry_R%s.json" % RS.replace(",", "")), "w"), indent=1)
print(json.dumps(res, indent=1))
