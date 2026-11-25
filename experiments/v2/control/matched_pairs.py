"""Matched scenarios (same scene + rendered goal, different policy noise): fail under one realization, succeed
under the other. For the escaped cube of the failing run, compare both runs: wrong-side pushes of that cube
(EE on the goal side, cube moved >= 5 mm, EE within 6 cm), pushes of it away from its goal, and the onset step.
-> results/matched_pairs.json"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
U = os.path.join(V2, "../submission/results/units_v3")
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
ev = json.load(open(os.path.join(V2, "results/failure_events_R12.json")))["escape_events"]
L = {}
for R in (1, 2):
    for s in ("E0", "E1s", "E2s"):
        z = np.load(os.path.join(U, "s42_400k_c3_b16_euler4_fp16_probe_R%d_%s.npz" % (R, s)))
        L[(R, s)] = dict(ent=z["ent_xyz"][..., :2].astype(float), cp0=z["probe_cube_pos"][:, :, 0, :, :2].astype(float),
                         ee0=z["probe_ee_pos"][:, :, 0, :2].astype(float), gr=z["goal_rendered"].astype(float), succ=z["success"].astype(bool))


def pushes(D, e, j):
    out = []
    for t in range(D["cp0"].shape[1]):
        c0, c1, ee = D["cp0"][e, t, j], D["ent"][e, t, 1 + j], D["ee0"][e, t]; g = D["gr"][e, j]
        if np.linalg.norm(c1 - c0) >= 0.005 and np.linalg.norm(c0 - ee) < 0.06:
            out.append(dict(t=t, wrong_side=float(unit(ee - c0) @ unit(g - c0)) > 0.3, away=float(unit(c1 - c0) @ unit(g - c0)) < -0.3))
    return out


rows = []
for r in ev:
    R, s, e, j = r["R"], r["set"], r["ep"], r["cube"]; o = 3 - R
    if not L[(o, s)]["succ"][e]:
        continue
    pf, ps = pushes(L[(R, s)], e, j), pushes(L[(o, s)], e, j)
    onset = next((p["t"] for p in pf if p["wrong_side"] or p["away"]), -1)
    rows.append(dict(set=s, ep=e, cube=j, R_fail=R, t_escape=r["t_escape"], onset_fail=onset,
                     fail_wrong_side_pushes=sum(p["wrong_side"] for p in pf if p["t"] <= r["t_escape"]),
                     fail_away_pushes=sum(p["away"] for p in pf if p["t"] <= r["t_escape"]),
                     succ_wrong_side_pushes=sum(p["wrong_side"] for p in ps), succ_away_pushes=sum(p["away"] for p in ps),
                     succ_wrong_side_before_t_escape=sum(p["wrong_side"] for p in ps if p["t"] <= r["t_escape"]),
                     succ_min_edge_d=float(np.min(np.minimum(0.25 - np.abs(L[(o, s)]["ent"][e, :, 1 + j, 0]), 0.30 - np.abs(L[(o, s)]["ent"][e, :, 1 + j, 1]))))))
K = {k: np.array([x[k] for x in rows]) for k in rows[0]} if rows else {}
res = dict(n_matched=len(rows), n_escape_events=len(ev),
           mean_fail_wrong_side_pushes=float(K["fail_wrong_side_pushes"].mean()), mean_succ_wrong_side_pushes=float(K["succ_wrong_side_pushes"].mean()),
           mean_fail_away_pushes=float(K["fail_away_pushes"].mean()), mean_succ_away_pushes=float(K["succ_away_pushes"].mean()),
           frac_succ_run_no_wrong_side_push=float((K["succ_wrong_side_pushes"] == 0).mean()),
           succ_min_edge_d_median=float(np.median(K["succ_min_edge_d"])),
           onset_fail_quantiles=np.quantile(K["onset_fail"][K["onset_fail"] >= 0], [.25, .5, .75]).tolist(),
           t_escape_quantiles=np.quantile(K["t_escape"], [.25, .5, .75]).tolist(), pairs=rows)
json.dump(res, open(os.path.join(V2, "results/matched_pairs.json"), "w"), indent=1, default=int)
print(json.dumps({k: v for k, v in res.items() if k != "pairs"}, indent=1))
