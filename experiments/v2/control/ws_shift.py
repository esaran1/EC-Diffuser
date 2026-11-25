"""Covariate shift at wrong-side contact states (EE within 6 cm of its nearest cube j, side > 0.3).
Policy population: cand8-probe R1 (all such states; 8 logged candidates -> model P(into), unbiased by outcome).
Expert population: demonstrations (model P(into) = 6.5%, expert 6.2%, results/offline_ws_check.json).
Features: previous step pushed the same cube with the EE (mid-sequence), side cos, EE-cube distance, cube edge
distance, cube goal distance, step index. -> results/ws_shift.json"""
import json, os, pickle
import numpy as np
V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); U = os.path.join(V2, "../submission/results/units_v3")
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
edge = lambda p: np.minimum(0.25 - np.abs(p[..., 0]), 0.30 - np.abs(p[..., 1]))
q = lambda v: [round(float(x), 3) for x in np.quantile(np.asarray(v, float), [.25, .5, .75])]


def feats(ee_prev, c_prev, ee, c, g, t):
    pushed_prev = ee_prev is not None and np.linalg.norm(c - c_prev) >= 0.005 and np.linalg.norm(c_prev - ee_prev) < 0.06
    return dict(mid_seq=bool(pushed_prev), side=float(unit(ee - c) @ unit(g - c)), d_ee=float(np.linalg.norm(ee - c)),
                edge_d=float(edge(c)), goal_d=float(np.linalg.norm(c - g)), t=t)


P = []
for s in ("E0", "E1s", "E2s"):
    z = np.load(os.path.join(U, "s42_400k_c3_b16_euler4_fp16_cand8-probe_R1_%s.npz" % s))
    cn = z["candidates_norm"].astype(np.float64); act = z["actions"].astype(np.float64)
    ab = [np.linalg.lstsq(np.stack([cn[:, :, 0, 0, d].ravel(), np.ones(cn[:, :, 0, 0, d].size)], 1), act[..., d].ravel(), rcond=None)[0] for d in range(3)]
    m = 0.125 * np.clip(np.stack([cn[..., 0, d] * ab[d][0] + ab[d][1] for d in range(2)], -1), -1, 1)     # [E,T,K,2]
    cp0 = z["probe_cube_pos"][:, :, 0, :, :2].astype(np.float64); ee0 = z["probe_ee_pos"][:, :, 0, :2].astype(np.float64)
    gr = z["goal_rendered"].astype(np.float64)
    for e in range(cp0.shape[0]):
        for t in range(cp0.shape[1]):
            dd = np.linalg.norm(cp0[e, t] - ee0[e, t], axis=-1); j = int(np.argmin(dd))
            if dd[j] >= 0.06:
                continue
            f = feats(ee0[e, t - 1] if t else None, cp0[e, t - 1, j] if t else None, ee0[e, t], cp0[e, t, j], gr[e, j], t)
            if f["side"] <= 0.3:
                continue
            mk = m[e, t]; f["p_into"] = float(((np.linalg.norm(mk, axis=-1) > 0.015) & ((unit(mk) * unit(cp0[e, t, j] - ee0[e, t])).sum(-1) > 0.5)).mean())
            f["succ"] = bool(z["success"][e]); P.append(f)
raw = pickle.load(open("ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl", "rb"))
so = raw["state_observations"][..., :2].astype(np.float64); gg = raw["state_goals"][:, 0, 1:, :2].astype(np.float64)
X = []
for i in range(len(so)):
    for t in range(so.shape[1] - 4):
        dd = np.linalg.norm(so[i, t, 1:] - so[i, t, 0], axis=-1); j = int(np.argmin(dd))
        if dd[j] >= 0.06:
            continue
        f = feats(so[i, t - 1, 0] if t else None, so[i, t - 1, 1 + j] if t else None, so[i, t, 0], so[i, t, 1 + j], gg[i, j], t)
        if f["side"] > 0.3:
            X.append(f)


def summ(L, model_p=None):
    o = dict(n=len(L), frac_mid_sequence=float(np.mean([f["mid_seq"] for f in L])),
             **{k: q([f[k] for f in L]) for k in ("side", "d_ee", "edge_d", "goal_d", "t")})
    if "p_into" in L[0]:
        o["model_p_into"] = float(np.mean([f["p_into"] for f in L]))
        o["model_p_into_mid_seq"] = float(np.mean([f["p_into"] for f in L if f["mid_seq"]]))
        o["model_p_into_not_mid_seq"] = float(np.mean([f["p_into"] for f in L if not f["mid_seq"]]))
        o["model_p_into_edge_lt_8cm"] = float(np.mean([f["p_into"] for f in L if f["edge_d"] < 0.08])) if any(f["edge_d"] < 0.08 for f in L) else None
    return o


res = dict(policy_ws_states=summ(P), expert_ws_states=summ(X),
           expert_ws_model_p_into_offline=json.load(open(os.path.join(V2, "results/offline_ws_check.json")))["canonical_s42_400k"]["wrong_side"]["p_into_model"])
json.dump(res, open(os.path.join(V2, "results/ws_shift.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
