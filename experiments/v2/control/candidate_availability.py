"""Generation vs selection at wrong-side contact decisions (cand8-probe units: 8 candidates logged,
candidate 0 executed = baseline policy). ONE-STEP DIRECTIONAL PROXY, not an outcome label.
At each executed step, per candidate k: commanded EE displacement m_k = 0.125*clip(unnorm(a_k,0))_xy.
  wrong-side step (executed): EE within 6 cm of cube j, on its goal side (cos(EE-cube, goal-cube) > 0.3),
                              and the executed step pushed cube j >= 5 mm away from its goal.
  candidate 'into' cube j   : |m_k| > 1.5 cm and cos(m_k, cube - EE) > 0.5 (drives into it again)
  candidate 'reposition'    : cos(m_k, pushpoint - EE) > 0.7, pushpoint 4 cm behind the cube w.r.t. its goal
Reference: correct-side pushes (EE behind the cube, side < -0.3, cube moved >= 5 mm toward its goal) in
successful episodes. Also: which candidate each medoid rule (full planned actions / first action) picks.
-> results/candidate_availability.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
U = os.path.join(V2, "../submission/results/units_v3")
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def medoid(X):                                   # X [K, F] -> index (ties -> lowest)
    d = np.linalg.norm(X[:, None] - X[None], axis=-1).sum(1)
    return int(np.argmin(d))


W, C = [], []
fit_res = []
for s in ("E0", "E1s", "E2s"):
    z = np.load(os.path.join(U, "s42_400k_c3_b16_euler4_fp16_cand8-probe_R1_%s.npz" % s))
    cn = z["candidates_norm"].astype(np.float64)                     # [E,T,K,H-1,A]
    act = z["actions"].astype(np.float64)                            # executed (unnormalised) = candidate 0
    # per-dim affine unnormalisation fitted on (candidate-0 first action, executed action)
    A_ = cn.shape[-1]; ab = []
    for d in range(A_):
        x = cn[:, :, 0, 0, d].ravel(); y = act[..., d].ravel()
        M = np.stack([x, np.ones_like(x)], 1); coef = np.linalg.lstsq(M, y, rcond=None)[0]; ab.append(coef)
        fit_res.append(float(np.abs(M @ coef - y).max()))
    ab = np.array(ab)
    un = cn * ab[:, 0] + ab[:, 1]                                    # [E,T,K,H-1,A]
    m = 0.125 * np.clip(un[..., 0, :2], -1, 1)                       # [E,T,K,2] commanded EE displacement
    ent = z["ent_xyz"][..., :2].astype(np.float64); cp0 = z["probe_cube_pos"][:, :, 0, :, :2].astype(np.float64)
    ee0 = z["probe_ee_pos"][:, :, 0, :2].astype(np.float64); gr = z["goal_rendered"].astype(np.float64); succ = z["success"].astype(bool)
    E, T, K = m.shape[:3]; n = gr.shape[1]
    for e in range(E):
        for t in range(T):
            for j in range(n):
                c0, c1, ee, g = cp0[e, t, j], ent[e, t, 1 + j], ee0[e, t], gr[e, j]
                if np.linalg.norm(c0 - ee) >= 0.06 or np.linalg.norm(c1 - c0) < 0.005:
                    continue
                side = float(unit(ee - c0) @ unit(g - c0)); prog = float(unit(c1 - c0) @ unit(g - c0))
                pp = c0 + 0.04 * unit(c0 - g)
                into = (np.linalg.norm(m[e, t], axis=-1) > 0.015) & ((unit(m[e, t]) * unit(c0 - ee)).sum(-1) > 0.5)
                repo = (unit(m[e, t]) * unit(pp - ee)).sum(-1) > 0.7
                rec = dict(into=into, repo=repo, med_full=medoid(cn[e, t].reshape(K, -1)), med_first=medoid(cn[e, t, :, 0]),
                           spread_cm=float(100 * np.linalg.norm(m[e, t] - m[e, t].mean(0), axis=-1).mean()), succ=bool(succ[e]))
                if side > 0.3 and prog < -0.3:
                    W.append(rec)
                elif side < -0.3 and prog > 0.3 and succ[e]:
                    C.append(rec)


def summ(L):
    I = np.array([r["into"] for r in L]); Rp = np.array([r["repo"] for r in L])
    mf = np.array([r["med_full"] for r in L]); m1 = np.array([r["med_first"] for r in L]); ix = np.arange(len(L))
    return dict(n_steps=len(L), mean_frac_candidates_into=float(I.mean()),
                frac_steps_all_8_into=float(I.all(1).mean()), frac_steps_majority_into=float((I.mean(1) > 0.5).mean()),
                frac_steps_any_alternative=float((~I).any(1).mean()), frac_steps_any_reposition=float(Rp.any(1).mean()),
                frac_candidate0_into=float(I[:, 0].mean()),
                medoid_full_picks_into=float(I[ix, mf].mean()), medoid_first_action_picks_into=float(I[ix, m1].mean()),
                candidate_spread_cm_median=float(np.median([r["spread_cm"] for r in L])),
                in_failed_episodes=int(sum(not r["succ"] for r in L)))


res = dict(definition=__doc__.split("\n")[1], unnorm_fit_max_abs_residual=max(fit_res),
           wrong_side_steps=summ(W) if W else None, correct_side_pushes_in_successes=summ(C) if C else None,
           wrong_side_steps_in_failed_episodes=summ([r for r in W if not r["succ"]]) if any(not r["succ"] for r in W) else None)
json.dump(res, open(os.path.join(V2, "results/candidate_availability.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
