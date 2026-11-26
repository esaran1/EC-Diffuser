"""Rescued vs newly-failed episodes, corr3_10k (A) vs ctl10k (B), paired on identical scenarios/noise (c3, R1+R2).
From saved unit traces only: d[t] = max cube-goal distance, actions, final cube xy. Per episode:
  final_d, d_min, t_last_improve (last step d dropped >= 5 mm vs its running min), still_progressing (d fell >= 1 cm
  over the last 20 steps -> horizon-limited), act_mag_last30 / act_mag_all (conservatism), n_cubes_failed, off_table.
-> results/diag_rescued.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
U = os.path.join(V2, "../submission/results/units_v3"); SETS = ("E0", "E1s", "E2s", "E3s", "E4s")


def load(ck, ne=3, Rs=("1", "2")):
    Z = [np.load(os.path.join(U, "{}_c{}_b16_euler4_fp16_R{}_{}.npz".format(ck, ne, R, s))) for s in SETS for R in Rs]
    cat = lambda k: np.concatenate([z[k] for z in Z])
    return dict(s=cat("success").astype(bool), d=cat("d").astype(np.float64), a=cat("actions").astype(np.float64), fx=cat("final_xy"), g=cat("goal_rendered"))


def feats(X):
    d, a = X["d"], X["a"]; T = d.shape[1]
    run = np.minimum.accumulate(d, 1); imp = np.zeros(len(d), int)
    for i in range(len(d)):
        k = np.where(run[i, :-1] - run[i, 1:] >= 0.005)[0]; imp[i] = k[-1] + 1 if len(k) else 0
    pc = np.linalg.norm(X["fx"] - X["g"], axis=-1)
    off = ((np.abs(X["fx"][..., 0]) > 0.25) | (np.abs(X["fx"][..., 1]) > 0.30)).any(-1)
    am = np.linalg.norm(a[..., :2], axis=-1)
    return dict(final_d=d[:, -1], d_min=d.min(1), t_last_improve=imp, still_progressing=(d[:, -21] - d[:, -1]) >= 0.01,
                act_mag_last30=am[:, -30:].mean(1), act_mag_all=am.mean(1), n_cubes_failed=(pc > 0.04).sum(1), off_table=off,
                d_at=d[:, [0, 25, 50, 75, 99]])


def summ(F, m):
    if not m.any():
        return {}
    out = {}
    for k, v in F.items():
        v = v[m]
        out[k] = np.round(v.mean(0), 4).tolist() if v.dtype != bool else float(v.mean())
    out["n"] = int(m.sum()); return out


A, B = load("corr3_10k"), load("ctl10k"); FA, FB = feats(A), feats(B)
resc, new, bothf, boths = ~B["s"] & A["s"], B["s"] & ~A["s"], ~A["s"] & ~B["s"], A["s"] & B["s"]
res = dict(note="A=corr3_10k, B=ctl10k, c3 R1+R2 n=960 paired",
           new_failures=dict(A=summ(FA, new), B_same_eps=summ(FB, new)),
           rescued=dict(A_same_eps=summ(FA, resc), B=summ(FB, resc)),
           both_fail=dict(A=summ(FA, bothf), B=summ(FB, bothf)),
           both_success=dict(A=summ(FA, boths), B=summ(FB, boths)),
           all=dict(A=summ(FA, np.ones(len(A["s"]), bool)), B=summ(FB, np.ones(len(B["s"]), bool))),
           all_failures=dict(A=summ(FA, ~A["s"]), B=summ(FB, ~B["s"])))
json.dump(res, open(os.path.join(V2, "results/diag_rescued.json"), "w"), indent=1)
for k in ("new_failures", "rescued", "all_failures", "both_success"):
    for side, v in res[k].items():
        print("%-13s %-11s n=%-4s fin_d %.3f dmin %.3f t_imp %5.1f prog %.2f |a|30 %.3f |a| %.3f ncf %.2f off %.2f d@0,25,50,75,99 %s" % (
            k, side, v.get("n"), v["final_d"], v["d_min"], v["t_last_improve"], v["still_progressing"], v["act_mag_last30"], v["act_mag_all"], v["n_cubes_failed"], v["off_table"], v["d_at"]))
