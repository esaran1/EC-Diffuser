"""Lightweight failure taxonomy for the corrected-evaluator baseline (3 training
seeds x R1,R2 x E0-E4s, NFE4 FP16). Uses only saved traces: per-step max-cube
distance d[t], final cube xy, rendered goal, actions, scenario init/goal.
Output: results/failure_modes.json.

Categories (mutually exclusive, first match):
  reached_then_lost : max-cube distance was <= 4 cm at some step, final > 4 cm
  near_miss         : never reached, final max distance in (4, 6] cm
  stalled           : final > 6 cm and d changed < 1 cm over the last 30 steps
  slow_progress     : final > 6 cm, still moving at the end (horizon-limited)
"""
import json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
U = os.path.join(EXP, "submission/results/units_v3")
SETS = {"E0": "replicate0_n96.pkl", "E1s": "replicate1_n96.pkl", "E2s": "replicate2_n96.pkl",
        "E3s": "replicate3_n96.pkl", "E4s": "replicate4_n96.pkl"}
TH = 0.04


def load(ckpt, R, s, cfg="euler4_fp16", ne=3):
    return np.load(os.path.join(U, "{}_c{}_b16_{}_R{}_{}.npz".format(ckpt, ne, cfg, R, s)))


def categorize(z):
    d = z["d"].astype(np.float32); fd = z["final_d"]; fail = ~z["success"].astype(bool)
    reached = (d <= TH).any(1)
    tail = np.abs(d[:, -1] - d[:, -30])
    cat = np.full(len(fd), "success", dtype=object)
    cat[fail & reached] = "reached_then_lost"
    m = fail & ~reached
    cat[m & (fd <= 0.06)] = "near_miss"
    cat[m & (fd > 0.06) & (tail < 0.01)] = "stalled"
    cat[m & (fd > 0.06) & (tail >= 0.01)] = "slow_progress"
    return cat


def main(ckpts=("s42_400k", "s43_400k", "s44_400k"), cfg="euler4_fp16", out_name="failure_modes.json"):
    rows = []
    for s, fn in SETS.items():
        ep = pickle.load(open(os.path.join(EXP, "isaacgym_episode_sets", fn), "rb"))
        init, goal = np.asarray(ep["init"]), np.asarray(ep["goal"])
        init_d = np.linalg.norm(init - goal, axis=-1)            # per-cube intended displacement
        for ck in ckpts:
            for R in (1, 2):
                p = os.path.join(U, "{}_c3_b16_{}_R{}_{}.npz".format(ck, cfg, R, s))
                if not os.path.exists(p):
                    continue
                z = np.load(p); cat = categorize(z)
                per_cube = np.linalg.norm(z["final_xy"] - z["goal_rendered"], axis=-1)
                act = np.linalg.norm(z["actions"], axis=-1)
                for e in range(len(cat)):
                    rows.append(dict(set=s, ep=e, ckpt=ck, R=R, cat=cat[e], final_d=float(z["final_d"][e]),
                                     n_cubes_failed=int((per_cube[e] > TH).sum()),
                                     init_max_d=float(init_d[e].max()), init_sum_d=float(init_d[e].sum()),
                                     goal_shift=float(z["goal_shift"][e]),
                                     act_last20=float(act[e, -20:].mean()), act_first20=float(act[e, :20].mean())))
    fails = [r for r in rows if r["cat"] != "success"]
    cats = ["reached_then_lost", "near_miss", "stalled", "slow_progress"]
    res = dict(n_episodes=len(rows), n_fail=len(fails), fail_rate=len(fails) / len(rows),
               category_share={c: sum(r["cat"] == c for r in fails) / len(fails) for c in cats},
               n_cubes_failed_share={k: sum(r["n_cubes_failed"] == k for r in fails) / len(fails) for k in (1, 2, 3)})
    # persistence: per (set, ep) failure count over 6 runs (3 seeds x 2 noise realizations)
    key = {}
    for r in rows:
        key.setdefault((r["set"], r["ep"]), []).append(r["cat"] != "success")
    cnt = np.array([sum(v) for v in key.values()]); nrun = np.array([len(v) for v in key.values()])
    res["scenario_fail_count_hist_over_6_runs"] = np.bincount(cnt[nrun == 6], minlength=7).tolist()
    pf = float(np.mean([r["cat"] != "success" for r in rows]))
    from math import comb
    res["binomial_expected_hist_if_iid"] = [round(len(cnt) * comb(6, k) * pf ** k * (1 - pf) ** (6 - k), 1) for k in range(7)]
    hard = {k for k, v in key.items() if sum(v) >= 3}
    res["share_of_failures_in_scenarios_failing_>=3of6"] = sum((r["set"], r["ep"]) in hard for r in fails) / len(fails)
    # scenario difficulty predictors (scenario-level fail rate vs initial displacement)
    sd = {}
    for r in rows:
        sd.setdefault((r["set"], r["ep"]), (r["init_max_d"], r["init_sum_d"], r["goal_shift"]))
    keys = list(key); fr = np.array([np.mean(key[k]) for k in keys]); X = np.array([sd[k] for k in keys])
    res["corr_scenario_failrate_vs"] = dict(init_max_d=float(np.corrcoef(fr, X[:, 0])[0, 1]),
                                            init_sum_d=float(np.corrcoef(fr, X[:, 1])[0, 1]),
                                            goal_shift=float(np.corrcoef(fr, X[:, 2])[0, 1]))
    q = np.quantile(X[:, 1], [0, .25, .5, .75, 1.0])
    res["fail_rate_by_init_sum_d_quartile"] = [float(fr[(X[:, 1] >= q[i]) & (X[:, 1] <= q[i + 1])].mean()) for i in range(4)]
    res["final_d_fail_quantiles_cm"] = [round(100 * float(v), 1) for v in np.quantile([r["final_d"] for r in fails], [.1, .25, .5, .75, .9])]
    res["act_norm_last20_fail_vs_success"] = [float(np.mean([r["act_last20"] for r in fails])),
                                              float(np.mean([r["act_last20"] for r in rows if r["cat"] == "success"]))]
    # ejection: a cube ends >15 cm from goal; largest single-step jump of the max-cube distance and its step
    fd_, jmp, tj, d0 = [], [], [], []
    for s in SETS:
        for ck in ckpts:
            for R in (1, 2):
                p = os.path.join(U, "{}_c3_b16_{}_R{}_{}.npz".format(ck, cfg, R, s))
                if not os.path.exists(p):
                    continue
                z = np.load(p); d = z["d"].astype(np.float64)
                for e in np.where(~z["success"].astype(bool))[0]:
                    dd = np.diff(d[e]); fd_.append(z["final_d"][e]); jmp.append(dd.max()); tj.append(dd.argmax()); d0.append(d[e, 0])
    fd_, jmp, tj, d0 = map(np.asarray, (fd_, jmp, tj, d0)); far = fd_ > 0.15
    res["ejection"] = dict(share_fail_far_gt15cm=float(far.mean()),
                           share_far_ending_beyond_initial_dist=float((fd_[far] > d0[far]).mean()),
                           far_max_step_jump_m_median=float(np.median(jmp[far])),
                           far_jump_step_quartiles=np.quantile(tj[far], [.25, .5, .75]).tolist(),
                           near_fail_final_d_median_m=float(np.median(fd_[~far])))
    json.dump(res, open(os.path.join(HERE, "results", out_name), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
