"""Uncertainty audit of the corr3 vs ctl10k closed-loop results (CPU; existing unit traces only, no rollouts).
The same 480 nominal scenarios (sets E0, E1s..E4s x 96) were evaluated for every training seed (42/43/44) and, for 3 cubes, in two
evaluation replicates (R1, R2). The recorded pooled CIs (results/cl_corr3_vs_ctl_pooled3.json) treat all 2880 (c3) / 1440 (c4)
paired episodes as independent. Here:
  naive      : episode bootstrap over all pairs (reproduces the recorded treatment of independence)
  scenario   : cluster bootstrap over the 480 scenarios (all seeds and replicates of a scenario resampled together)
  two-way    : seeds resampled with replacement (3) x scenarios resampled (accounts for training-seed variability; with 3 seeds this
               is crude and is reported as such)
Metrics: success and off-table-episode rate differences (corr3 - ctl10k), percentage points, 90% percentile intervals, 4000 resamples.
-> results/corr3_cluster_ci.json"""
import json, os, sys
import numpy as np
V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("SUB_UNITS", os.path.join(V2, "../submission/results/units_v3")); U = os.environ["SUB_UNITS"]
SETS = ("E0", "E1s", "E2s", "E3s", "E4s")
PAIRS = {"42": ("corr3_10k", "ctl10k"), "43": ("corr3_10k_s43", "ctl10k_s43"), "44": ("corr3_10k_s44", "ctl10k_s44")}


def arr(ck, ne, R):
    s, o = [], []
    for st in SETS:
        z = np.load(os.path.join(U, f"{ck}_c{ne}_b16_euler4_fp16_R{R}_{st}.npz")); fx = z["final_xy"]
        s.append(z["success"].astype(float)); o.append(((np.abs(fx[..., 0]) > 0.25) | (np.abs(fx[..., 1]) > 0.30)).any(1).astype(float))
    return np.concatenate(s), np.concatenate(o)


def main():
    rs = np.random.RandomState(0); R = {}
    for ne, Rs in ((3, ("1", "2")), (4, ("1",))):
        D = {}   # D[metric] -> array [seed, rep, scenario] of A - B
        for m in ("success", "offtable"):
            D[m] = np.stack([np.stack([arr(a, ne, r)[0 if m == "success" else 1] - arr(b, ne, r)[0 if m == "success" else 1] for r in Rs])
                             for a, b in PAIRS.values()])
        nS = D["success"].shape[-1]; out = dict(n_scenarios=int(nS), n_seeds=3, n_reps=len(Rs), n_pairs=int(D["success"].size))
        for m, X in D.items():
            est = 100 * X.mean()
            flat = X.reshape(-1)
            naive = [100 * flat[rs.randint(0, flat.size, flat.size)].mean() for _ in range(4000)]
            sc = [100 * X[:, :, rs.randint(0, nS, nS)].mean() for _ in range(4000)]
            tw = [100 * X[rs.randint(0, 3, 3)][:, :, rs.randint(0, nS, nS)].mean() for _ in range(4000)]
            per_seed = [round(float(100 * X[k].mean()), 2) for k in range(3)]
            # within-scenario agreement between replicates / seeds: intraclass structure
            sc_mean = X.mean((0, 1)); icc_like = float(np.var(sc_mean) / max(np.var(flat), 1e-12))
            out[m] = dict(estimate_pp=round(float(est), 3), per_seed_pp=per_seed,
                          naive_episode_90=[round(float(np.percentile(naive, 5)), 2), round(float(np.percentile(naive, 95)), 2)],
                          scenario_cluster_90=[round(float(np.percentile(sc, 5)), 2), round(float(np.percentile(sc, 95)), 2)],
                          two_way_seed_x_scenario_90=[round(float(np.percentile(tw, 5)), 2), round(float(np.percentile(tw, 95)), 2)],
                          scenario_cluster_frac_le_0=round(float(np.mean(np.array(sc) <= 0)), 4),
                          variance_share_between_scenarios=round(icc_like, 3))
            # base rates
        R[f"c{ne}"] = out
        for a, b in PAIRS.values():
            pass
    # base rates per arm
    for ne, Rs in ((3, ("1", "2")), (4, ("1",))):
        rates = {}
        for arm, idx in (("corr3", 0), ("ctl10k", 1)):
            s = np.mean([arr(p[idx], ne, r)[0].mean() for p in PAIRS.values() for r in Rs]); o = np.mean([arr(p[idx], ne, r)[1].mean() for p in PAIRS.values() for r in Rs])
            rates[arm] = dict(success=round(float(s), 4), offtable_episode=round(float(o), 4))
        R[f"c{ne}"]["rates"] = rates
    R["note"] = __doc__.split("\n")[0]
    json.dump(R, open(os.path.join(V2, "results", "corr3_cluster_ci.json"), "w"), indent=1); print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
