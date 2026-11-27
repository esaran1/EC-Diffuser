"""CPU analysis of the r2 validation run (gates_expert_r2.json) vs r1 (seed 9800) and the original expert (seed 9700).
-> results/expert_r2_validation.json"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import expert_r1_check as c  # noqa: E402
import fullpose_expert as fe  # noqa: E402
import fullpose_expert_r1 as r1  # noqa: E402
import fullpose_expert_r2 as r2  # noqa: E402

OUT = os.path.join(HERE, "results", "expert_r2_validation.json")
RUNS = {"r2_9870": ("data/expert_r2_val128", r2.PHASES), "r1_9800": ("data/expert_r1_val128", r1.PHASES),
        "original_9700": ("data/goalfix2_gate128_fp150", fe.PHASES)}


def difficult(D):
    d = np.load(os.path.join(HERE, D, "fullpose_sidecar.npz")); s = json.load(open(os.path.join(HERE, D, "summary.json")))
    g = d["goal_pose"][:, 0]; st = d["poses"][:, 0, 0]; ok = d["fp_success_t"][:, -1]
    base = np.array([r1.base_side_unreachable(x) for x in g]); sx = st[:, 0] < -0.10
    return dict(base_side_goals=dict(n=int(base.sum()), success=float(ok[base].mean()), wilson95=c.wilson(int(ok[base].sum()), int(base.sum()))),
                other_goals=dict(n=int((~base).sum()), success=float(ok[~base].mean())),
                start_x_lt_m0p10=dict(n=int(sx.sum()), success=float(ok[sx].mean()), wilson95=c.wilson(int(ok[sx].sum()), int(sx.sum()))),
                expert_act_ms_mean=s.get("expert_act_ms_mean"), wall_s_chunks=s.get("wall_s_chunks"))


def main():
    V = dict(preregistration="experiments/v2/pusht/gates_expert_r2.json", runs={})
    for k, (D, ph) in RUNS.items():
        o = c.analyse(os.path.join(HERE, D), ph); o["difficult"] = difficult(D); V["runs"][k] = o
    r = V["runs"]["r2_9870"]
    V["gate"] = dict(rule=">= 0.80 full-pose success at step 150 and clamp_events == 0", value=r["success_150"], wilson95=r["wilson95_150"],
                     success_100=r["success_100"], wilson95_100=r["wilson95_100"], clamp_events=r["clamp_events"],
                     result="PASS" if r["gate_pass"] else "FAIL")
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for k in ("notes", "gpu_h", "diagnosis"):
        if k in old:
            V[k] = old[k]
    json.dump(V, open(OUT, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    for k in ("success_150", "wilson95_150", "success_100", "failure_mechanisms", "overshoot_push_steps", "episodes_with_tilt", "ineffective_commands", "difficult"):
        print(k, {n: V["runs"][n].get(k) for n in V["runs"]})
    print("GATE", V["gate"])


if __name__ == "__main__":
    main()
