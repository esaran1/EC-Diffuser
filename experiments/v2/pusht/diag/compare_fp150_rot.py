"""gates_fp150_rot.json closed-loop comparison (CPU), written BEFORE either arm's closed-loop result existed.
PRIMARY (registered): full-pose success at step 150, treatment - control; per-arm Wilson 95% CIs and a 90% Newcombe
(hybrid score) CI of the difference, treating the arms as INDEPENDENT samples: both arms used scenario seed 9985 (same
sampled starts/goals) but GPU PhysX trajectories are not reproducible, so outcomes are not physically paired. A
scenario-matched (McNemar-style) view is reported as a descriptive cross-check only.
SECONDARY (labelled): registered ones from gates_fp150_rot.json (pos/yaw errors, rotation toward goal, yaw-error reduction
from position-close/yaw-wrong states, reached-then-lost, base-side goals, starts x < -0.10, failure mechanisms); NOT
pre-registered: productive rotational contact rate, stalled-contact share, translation precision diagnostics.
-> results/fp150_rot_closedloop_compare.json (per-scenario outcomes of both arms included)"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.dirname(HERE); sys.path[:0] = [HERE, PT]
import rotation_audit as ra  # noqa: E402
from goalfix_check import wilson  # noqa: E402
import fullpose_expert_r1 as r1  # noqa: E402

OUT = os.path.join(PT, "results", "fp150_rot_closedloop_compare.json")
Z90 = 1.6449


def wilson_z(k, n, z):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def newcombe(k1, n1, k0, n0, z=Z90):
    p1, p0 = k1 / n1, k0 / n0; l1, u1 = wilson_z(k1, n1, z); l0, u0 = wilson_z(k0, n0, z); d = p1 - p0
    return d, d - np.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)


def arm(D):
    X = ra.load(D); C = ra.closed_loop(X, D); T = X["T"]; ok = X["ok"]
    near, cn = X["near"], X["cn"]; cmdnear = near & (cn >= 0.005)
    prod_rot = cmdnear & X["rot"] & (np.sign(X["dyaw"]) == np.sign(X["need"]))
    base = np.array([r1.base_side_unreachable(g) for g in X["gp"]]); sx = X["po"][:, 0, 0] < -0.10
    rows = C.pop("failure_rows"); C["success_then_lost"].pop("rows")
    out = dict(n=X["N"], k=int(ok.sum()), success=float(ok.mean()), wilson95=wilson(int(ok.sum()), X["N"]),
               final_pos_err_cm_q=ra.q(100 * X["pe"][:, T]), final_yaw_err_q=ra.q(X["ye"][:, T]),
               within_2cm=float((X["pe"][:, T] <= 0.02).mean()), within_5cm=float((X["pe"][:, T] <= 0.05).mean()),
               yaw_within_0p3=float((X["ye"][:, T] <= 0.3).mean()),
               yaw_err_reduction_median=float(np.median(X["ye"][:, 0] - X["ye"][:, T])),
               rotation_toward_goal_frac=C["per_step_all_episodes"]["rotating_toward_goal_frac"],
               feasibility_from_pos_close_yaw_wrong=ra.feasibility_reference(X, X)["policy"],
               base_side_goals=dict(n=int(base.sum()), success=float(ok[base].mean())), other_goals=dict(n=int((~base).sum()), success=float(ok[~base].mean())),
               start_x_lt_m0p10=dict(n=int(sx.sum()), success=float(ok[sx].mean())),
               reached_then_lost=dict(n_ever=C["success_then_lost"]["n_ever"], n_lost=C["success_then_lost"]["n_lost"]),
               not_preregistered=dict(productive_rotational_contact_steps_per_episode=float(prod_rot.sum(1).mean()),
                                      productive_rotation_share_of_near_cmd_steps=float(prod_rot.sum() / max(cmdnear.sum(), 1)),
                                      stalled_near_cmd_share=C["per_step_all_episodes"]["frac_near_steps_with_cmd_ge_5mm_T_not_moving"],
                                      translation_without_rotation_failures=C["failures"]["trans_without_rot"],
                                      pos_ok_yaw_bad_failures=C["failures"]["pos_ok_yaw_bad"]),
               per_scenario_success=ok.astype(int).tolist(), per_scenario_seed=None)
    return out, ok


def main():
    A = {}; ok = {}
    for nm in ("ctl", "rot"):
        A[nm], ok[nm] = arm(os.path.join(PT, "data", f"fp150_rot_eval_{nm}_9985"))
        A[nm]["failure_mechanisms_registered_rules"] = json.load(open(os.path.join(PT, "results", f"fp150_rot_closedloop_{nm}.json")))["headline"]["failure_mechanisms"]
    d, lo, hi = newcombe(A["rot"]["k"], A["rot"]["n"], A["ctl"]["k"], A["ctl"]["n"])
    disc = dict(rot_only=int((ok["rot"] & ~ok["ctl"]).sum()), ctl_only=int((~ok["rot"] & ok["ctl"]).sum()), both=int((ok["rot"] & ok["ctl"]).sum()))
    R = dict(preregistration="experiments/v2/pusht/gates_fp150_rot.json", arms=A,
             primary=dict(diff_rot_minus_ctl=d, newcombe90=[lo, hi], independent_samples=True,
                          verdict=("supported (exploratory, single training seed)" if (d >= 0.05 and lo > 0) else "not supported"),
                          rule="supported only if diff >= 0.05 AND 90% CI lower > 0"),
             scenario_matched_descriptive=dict(**disc, note="same sampled scenarios, physically NOT paired (nondeterministic PhysX); descriptive only"))
    json.dump(R, open(OUT, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps({k: v for k, v in R.items() if k != "arms"}, indent=1))
    for nm in ("ctl", "rot"):
        print(nm, json.dumps({k: v for k, v in A[nm].items() if k not in ("per_scenario_success", "per_scenario_seed")}))


if __name__ == "__main__":
    main()
