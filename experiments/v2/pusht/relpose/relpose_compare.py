"""Closed-loop comparison for gates_fp150_relpose.json (CPU), written before any rollout of either arm.
Primary: final full-pose success at 150, treatment - control, Newcombe 90% CI treating the arms as INDEPENDENT samples (same
nominal scenarios, seed 9965; GPU PhysX trajectories are not paired); claim 'supported (single training seed)' only if
diff >= 0.05 and the 90% lower bound > 0. Secondary (reported): ever-achieved, achieved-then-lost, final position / yaw errors,
rotations toward the goal, productive rotational contact, CONTACT-SIDE SELECTION (near-T commanded steps with |need| > 0.4: sign of
the commanded torque about the T centre equals sign(need)), yaw-progress (episodes halving yaw error), top required-yaw tertile,
base-side goals, translation (within 2 / 5 cm), stalled-contact failures (registered rules), tilt, inference latency.
Usage: relpose_compare.py -> results/fp150_relpose_closedloop.json (per-episode results of both arms included)"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.dirname(HERE); sys.path[:0] = [os.path.join(PT, "diag"), PT]
import explore_compare as ec  # noqa: E402
import fp150_policy_analysis as fa  # noqa: E402


def side(E):
    X = E["X"]; m = X["near"] & (X["cn"] >= 0.005) & (np.abs(X["need"]) > 0.4)
    ok = (np.sign(X["tau"]) == np.sign(X["need"])) & m
    return ok.sum(1), m.sum(1)


def main():
    C = ec.episode_metrics("data/fp150_relpose_eval_rpctl_9965"); T = ec.episode_metrics("data/fp150_relpose_eval_rpaux_9965")
    out = dict(preregistration="experiments/v2/pusht/gates_fp150_relpose.json", seed=9965, comparison="treatment (aux 0.1) vs matched control (aux 0.0); never vs the 500k baseline")
    p = ec.prop(T, C, "ok"); out["primary_final_fullpose_success"] = p
    out["primary_verdict"] = "supported (single training seed)" if (p["diff"] >= 0.05 and p["newcombe90"][0] > 0) else "not supported"
    out["ever_fullpose"] = ec.prop(T, C, "ever")
    out["achieved_then_lost"] = dict(treatment=[int(T["lost"].sum()), int(T["ever"].sum())], control=[int(C["lost"].sum()), int(C["ever"].sum())],
                                     lost_given_ever=ec.prop(T, C, "lost", T["ever"], C["ever"]))
    for k, nm in (("pe", "final_pos_err_m"), ("ye", "final_yaw_err_rad"), ("yaw_red", "yaw_err_reduction_rad")):
        out[nm] = dict(treatment_median=float(np.median(T[k])), control_median=float(np.median(C[k])), diff_median_boot90=ec.boot_diff(lambda E, i: np.median(E[k][i]), T, C))
    rtg = lambda E, i: E["rot_goal_steps"][i].sum() / max(E["rot_steps"][i].sum(), 1)  # noqa: E731
    out["rotation_toward_goal"] = dict(treatment=rtg(T, np.arange(len(T["ok"]))), control=rtg(C, np.arange(len(C["ok"]))), diff_boot90=ec.boot_diff(rtg, T, C))
    for E in (T, C):
        E["side_ok"], E["side_n"] = side(E)
    sf = lambda E, i: E["side_ok"][i].sum() / max(E["side_n"][i].sum(), 1)  # noqa: E731
    out["contact_side_selection_correct"] = dict(treatment=sf(T, np.arange(len(T["ok"]))), control=sf(C, np.arange(len(C["ok"]))), diff_boot90=ec.boot_diff(sf, T, C),
                                                 n_steps=[int(T["side_n"].sum()), int(C["side_n"].sum())])
    out["productive_rotational_contact_steps_per_ep"] = dict(treatment=float(T["prod"].mean()), control=float(C["prod"].mean()), diff_boot90=ec.boot_diff(lambda E, i: E["prod"][i].mean(), T, C))
    out["episodes_yaw_err_halved"] = ec.prop(T, C, "yaw_half")
    top = lambda E: E["ye0"] >= np.percentile(np.concatenate([C["ye0"], T["ye0"]]), 200 / 3)  # noqa: E731
    out["top_required_yaw_tertile_success"] = ec.prop(T, C, "ok", top(T), top(C))
    out["base_side_goals_success"] = ec.prop(T, C, "ok", T["base"], C["base"])
    out["translation"] = dict(within_2cm=ec.prop(T, C, "w2"), within_5cm=ec.prop(T, C, "w5"))
    out["tilt_episodes"] = ec.prop(T, C, "tilt")
    out["failure_mechanisms_registered_rules"] = {nm: fa.policy_mechanisms(os.path.join(PT, D))["failure_mechanisms"]
                                                  for nm, D in (("treatment", "data/fp150_relpose_eval_rpaux_9965"), ("control", "data/fp150_relpose_eval_rpctl_9965"))}
    out["post_success"] = {k: dict(treatment=float(np.nanmedian(T[k])), control=float(np.nanmedian(C[k]))) for k in ("post_cmd", "post_disp", "post_yaw")}
    out["latency_ms"] = {nm: json.load(open(os.path.join(PT, D, "summary.json")))["policy_latency_ms"]
                         for nm, D in (("treatment", "data/fp150_relpose_eval_rpaux_9965"), ("control", "data/fp150_relpose_eval_rpctl_9965"))}
    out["per_episode"] = {nm: dict(success=E["ok"].astype(int).tolist(), ever=E["ever"].astype(int).tolist(), batch_seed=E["seed"].tolist(),
                                   final_pos_err=E["pe"].round(4).tolist(), final_yaw_err=E["ye"].round(4).tolist()) for nm, E in (("treatment", T), ("control", C))}
    json.dump(out, open(os.path.join(PT, "results", "fp150_relpose_closedloop.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps({k: v for k, v in out.items() if k != "per_episode"}, indent=1, default=str))


if __name__ == "__main__":
    main()
