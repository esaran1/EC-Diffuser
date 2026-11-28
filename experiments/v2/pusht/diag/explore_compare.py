"""EXPLORATORY closed-loop comparison of the fp150_rot arms (plan_fp150_rot_explore.json), CPU. Written before the rollouts.
Usage: explore_compare.py --ctl data/fp150_rot_explore_ctl_9975 --rot data/fp150_rot_explore_rot_9975 --out results/fp150_rot_explore_9975.json"""
import argparse, json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.dirname(HERE); sys.path[:0] = [HERE, PT]
import rotation_audit as ra  # noqa: E402
from compare_fp150_rot import newcombe  # noqa: E402
from goalfix_check import wilson  # noqa: E402
import fullpose_expert_r1 as r1  # noqa: E402
from fullpose_metric import wrap_angle  # noqa: E402
import fp150_policy_analysis as fa  # noqa: E402


def episode_metrics(D):
    X = ra.load(os.path.join(PT, D)); T = X["T"]; ok = X["ok"]; fs = X["fs"]; N = X["N"]
    ever = fs[:, 1:].any(1)
    near, cn = X["near"], X["cn"]; cmdnear = near & (cn >= 0.005)
    rot_goal = X["rot"] & (np.sign(X["dyaw"]) == np.sign(X["need"]))
    prod = (cmdnear & rot_goal).sum(1)
    ye0, ye1 = X["ye"][:, 0], X["ye"][:, T]
    # after first full pose
    post_cmd, post_disp, post_yaw = np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan)
    for i in np.where(ever)[0]:
        t1 = int(np.argmax(fs[i, 1:]) + 1)
        post_cmd[i] = 1e3 * np.median(cn[i, t1:]) if t1 < T else 0.0
        post_disp[i] = 100 * np.linalg.norm(X["po"][i, T, :2] - X["po"][i, t1, :2]); post_yaw[i] = abs(wrap_angle(X["po"][i, T, 2] - X["po"][i, t1, 2]))
    d = np.load(os.path.join(PT, D, "fullpose_sidecar.npz")); tilt_ep = (d["tilt"][..., 0] > 0.1).any(1)
    base = np.array([r1.base_side_unreachable(g) for g in X["gp"]])
    return dict(X=X, ok=ok, ever=ever, lost=ever & ~ok, rot_steps=X["rot"].sum(1), rot_goal_steps=rot_goal.sum(1), prod=prod,
                yaw_red=ye0 - ye1, yaw_half=ye1 < 0.5 * ye0, pe=X["pe"][:, T], ye=ye1, w2=X["pe"][:, T] <= 0.02, w5=X["pe"][:, T] <= 0.05,
                post_cmd=post_cmd, post_disp=post_disp, post_yaw=post_yaw, tilt=tilt_ep, base=base, ye0=ye0, seed=d["seed"])


def boot_diff(fn, A, B, n=2000, rs=np.random.RandomState(0)):
    na, nb = len(A["ok"]), len(B["ok"]); v = []
    for _ in range(n):
        ia, ib = rs.randint(0, na, na), rs.randint(0, nb, nb); v.append(fn(A, ia) - fn(B, ib))
    return [float(np.percentile(v, 5)), float(np.percentile(v, 95))]


def prop(A, B, key, mask_a=None, mask_b=None):
    a = A[key] if mask_a is None else A[key][mask_a]; b = B[key] if mask_b is None else B[key][mask_b]
    d, lo, hi = newcombe(int(a.sum()), len(a), int(b.sum()), len(b))
    return dict(rot=float(a.mean()), rot_k=int(a.sum()), rot_n=len(a), rot_wilson95=wilson(int(a.sum()), len(a)),
                ctl=float(b.mean()), ctl_k=int(b.sum()), ctl_n=len(b), ctl_wilson95=wilson(int(b.sum()), len(b)), diff=d, newcombe90=[lo, hi])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ctl", required=True); ap.add_argument("--rot", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); C, R = episode_metrics(a.ctl), episode_metrics(a.rot)
    top = lambda E: E["ye0"] >= np.percentile(np.concatenate([C["ye0"], R["ye0"]]), 200 / 3)  # noqa: E731
    out = dict(label="EXPLORATORY (plan_fp150_rot_explore.json); gates_fp150_rot.json failed offline gate O3 and remains failed", seed=9975)
    out["final_fullpose_success"] = prop(R, C, "ok")
    out["ever_fullpose"] = prop(R, C, "ever")
    out["achieved_then_lost"] = dict(rot=int(R["lost"].sum()), rot_of_ever=int(R["ever"].sum()), ctl=int(C["lost"].sum()), ctl_of_ever=int(C["ever"].sum()),
                                     lost_given_ever=prop(R, C, "lost", R["ever"], C["ever"]))
    for k, nm in (("pe", "final_pos_err_m"), ("ye", "final_yaw_err_rad"), ("yaw_red", "yaw_err_reduction_rad")):
        out[nm] = dict(rot_median=float(np.median(R[k])), ctl_median=float(np.median(C[k])),
                       diff_median_boot90=boot_diff(lambda E, i: np.median(E[k][i]), R, C))
    rtg = lambda E, i: E["rot_goal_steps"][i].sum() / max(E["rot_steps"][i].sum(), 1)  # noqa: E731
    out["R1_rotation_toward_goal"] = dict(rot=rtg(R, np.arange(len(R["ok"]))), ctl=rtg(C, np.arange(len(C["ok"]))),
                                          rot_steps_per_ep=[float(R["rot_steps"].mean()), float(C["rot_steps"].mean())])
    out["R1_rotation_toward_goal"]["diff"] = out["R1_rotation_toward_goal"]["rot"] - out["R1_rotation_toward_goal"]["ctl"]
    out["R1_rotation_toward_goal"]["episode_boot90"] = boot_diff(rtg, R, C)
    out["R2_episodes_yaw_err_reduced_gt_50pct"] = prop(R, C, "yaw_half")
    out["productive_rotational_contact_steps_per_ep"] = dict(rot=float(R["prod"].mean()), ctl=float(C["prod"].mean()), diff_boot90=boot_diff(lambda E, i: E["prod"][i].mean(), R, C))
    out["feasibility_pos_close_yaw_wrong"] = dict(rot=ra.feasibility_reference(R["X"], R["X"])["policy"], ctl=ra.feasibility_reference(C["X"], C["X"])["policy"])
    out["translation"] = dict(within_2cm=prop(R, C, "w2"), within_5cm=prop(R, C, "w5"))
    out["base_side_goals_success"] = prop(R, C, "ok", R["base"], C["base"])
    out["top_required_yaw_tertile_success"] = prop(R, C, "ok", top(R), top(C))
    out["tilt_episodes"] = prop(R, C, "tilt")
    for k, nm in (("post_cmd", "post_success_cmd_mm_median"), ("post_disp", "post_success_T_displacement_cm"), ("post_yaw", "post_success_yaw_drift_rad")):
        out[nm] = dict(rot_median=float(np.nanmedian(R[k])), ctl_median=float(np.nanmedian(C[k])), rot_n=int(np.isfinite(R[k]).sum()), ctl_n=int(np.isfinite(C[k]).sum()))
    # registered failure rules (gates_fp150_baseline.json) per arm
    for nm, D in (("rot", a.rot), ("ctl", a.ctl)):
        out.setdefault("failure_mechanisms", {})[nm] = fa.policy_mechanisms(os.path.join(PT, D))["failure_mechanisms"]
    if len(R["ok"]) == len(C["ok"]):
        out["scenario_matched_descriptive"] = dict(rot_only=int((R["ok"] & ~C["ok"]).sum()), ctl_only=int((~R["ok"] & C["ok"]).sum()),
                                                   note="same nominal scenarios; trajectories not physically paired")
    r1_ok = out["R1_rotation_toward_goal"]["diff"] >= 0.10 and out["R1_rotation_toward_goal"]["episode_boot90"][0] > 0
    r2_ok = out["R2_episodes_yaw_err_reduced_gt_50pct"]["diff"] >= 0.05 and out["R2_episodes_yaw_err_reduced_gt_50pct"]["newcombe90"][0] > 0
    out["decision"] = dict(R1=bool(r1_ok), R2=bool(r2_ok), balanced_arm_justified=bool(r1_ok and r2_ok))
    out["per_episode"] = {nm: dict(success=E["ok"].astype(int).tolist(), ever=E["ever"].astype(int).tolist(), batch_seed=E["seed"].tolist(),
                                   final_pos_err=E["pe"].round(4).tolist(), final_yaw_err=E["ye"].round(4).tolist()) for nm, E in (("rot", R), ("ctl", C))}
    json.dump(out, open(os.path.join(PT, a.out), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps({k: v for k, v in out.items() if k != "per_episode"}, indent=1, default=str))


if __name__ == "__main__":
    main()
