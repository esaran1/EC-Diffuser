"""Diagnostics 4 + 5 (PI 2026-11-27), CPU only, from logged states.
4. Rotational supervision in the r2 demonstrations (fp150_r2_2000).
5. Closed-loop failure mechanism of the frozen policy (fp150_eval_final_9990), compared with the expert (expert_r2_val128).

Per-step quantities (t -> t+1): dxy = |T displacement|, dyaw = wrap(yaw_{t+1} - yaw_t), contact = EE within 1 cm of the T
footprint (ee_to_T), near = within 3 cm, cmd = commanded xy displacement (0.125 m / unit), need_t = wrap(goal_yaw - yaw_t),
torque proxy tau = z((EE - T centre) x cmd) / (|EE - T centre| |cmd|) in [-1, 1] (+ = counter-clockwise).
Step classes: moving = dxy > 1 mm or |dyaw| > 0.01; rotation-producing = |dyaw| > 0.02 and 0.05 m * |dyaw| > dxy
(arc length at a 5 cm lever exceeds the translation); translation-producing = moving and not rotation-producing.
-> results/diag_rotation_audit.json"""
import json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.dirname(HERE); sys.path.insert(0, PT)
from fullpose_metric import wrap_angle  # noqa: E402
from goalfix_check import ee_to_T  # noqa: E402
import fullpose_expert_r1 as r1  # noqa: E402
import fullpose_expert_r2 as r2  # noqa: E402

OUT = os.path.join(PT, "results", "diag_rotation_audit.json")
q = lambda v, p=(10, 50, 90): np.percentile(v, p).round(4).tolist() if np.size(v) else None  # noqa: E731


def load(D):
    b = pickle.load(open(os.path.join(PT, D, "panda_push_replay_buffer_dlp.pkl"), "rb")); d = np.load(os.path.join(PT, D, "fullpose_sidecar.npz"))
    A = b["actions"]; N, T = A.shape[:2]
    po, ee, gp = d["poses"][:, :, 0], d["ee"], d["goal_pose"][:, 0]
    dist = np.array([[ee_to_T(ee[i, t], po[i, t, 0], po[i, t, 1], po[i, t, 2]) for t in range(T + 1)] for i in range(N)])
    X = dict(N=N, T=T, A=A, po=po, ee=ee, gp=gp, dist=dist, ok=d["fp_success_t"][:, T].astype(bool), fs=d["fp_success_t"].astype(bool),
             phase=d["phase"] if "phase" in d.files else None)
    X["pe"] = np.linalg.norm(po[..., :2] - gp[:, None, :2], axis=-1); X["ye"] = np.abs(wrap_angle(po[..., 2] - gp[:, None, 2]))
    X["dxy"] = np.linalg.norm(np.diff(po[..., :2], axis=1), axis=-1); X["dyaw"] = wrap_angle(np.diff(po[..., 2], axis=1))
    X["need"] = wrap_angle(gp[:, None, 2] - po[:, :T, 2])
    cmd = A[..., :2] * 0.125; X["cn"] = np.linalg.norm(cmd, axis=-1)
    lev = ee[:, :T] - po[:, :T, :2]; ln = np.linalg.norm(lev, axis=-1)
    X["tau"] = (lev[..., 0] * cmd[..., 1] - lev[..., 1] * cmd[..., 0]) / np.maximum(ln * X["cn"], 1e-9)
    exe = ee[:, 1:] - ee[:, :-1]; X["exec"] = (exe * cmd).sum(-1) / np.maximum(X["cn"] ** 2, 1e-12)
    X["contact"] = dist[:, :T] < 0.01; X["near"] = dist[:, :T] < 0.03
    X["moving"] = (X["dxy"] > 0.001) | (np.abs(X["dyaw"]) > 0.01)
    X["rot"] = (np.abs(X["dyaw"]) > 0.02) & (0.05 * np.abs(X["dyaw"]) > X["dxy"]); X["trans"] = X["moving"] & ~X["rot"]
    return X


def demo_audit(X):
    N, T = X["N"], X["T"]; ok = X["ok"]; R = {}
    R["step_fractions"] = dict(moving=float(X["moving"].mean()), rotation_producing=float(X["rot"].mean()), translation_producing=float(X["trans"].mean()),
                               near_T_3cm=float(X["near"].mean()), contact_1cm=float(X["contact"].mean()))
    if X["phase"] is not None:
        P = {p: i for i, p in enumerate(r2.PHASES)}
        R["step_fractions"]["expert_phase"] = {p: round(float((X["phase"] == i).mean()), 4) for p, i in P.items()}
        R["step_fractions"]["done_phase_steps_with_cmd_lt_1mm"] = float((X["cn"][X["phase"] == P["DONE"]] < 0.001).mean())
    mv = X["moving"]
    R["per_moving_step"] = dict(abs_dyaw_rad_q10_50_90=q(np.abs(X["dyaw"][mv])), dxy_mm_q10_50_90=q(1e3 * X["dxy"][mv]),
                                rotation_share_of_moving=float(X["rot"][mv].mean()),
                                rotating_toward_goal_frac=float((np.sign(X["dyaw"][X["rot"]]) == np.sign(X["need"][X["rot"]])).mean()))
    # per episode
    req_yaw = X["ye"][:, 0]; req_xy = X["pe"][:, 0]
    tot_rot = np.abs(X["dyaw"]).sum(1); n_rot = X["rot"].sum(1); n_tr = X["trans"].sum(1)
    rot_dom = (req_yaw / 0.3) > (req_xy / 0.02)
    R["episodes"] = dict(n=N, rotation_dominated_by_requirement=int(rot_dom.sum()), translation_dominated_by_requirement=int((~rot_dom).sum()),
                         rotation_steps_gt_translation_steps=int((n_rot > n_tr).sum()),
                         rot_steps_per_episode_q=q(n_rot), trans_steps_per_episode_q=q(n_tr), total_abs_rotation_rad_q=q(tot_rot),
                         required_yaw_rad_q=q(req_yaw), required_xy_cm_q=q(100 * req_xy))
    # where are large rotations
    big = req_yaw > 2.0; gx = X["gp"][:, 0]; sx = X["po"][:, 0, 0]
    base = np.array([r1.base_side_unreachable(g) for g in X["gp"]])
    R["large_rotation_episodes_req_gt_2rad"] = dict(n=int(big.sum()), success=float(ok[big].mean()), frac_base_side_goal=float(base[big].mean()),
                                                    frac_base_side_goal_overall=float(base.mean()), goal_x_median=float(np.median(gx[big])),
                                                    start_x_median=float(np.median(sx[big])))
    R["success_by_req_yaw_and_goal_side"] = {f"{s}_{lo}-{hi}": dict(n=int(m.sum()), success=round(float(ok[m].mean()), 3) if m.any() else None)
                                             for s, bm in (("base_side", base), ("other", ~base))
                                             for lo, hi in ((0, 1), (1, 2), (2, 3.2)) for m in [bm & (req_yaw >= lo) & (req_yaw < hi)]}
    # hindsight episodes
    f = ~ok
    fin_rel = np.abs(wrap_angle(X["po"][f, T, 2] - X["po"][f, 0, 2]))
    R["hindsight_failed_episodes"] = dict(
        n=int(f.sum()), windows_share=float(f.mean()),
        rotation_steps_share_of_all_rotation_steps=float(X["rot"][f].sum() / X["rot"].sum()),
        final_yaw_err_to_true_goal_q=q(X["ye"][f, T]), final_pos_err_to_true_goal_cm_q=q(100 * X["pe"][f, T]),
        hindsight_goal_rotation_vs_start_rad_q=q(fin_rel),
        rotating_toward_TRUE_goal_frac=float((np.sign(X["dyaw"][f][X["rot"][f]]) == np.sign(X["need"][f][X["rot"][f]])).mean()),
        rotating_toward_HINDSIGHT_goal_frac=float((np.sign(X["dyaw"][f][X["rot"][f]]) ==
                                                   np.sign(wrap_angle(X["po"][f, T, 2][:, None] - X["po"][f, :T, 2])[X["rot"][f]])).mean()),
        hindsight_goal_image_has_arm_near_T_frac=float((X["dist"][f, T] < 0.06).mean()),
        note="hindsight goal = final OBSERVATION (arm in view, usually next to the T); true goals are captured with the arm parked out of view")
    # five-step windows (rows t..t+3 obs/actions, last row goal)
    win = np.stack([np.abs(wrap_angle(X["po"][:, t + 3, 2] - X["po"][:, t, 2])) for t in range(T - 3)], 1)
    winr = np.stack([X["rot"][:, t:t + 4].any(1) for t in range(T - 3)], 1)
    R["windows_H5"] = dict(abs_yaw_change_over_window_rad_q=q(win), frac_windows_yaw_change_gt_0p1=float((win > 0.1).mean()),
                           frac_windows_with_any_rotation_step=float(winr.mean()),
                           frac_windows_in_DONE=(float((X["phase"][:, :T - 3] == r2.PHASES.index("DONE")).mean()) if X["phase"] is not None else None))
    # are rotation actions distinguishable from translation actions (torque proxy)
    c = X["near"] & (X["cn"] >= 0.002)
    tr, ro = c & X["trans"], c & X["rot"]
    R["rotation_vs_translation_actions"] = dict(abs_tau_rotation_steps_q=q(np.abs(X["tau"][ro])), abs_tau_translation_steps_q=q(np.abs(X["tau"][tr])),
                                                tau_sign_matches_dyaw_on_rotation_steps=float((np.sign(X["tau"][ro]) == np.sign(X["dyaw"][ro])).mean()),
                                                auroc_abs_tau_rot_vs_trans=auroc(np.abs(X["tau"][ro]), np.abs(X["tau"][tr])))
    return R


def auroc(pos, neg):
    from scipy.stats import rankdata
    if len(pos) == 0 or len(neg) == 0:
        return None
    r = rankdata(np.concatenate([pos, neg])); return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def closed_loop(X, label):
    N, T = X["N"], X["T"]; ok = X["ok"]; R = dict(label=label, n=N, success=float(ok.mean()))
    near, cn = X["near"], X["cn"]
    cmdnear = near & (cn >= 0.005)
    stall = cmdnear & ~X["moving"]
    R["per_step_all_episodes"] = dict(frac_steps_near_T=float(near.mean()), frac_near_steps_with_cmd_ge_5mm_T_not_moving=float(stall.sum() / max(cmdnear.sum(), 1)),
                                      rotation_producing=float(X["rot"].mean()), translation_producing=float(X["trans"].mean()),
                                      rotation_share_of_moving=float(X["rot"][X["moving"]].mean()),
                                      rotating_toward_goal_frac=float((np.sign(X["dyaw"][X["rot"]]) == np.sign(X["need"][X["rot"]])).mean()),
                                      exec_ratio_near_cmd_ge_5mm_q=q(X["exec"][cmdnear]))
    # per failed episode, last 50 steps
    rows = []
    for i in np.where(~ok)[0]:
        w = slice(T - 50, T)
        pe0, pe1, ye0, ye1 = X["pe"][i, 0], X["pe"][i, T], X["ye"][i, 0], X["ye"][i, T]
        cw = cmdnear[i, w]; rot = X["rot"][i, w]; need = X["need"][i, w]; dy = X["dyaw"][i, w]
        rows.append(dict(ep=int(i), pe0=pe0, pe1=pe1, ye0=ye0, ye1=ye1,
                         trans_without_rot=bool(pe1 < 0.5 * pe0 and ye1 > 0.8 * ye0 and ye1 > 0.3),
                         pos_ok_yaw_bad=bool(pe1 <= 0.02 and ye1 > 0.3),
                         frac_last50_near=float(near[i, w].mean()), frac_last50_far=float((X["dist"][i, w] > 0.03).mean()),
                         frac_last50_stall=float(stall[i, w].sum() / max(cw.sum(), 1)) if cw.any() else None,
                         rot_steps_last50=int(rot.sum()), rot_wrong_dir_frac=float((np.sign(dy[rot]) != np.sign(need[rot])).mean()) if rot.any() else None,
                         rot_attempt_no_effect=int((cw & (np.abs(X["tau"][i, w]) > 0.5) & (np.abs(dy) < 0.005) & (X["dxy"][i, w] < 0.001)).sum()),
                         tau_sign_correct_frac=float((np.sign(X["tau"][i, w][cw]) == np.sign(need[cw])).mean()) if cw.any() else None,
                         abs_tau_median=float(np.median(np.abs(X["tau"][i, w][cw]))) if cw.any() else None,
                         cmd_mm_median_last50=float(1e3 * np.median(cn[i, w])), exec_median_near=float(np.median(X["exec"][i, w][cw])) if cw.any() else None,
                         T_x_end=float(X["po"][i, T, 0]), ee_x_frac_lt_m0p18=float((X["ee"][i, w, 0] < -0.18).mean()),
                         ever_success=bool(X["fs"][i, 1:].any())))
    R["failures"] = dict(n=len(rows))
    for k in ("trans_without_rot", "pos_ok_yaw_bad", "ever_success"):
        R["failures"][k] = int(sum(r[k] for r in rows))
    for k in ("frac_last50_near", "frac_last50_far", "frac_last50_stall", "rot_steps_last50", "rot_wrong_dir_frac", "rot_attempt_no_effect",
              "tau_sign_correct_frac", "abs_tau_median", "cmd_mm_median_last50", "exec_median_near"):
        v = [r[k] for r in rows if r[k] is not None]; R["failures"][k + "_q"] = q(v)
    R["failure_rows"] = rows
    # success then lost
    ever = X["fs"][:, 1:].any(1); lost = ever & ~ok
    lr = []
    for i in np.where(lost)[0]:
        f = X["fs"][i]; t1 = int(np.argmax(f[1:]) + 1)
        tl = int(t1 + np.argmax(~f[t1:]))   # first step after t1 where success is false
        after = slice(t1, min(tl + 1, T))
        lr.append(dict(ep=int(i), first_success=t1, lost_at=tl, steps_held=tl - t1, cmd_mm_median_while_held=float(1e3 * np.median(cn[i, after])),
                       ee_dist_T_at_loss_cm=float(100 * X["dist"][i, tl]), pos_err_at_end_cm=float(100 * X["pe"][i, T]), yaw_err_at_end=float(X["ye"][i, T]),
                       pushed_out=bool(X["dist"][i, max(tl - 1, 0)] < 0.01), re_succeeded_later=bool(f[tl:].any())))
    R["success_then_lost"] = dict(n_ever=int(ever.sum()), n_lost=int(lost.sum()), rows=lr,
                                  first_success_q=q([r["first_success"] for r in lr]), steps_held_q=q([r["steps_held"] for r in lr]),
                                  cmd_mm_while_held_q=q([r["cmd_mm_median_while_held"] for r in lr]),
                                  ee_in_contact_at_loss=int(sum(r["pushed_out"] for r in lr)))
    held = ok & ever
    R["successful_episodes_cmd_mm_after_first_success_q"] = q([1e3 * np.median(cn[i, int(np.argmax(X["fs"][i, 1:]) + 1):]) for i in np.where(held)[0]])
    return R


def feasibility_reference(E, P):
    """Expert's ability to rotate from 'position close, yaw wrong' states (pe < 3 cm, ye > 0.5, not near base):
    yaw-error reduction over the next 20 steps, vs the policy's in the same state class."""
    out = {}
    for nm, X in (("expert", E), ("policy", P)):
        red, red_base = [], []
        for i in range(X["N"]):
            for t in range(0, X["T"] - 20, 10):
                if X["pe"][i, t] < 0.03 and X["ye"][i, t] > 0.5:
                    (red_base if X["po"][i, t, 0] < -0.10 else red).append(X["ye"][i, t] - X["ye"][i, t + 20])
        out[nm] = dict(n_states=len(red), yaw_err_reduction_20_steps_q=q(red), frac_reduced_gt_0p3=float(np.mean(np.array(red) > 0.3)) if red else None,
                       n_states_near_base=len(red_base), near_base_reduction_q=q(red_base))
    return out


def main():
    D = load("data/fp150_r2_2000"); V = load("data/expert_r2_val128"); P = load("data/fp150_eval_final_9990")
    R = dict(note=__doc__.split("\n")[0], demo_audit=demo_audit(D), closed_loop_policy=closed_loop(P, "policy state_final seed 9990"),
             closed_loop_expert_val=closed_loop(V, "expert r2 seed 9870"), rotation_feasibility_reference=feasibility_reference(V, P),
             rotation_feasibility_reference_dataset_expert=feasibility_reference(D, P)["expert"])
    json.dump(R, open(OUT, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else (bool(o) if isinstance(o, np.bool_) else float(o)))
    S = {k: v for k, v in R.items() if k != "note"}
    for k in ("closed_loop_policy", "closed_loop_expert_val"):
        S[k] = {kk: vv for kk, vv in S[k].items() if kk not in ("failure_rows",)}
        S[k]["success_then_lost"] = {kk: vv for kk, vv in S[k]["success_then_lost"].items() if kk != "rows"}
    print(json.dumps(S, indent=1, default=str))


if __name__ == "__main__":
    main()
