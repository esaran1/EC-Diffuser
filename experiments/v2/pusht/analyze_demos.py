"""CPU-only audit of the PushT demo datasets for a full-pose (x, y, yaw) benchmark.
Merges its results into experiments/v2/pusht/audit.json under "demo_statistics" (other keys kept).
Run: CUDA_VISIBLE_DEVICES="" python experiments/v2/pusht/analyze_demos.py"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fullpose_metric as fm  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DATA = os.path.join(REPO, "ecdiffuser-data", "push_t")
POS_GRID = [0.01, 0.02, 0.03, float(np.sqrt(2) * 0.035)]  # last = wrapper default dist_threshold
YAW_GRID = [0.1, 0.2, 0.3, 0.5]


def q(x, ps=(5, 25, 50, 75, 95)):
    x = np.asarray(x, np.float64).ravel()
    return {"n": int(x.size), "mean": round(float(x.mean()), 4), **{f"p{p}": round(float(np.percentile(x, p)), 4) for p in ps}} if x.size else {"n": 0}


def legacy_reward(a, g):  # isaac_env_wrappers.compute_reward, push_t branch, reward_scale 2.0
    a, g = a / np.pi, g / np.pi
    d = np.minimum(np.minimum(np.abs(a - g), np.abs(a - (g + 2))), np.abs((a + 2) - g))
    return -2.0 * d.mean(-1)


def _chamfer(A, B):  # A [P, 2], B [M, P, 2] -> [M]
    D = ((A[None, :, None, :] - B[:, None, :, :]) ** 2).sum(-1)
    return D.min(2).mean(1) + D.min(1).mean(1)


def dlp_yaw_probe(d, rng, n_train=3200, n_test=400):
    """Does the DLP goal encoding carry T yaw?  1-NN under per-half (2 x 20 particles) Chamfer
    distance on particle pixel (x, y) between goal-particle sets of held-out vs training
    episodes; report the NN's goal-yaw / goal-position error.  Chance for yaw: mean pi/2,
    P(err<0.3) = 0.3/pi.  Control: nearest training goal by TRUE position only.
    (A ridge/random-Fourier-feature probe on a soft particle histogram was also tried and was
    at chance: it is a weak probe, not evidence of absence.)"""
    g0, sg = d["goals"][:, 0], d["state_goals"][:, 0, 1]
    perm = rng.permutation(len(g0))
    tr, te = perm[:n_train], perm[n_train:n_train + n_test]
    Xtr, ytr, Xte, yte = g0[tr, :, :2], sg[tr], g0[te, :, :2], sg[te]
    pe, ye, yc = [], [], []
    for i in range(len(te)):
        c = _chamfer(Xte[i, :20], Xtr[:, :20]) + _chamfer(Xte[i, 20:], Xtr[:, 20:])
        j = int(np.argmin(c))
        pe.append(fm.position_error(ytr[j, :2], yte[i, :2]))
        ye.append(fm.yaw_error(ytr[j, 2], yte[i, 2]))
        k = int(np.argmin(fm.position_error(ytr[:, :2], yte[i, :2])))
        yc.append(fm.yaw_error(ytr[k, 2], yte[i, 2]))
    pe, ye, yc = map(np.asarray, (pe, ye, yc))
    return {"method": "1-NN Chamfer on DLP goal particle xy, 1T, train/test episodes disjoint",
            "n_train": n_train, "n_test": int(len(te)),
            "nn_goal_pos_err_m_median": round(float(np.median(pe)), 4),
            "nn_goal_yaw_err_rad_median": round(float(np.median(ye)), 4), "nn_goal_yaw_err_rad_mean": round(float(ye.mean()), 4),
            "nn_frac_yaw_err_lt_0.3": round(float((ye < 0.3).mean()), 4),
            "control_nearest_true_position_yaw_err_rad_median": round(float(np.median(yc)), 4),
            "control_frac_lt_0.3": round(float((yc < 0.3).mean()), 4),
            "chance_frac_lt_0.3": round(0.3 / np.pi, 4), "chance_mean_rad": round(np.pi / 2, 4)}


def analyze(tag, rng):
    n_obj = int(tag[0])
    d = pickle.load(open(os.path.join(DATA, tag, "panda_push_replay_buffer_dlp.pkl"), "rb"))
    so, sg, r = d["state_observations"], d["state_goals"], d["rewards"][..., 0]
    N, T = so.shape[:2]
    out = {"path": f"ecdiffuser-data/push_t/{tag}/panda_push_replay_buffer_dlp.pkl",
           "keys": {k: [list(v.shape), str(v.dtype)] for k, v in d.items()},
           "n_episodes": int(N), "horizon": int(T)}
    # --- semantic checks of the state feature
    out["goal_constant_over_time"] = bool(np.abs(sg - sg[:, :1]).max() == 0)
    rr = legacy_reward(so[:, 1:, 1:, 2], sg[:, 1:, 1:, 2])
    out["reward_reproduced_from_state_aa_z"] = {"rewards[t]_vs_formula(state_obs[t+1])_max_abs_err": float(np.abs(rr - r[:, :-1]).max())}
    leg_ok, _ = fm.legacy_ori_only_success(so[:, -1, 1:, 2], sg[:, -1, 1:, 2])
    out["legacy_success_reproduced"] = {
        "info_goal_success_frac_mean": round(float(d["info_goal_success_frac"].mean()), 4),
        "info_goals_reached_mean": round(float(d["info_goals_reached"].mean()), 4),
        "agreement_legacy_ori_only_at_last_stored_state": round(float((leg_ok.mean(-1) == d["info_goal_success_frac"]).mean()), 4)}
    # --- clamp censoring
    yaw_all, val_all = fm.yaw_from_state_aa_z(so[:, :, 1:, 2])
    gyaw, gval = fm.yaw_from_state_aa_z(sg[:, 0, 1:, 2])
    out["clamped_yaw_fraction"] = {"all_T_steps": round(float(1 - val_all.mean()), 4),
                                   "final_step_T": round(float(1 - val_all[:, -1].mean()), 4),
                                   "goal_T": round(float(1 - gval.mean()), 4),
                                   "episodes_with_any_clamped_final_or_goal_T": round(float((~(val_all[:, -1] & gval)).any(-1).mean()), 4)}
    # --- error statistics (valid-yaw objects only for yaw stats)
    xy0, xyf, gxy = so[:, 0, 1:, :2], so[:, -1, 1:, :2], sg[:, 0, 1:, :2]
    y0, yf = yaw_all[:, 0], yaw_all[:, -1]
    v0, vf = val_all[:, 0] & gval, val_all[:, -1] & gval
    pe0, pef = fm.position_error(xy0, gxy), fm.position_error(xyf, gxy)
    ye0, yef = fm.yaw_error(y0, gyaw), fm.yaw_error(yf, gyaw)
    moved = fm.position_error(xyf, xy0)
    rot = fm.yaw_error(yf, y0)
    out["goal_vs_initial"] = {"yaw_err_rad": q(ye0[v0]), "frac_yaw_err_gt_0.3": round(float((ye0[v0] > 0.3).mean()), 4),
                              "uniform_independent_expectation_mean_rad": round(np.pi / 2, 4),
                              "pos_err_m": q(pe0), "goal_yaw_rad": q(gyaw[gval]), "initial_yaw_rad": q(y0[val_all[:, 0]])}
    out["final_vs_goal"] = {"yaw_err_rad": q(yef[vf]), "pos_err_m": q(pef)}
    out["what_demos_do"] = {"T_displacement_init_to_final_m": q(moved),
                            "frac_T_displaced_gt_1cm": round(float((moved > 0.01).mean()), 4),
                            "T_net_rotation_rad": q(rot[val_all[:, 0] & val_all[:, -1]]),
                            "frac_T_pos_err_reduced": round(float((pef < pe0).mean()), 4),
                            "frac_T_yaw_err_reduced": round(float((yef[vf & v0] < ye0[vf & v0]).mean()), 4),
                            "corr_final_pos_err_vs_initial_pos_err": round(float(np.corrcoef(pe0.ravel(), pef.ravel())[0, 1]), 4)}
    # --- final IoU with goal
    iou = fm.t_iou_batch(np.concatenate([xyf, yf[..., None]], -1)[vf], np.concatenate([gxy, gyaw[..., None]], -1)[vf])
    out["final_iou_with_goal"] = q(iou)
    out["frac_T_final_iou_ge_0.8"] = round(float((iou >= 0.8).mean()), 4)
    # --- success grid (censored yaw = failure)
    grid = {}
    for pt in POS_GRID:
        for yt in YAW_GRID:
            ok = (pef <= pt) & (yef <= yt) & vf
            grid[f"pos<={pt:.4f}_yaw<={yt}"] = {"per_T": round(float(ok.mean()), 4), "episode_all_T": round(float(ok.all(-1).mean()), 4)}
    out["fullpose_success_grid_final_step"] = grid
    ok_yaw = (yef <= 0.3) & vf
    out["yaw_only_success_final_step_0.3_censored_as_fail"] = {"per_T": round(float(ok_yaw.mean()), 4), "episode_all_T": round(float(ok_yaw.all(-1).mean()), 4)}
    out["pos_only_success_final_step"] = {f"pos<={pt:.4f}": {"per_T": round(float((pef <= pt).mean()), 4), "episode_all_T": round(float((pef <= pt).all(-1).mean()), 4)} for pt in POS_GRID}
    lo, _ = fm.legacy_ori_only_success(so[:, -1, 1:, 2], sg[:, -1, 1:, 2])
    out["legacy_successes_with_clamped_final_yaw"] = {"count": int((lo & ~val_all[:, -1]).sum()), "of_legacy_T_successes": int(lo.sum())}
    v = np.linalg.norm(np.diff(so[:, :, 0, :2], axis=1), axis=-1)
    out["eef_xy_step_m"] = {"mean": round(float(v.mean()), 4), "p95": round(float(np.percentile(v, 95)), 4),
                            "max": round(float(v.max()), 4), "path_len_per_episode_mean": round(float(v.sum(1).mean()), 3)}
    out["initial_state_already_success_fullpose_0.02_0.3"] = round(float(((pe0 <= 0.02) & (ye0 <= 0.3) & v0).all(-1).mean()), 4)
    if tag == "1T":
        out["dlp_goal_yaw_probe"] = dlp_yaw_probe(d, rng)
    del d
    return out


def threshold_geometry():
    """IoU of a T displaced by the proposed thresholds (worst-axis) and rotated about its frame origin."""
    g = {}
    for dx, dy, th in [(0.02, 0, 0), (0, 0.02, 0), (0, 0, 0.3), (0.0141, 0.0141, 0.3), (0.0495, 0, 0), (0, 0, 0.1), (0.01, 0, 0.1)]:
        g[f"dx={dx},dy={dy},dyaw={th}"] = round(fm.t_iou((0, 0, 0), (dx, dy, th)), 4)
    # 0.3 rad rotation moves the stem tip (0.075 m from origin) by:
    g["stem_tip_displacement_at_0.3rad_m"] = round(2 * 0.075 * np.sin(0.15), 4)
    g["bar_tip_displacement_at_0.3rad_m"] = round(2 * np.hypot(0.015, 0.045) * np.sin(0.15), 4)
    return g


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    res = {"threshold_geometry_iou": threshold_geometry(),
           "T_rotational_symmetry_order": fm.rotational_symmetry_order(),
           "T_footprint_area_m2": round(fm.polygon_area(fm.t_outline()), 6),
           "datasets": {}}
    for tag in ("1T", "2T", "3T"):
        res["datasets"][tag] = analyze(tag, rng)
        print(tag, "done", flush=True)
    path = os.path.join(HERE, "audit.json")
    audit = json.load(open(path)) if os.path.exists(path) else {}
    audit["demo_statistics"] = res
    json.dump(audit, open(path, "w"), indent=1)
