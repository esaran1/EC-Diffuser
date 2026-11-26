"""Simulator validation of the opt-in goalArmPark fix (pre-registered: gates_goalfix.json). GPU + Isaac Gym for the
run modes; --summarize is CPU-only.

  --repro                 goal_sweep_check.run (unchanged code, output redirected to results/goalfix_repro_flagoff.npz)
                          with the modified env and the flag key ABSENT, seeds 2968811710,1,2 (criterion R1).
  --run legacy|park       1T fullPose env built exactly like collect_fullpose.IsaacAdapter (wrapper + dlp_push_T, 16
                          envs), goalArmPark off/on. Per seed: seed torch/np/random; wrapper.reset() with the read-only
                          goal_capture hook; inside the hook (after capture, before the wrapper's start reset) NSETTLE
                          hold steps [0,0,0,0,0,0,-1] run through a copy of IsaacPandaPush.step that snapshots the
                          object root states and the grip site after every physics substep. Recorded: sampled goal
                          (init dict), capture states, goal obs/media, settle trajectory, wrapper.goal_pos /
                          goal_state_obs / goal_image / desired_goal, DLP re-encoding of goal_image, sampled start.
                          park only: the object root states right before placement. -> results/goalfix_<mode>.npz
  --summarize [--collector DIR]   criteria R1, R3, A*, B*, C*, D*, (E from DIR/summary.json) ->
                          results/goalfix_validation.json
"""
import argparse, json, os, random, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(HERE, "results")
GATES = os.path.join(HERE, "gates_goalfix.json")
OUT_VAL = os.path.join(RES, "goalfix_validation.json")
REPRO_NPZ = os.path.join(RES, "goalfix_repro_flagoff.npz")
FRESH_SEEDS = [9101, 9102, 9103, 9104, 9105, 9106, 9107, 9108]
NSETTLE = 3


def npz_path(mode):
    return os.path.join(RES, "goalfix_%s.npz" % mode)


# ----------------------------------------------------------------------------- GPU: R1 reproduction
def repro():
    sys.path.insert(0, HERE)
    import goal_sweep_check as g
    g.OUT_NPZ = REPRO_NPZ                      # the only change: never overwrite the original result
    g.run([g.SMOKE_SEED, 1, 2])


# ----------------------------------------------------------------------------- GPU: legacy / park runs
def run(mode, seeds, tag=None):
    sys.path.insert(0, HERE)
    from collect_fullpose import IsaacAdapter
    import goal_capture
    ad = IsaacAdapter(100, 16, goal_arm_park=(mode == "park"))
    import torch
    from isaacgym import gymtorch
    w, env = ad.env, ad.env.env
    gym, sim, nE = env.gym, env.sim, env.num_envs
    keys = list(env._obj_state_dict.keys())
    n_sub = int(env.control_timestep / env.sim_timestep)
    hold = torch.tensor([0, 0, 0, 0, 0, 0, -1], device=env.device).unsqueeze(0).expand(nE, -1).float()
    print("mode", mode, "goal_arm_park", env.goal_arm_park, "n_sub", n_sub, flush=True)
    cur = {}

    def snap_objs():
        gym.refresh_actor_root_state_tensor(sim); gym.refresh_rigid_body_state_tensor(sim)
        return (np.stack([env._obj_state_dict[k].detach().cpu().numpy() for k in keys], 1).astype(np.float64),
                env._eef_state[:, :3].detach().cpu().numpy().astype(np.float64))

    def logged_step(actions):
        # == IsaacPandaPush.step physics loop (no placement armed here) + read-only snapshots after each simulate
        action_tensor = torch.clamp(actions, -env.clip_actions, env.clip_actions)
        env.pre_physics_step(action_tensor)
        for _ in range(n_sub):
            env._refresh()
            env._arm_control[:, :] = env.controller.compute_control(env.get_control_dict())
            gym.set_dof_actuation_force_tensor(sim, gymtorch.unwrap_tensor(env._effort_control))
            gym.simulate(sim)
            r, e = snap_objs(); cur["settle_root"].append(r); cur["settle_ee"].append(e)
        if env.viewer is None:
            gym.fetch_results(sim, True); gym.step_graphics(sim)
        env.post_physics_step()

    def after(wrapper, g):
        rec = wrapper._goal_capture
        cur["init"] = np.stack([wrapper.goal_obs_dict[k].detach().cpu().numpy() for k in keys], 1).astype(np.float64)
        cur["cap_pos"], cur["cap_quat"], cur["cap_ee"] = rec["pos"], rec["quat"], rec["ee"]
        cur["cap_presweep_quat"] = rec["presweep_quat"]
        cur["cap_root"], _ = snap_objs()
        cur["cap_obs"] = g["obs"].detach().cpu().numpy().astype(np.float64)
        cur["cap_media"] = g["media"].detach().cpu().numpy()
        cur["cap_state_rows"] = np.asarray(wrapper._get_state_obs(g), np.float64)
        cur["settle_root"], cur["settle_ee"] = [], []
        assert not getattr(env, "_goal_park_armed", False)
        for _ in range(NSETTLE):
            logged_step(hold)

    goal_capture.install(w, after=after)
    if mode == "park":
        orig_place = env._goal_park_place

        def place():
            r, e = snap_objs(); cur["parked_root"], cur["parked_ee"] = r, e
            cur["n_place"] = cur.get("n_place", 0) + 1
            orig_place()
        env._goal_park_place = place

    out = {}
    for sd in seeds:
        cur.clear()
        torch.manual_seed(sd); np.random.seed(sd % (1 << 32)); random.seed(sd)
        obs = w.reset()
        p = "s%d_" % sd
        start_init = np.stack([env.get_init_obj_state_dict()[k].detach().cpu().numpy() for k in keys], 1).astype(np.float64)
        start_root, start_ee = snap_objs()
        gi = w.goal_image
        reenc = w._get_latent_obs({"media": torch.as_tensor(gi, device=env.device)})
        rec = dict(init=cur["init"], cap_pos=cur["cap_pos"], cap_quat=cur["cap_quat"], cap_ee=cur["cap_ee"],
                   cap_presweep_quat=cur["cap_presweep_quat"], cap_root=cur["cap_root"], cap_obs=cur["cap_obs"],
                   cap_state_rows=cur["cap_state_rows"], goal_image=gi, cap_media=cur["cap_media"],
                   settle_root=np.stack(cur["settle_root"], 1), settle_ee=np.stack(cur["settle_ee"], 1),
                   goal_pos=np.asarray(w.goal_pos, np.float64), goal_state_obs=np.asarray(w.goal_state_obs, np.float64),
                   desired_goal=np.asarray(obs["desired_goal"], np.float32), reencoded_goal=np.asarray(reenc, np.float32),
                   start_init=start_init, start_root=start_root, start_ee=start_ee)
        if mode == "park":
            assert cur.get("n_place") == 1, cur.get("n_place")
            rec.update(parked_root=cur["parked_root"], parked_ee=cur["parked_ee"])
        out.update({p + k: v for k, v in rec.items()})
        print("seed", sd, "done", flush=True)
    out["seeds"] = np.array(seeds, np.int64); out["n_sub"] = np.array(n_sub)
    out["table_z"] = np.array(float(env._table_surface_pos[2])); out["goal_arm_park"] = np.array(bool(env.goal_arm_park))
    out["keys"] = np.array(keys)
    out["franka_default_eef_pos"] = env.franka_default_eef_pos.detach().cpu().numpy().astype(np.float64)
    np.savez_compressed(npz_path(tag or mode), **out)
    print("wrote", npz_path(tag or mode), flush=True)


# ----------------------------------------------------------------------------- CPU summary
def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 4), round(float(c + h), 4)]


def t_centroid_offset():
    from fullpose_metric import t_convex_parts
    parts = t_convex_parts(); a = [np.prod(P.max(0) - P.min(0)) for P in parts]
    c = [0.5 * (P.max(0) + P.min(0)) for P in parts]
    return np.sum([ai * ci for ai, ci in zip(a, c)], 0) / np.sum(a)


def ee_to_T(ee, x, y, yaw):
    from fullpose_metric import t_convex_parts
    cth, sth = np.cos(yaw), np.sin(yaw); q = np.array([[cth, sth], [-sth, cth]]) @ (ee - [x, y]); best = np.inf
    for P in t_convex_parts():
        lo, hi = P.min(0), P.max(0); best = min(best, float(np.linalg.norm(np.maximum(np.maximum(lo - q, q - hi), 0))))
    return best


def mask_of(img):                               # img (3, H, W) uint8
    i = img.astype(np.int32)
    return (i[0] - np.maximum(i[1], i[2])) > 50


def homography_fit(src, dst):
    def norm(p):
        m, s = p.mean(0), np.sqrt(2) / np.mean(np.linalg.norm(p - p.mean(0), axis=1))
        return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])
    Ts, Td = norm(src), norm(dst)
    sh = (Ts @ np.c_[src, np.ones(len(src))].T).T; dh = (Td @ np.c_[dst, np.ones(len(dst))].T).T
    A = []
    for (x, y, _), (u, v, _) in zip(sh, dh):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u]); A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    H = np.linalg.svd(np.array(A))[2][-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2]


def homography_apply(H, p):
    q = (H @ np.c_[p, np.ones(len(p))].T).T
    return q[:, :2] / q[:, 2:3]


def load_run(path):
    from fullpose_metric import yaw_from_quat_xyzw
    from collect_fullpose import tilt_from_quat_xyzw
    d = np.load(path); seeds = [int(s) for s in d["seeds"]]
    cat = lambda k: np.concatenate([d["s%d_%s" % (s, k)] for s in seeds])  # noqa: E731
    r = {k: cat(k) for k in ("init", "cap_pos", "cap_quat", "cap_ee", "cap_presweep_quat", "cap_root", "cap_obs",
                             "cap_state_rows", "goal_image", "settle_root", "settle_ee", "goal_pos", "goal_state_obs",
                             "desired_goal", "reencoded_goal", "start_init", "start_root", "start_ee", "cap_media")}
    if bool(d["goal_arm_park"]):
        r["parked_root"] = cat("parked_root"); r["parked_ee"] = cat("parked_ee")
    r["seeds"], r["table_z"], r["park"] = seeds, float(d["table_z"]), bool(d["goal_arm_park"])
    r["yaw0"] = yaw_from_quat_xyzw(r["init"][:, 0, 3:7])
    r["cap_yaw"] = yaw_from_quat_xyzw(r["cap_quat"][:, 0])
    r["settle_yaw"] = yaw_from_quat_xyzw(r["settle_root"][:, :, 0, 3:7])
    r["cap_tilt"] = tilt_from_quat_xyzw(r["cap_quat"][:, 0]); r["settle_tilt"] = tilt_from_quat_xyzw(r["settle_root"][:, :, 0, 3:7])
    r["start_yaw"] = yaw_from_quat_xyzw(r["start_init"][:, 0, 3:7])
    return r


def moved_stats(r):
    from fullpose_metric import wrap_angle
    dxy_cap = np.linalg.norm(r["cap_pos"][:, 0, :2] - r["init"][:, 0, :2], axis=-1)
    dyaw_cap = np.abs(wrap_angle(r["cap_yaw"] - r["yaw0"]))
    dxy_set = np.linalg.norm(r["settle_root"][:, :, 0, :2] - r["init"][:, None, 0, :2], axis=-1).max(1)
    dyaw_set = np.abs(wrap_angle(r["settle_yaw"] - r["yaw0"][:, None])).max(1)
    tilt = np.maximum(r["cap_tilt"], r["settle_tilt"].max(1))
    ok = (np.maximum(dxy_cap, dxy_set) < 1e-3) & (np.maximum(dyaw_cap, dyaw_set) < 0.01) & (tilt < 0.01)
    moved_cap = (dxy_cap >= 1e-3) | (dyaw_cap >= 0.01)
    return dict(dxy_cap=dxy_cap, dyaw_cap=dyaw_cap, dxy_settle_max=dxy_set, dyaw_settle_max=dyaw_set, tilt_max=tilt,
                stationary=ok, moved_cap=moved_cap)


def summarize(collector=None, legacy_tag="legacy", out_path=OUT_VAL):
    from scipy.stats import ks_2samp
    from fullpose_metric import wrap_angle, yaw_from_quat_xyzw
    gates = json.load(open(GATES))
    V = dict(pregistration="experiments/v2/pusht/gates_goalfix.json", pregistration_timestamp=gates["timestamp"],
             script="experiments/v2/pusht/goalfix_check.py", criteria={}, reports={})
    C = V["criteria"]

    def crit(name, value, threshold, passed, **kw):
        C[name] = dict(value=value, threshold=threshold, result="PASS" if passed else "FAIL", **kw)

    # R1
    if os.path.exists(REPRO_NPZ):
        a, b = np.load(os.path.join(RES, "goal_sweep_check.npz")), np.load(REPRO_NPZ)
        diffs, exact = {}, True
        for k in a.files:
            if k not in b.files or a[k].shape != b[k].shape:
                diffs[k] = "missing/shape"; exact = False; continue
            if a[k].dtype.kind in "fc":
                m = float(np.nanmax(np.abs(a[k] - b[k]))) if a[k].size else 0.0
                same_nan = bool(np.array_equal(np.isnan(a[k]), np.isnan(b[k])))
                diffs[k] = m if same_nan else "nan pattern differs"
                exact &= bool(np.array_equal(a[k], b[k], equal_nan=True))
            else:
                diffs[k] = 0.0 if np.array_equal(a[k], b[k]) else "differs"; exact &= bool(np.array_equal(a[k], b[k]))
        worst = max([v for v in diffs.values() if isinstance(v, float)] + [0.0])
        ok = all(isinstance(v, float) for v in diffs.values()) and worst <= 1e-6
        crit("R1_flag_off_sim_identity", dict(max_abs_diff=worst, exactly_equal=exact, n_arrays=len(a.files),
                                              non_numeric=[k for k, v in diffs.items() if not isinstance(v, float)]),
             "max |diff| <= 1e-6 every array", ok, compared="results/goal_sweep_check.npz vs results/goalfix_repro_flagoff.npz")

    L, P = load_run(npz_path(legacy_tag)), load_run(npz_path("park"))
    V["legacy_run"] = "results/goalfix_%s.npz" % legacy_tag
    n = len(P["init"])
    # R3
    d_init = float(np.abs(L["init"] - P["init"]).max()); d_start = float(np.abs(L["start_init"] - P["start_init"]).max())
    crit("R3_paired_sampling_identity", dict(max_abs_diff_goal_init=d_init, max_abs_diff_start_init=d_start, n=n,
                                             seeds=P["seeds"]), "<= 1e-6", max(d_init, d_start) <= 1e-6)
    mL, mP = moved_stats(L), moved_stats(P)
    # A1
    crit("A1_goal_stationary", dict(n_stationary=int(mP["stationary"].sum()), n=n,
                                    max_dxy_m=float(max(mP["dxy_cap"].max(), mP["dxy_settle_max"].max())),
                                    max_dyaw_rad=float(max(mP["dyaw_cap"].max(), mP["dyaw_settle_max"].max())),
                                    max_tilt_rad=float(mP["tilt_max"].max()),
                                    failing_placements=[int(i) for i in np.where(~mP["stationary"])[0]]),
         "all placements: |dxy| < 1e-3 m, |dyaw| < 0.01 rad, tilt < 0.01 rad (capture + every settle substep)",
         bool(mP["stationary"].all()))
    # A3 report
    tz = P["table_z"]
    min_ee = []
    for i in range(n):
        x, y, yw = P["init"][i, 0, 0], P["init"][i, 0, 1], P["yaw0"][i]
        pts = [P["cap_ee"][i, :2]] + [e[:2] for e in P["settle_ee"][i]]
        min_ee.append(min(ee_to_T(np.asarray(q), x, y, yw) for q in pts))
    V["reports"]["A3"] = dict(
        legacy_moved_by_capture=int(mL["moved_cap"].sum()), legacy_not_stationary=int((~mL["stationary"]).sum()), n=n,
        legacy_moved_dxy_m=[round(float(v), 4) for v in mL["dxy_cap"][mL["moved_cap"]]],
        legacy_moved_dyaw_rad=[round(float(v), 4) for v in mL["dyaw_cap"][mL["moved_cap"]]],
        park_min_grip_site_to_T_footprint_m_after_placement=round(float(np.min(min_ee)), 4),
        park_n_placements_grip_site_within_2p45cm_of_T_footprint=int((np.array(min_ee) < 0.0245).sum()),
        park_parked_state_before_placement=dict(
            x_range=[round(float(P["parked_root"][:, 0, 0].min()), 4), round(float(P["parked_root"][:, 0, 0].max()), 4)],
            y_range=[round(float(P["parked_root"][:, 0, 1].min()), 4), round(float(P["parked_root"][:, 0, 1].max()), 4)],
            z_range=[round(float(P["parked_root"][:, 0, 2].min()), 4), round(float(P["parked_root"][:, 0, 2].max()), 4)],
            max_speed=round(float(np.linalg.norm(P["parked_root"][:, 0, 7:10], axis=-1).max()), 4)),
        park_capture_z_minus_table=[round(float((P["cap_pos"][:, 0, 2] - tz).min()), 5), round(float((P["cap_pos"][:, 0, 2] - tz).max()), 5)],
        legacy_capture_z_minus_table=[round(float((L["cap_pos"][:, 0, 2] - tz).min()), 5), round(float((L["cap_pos"][:, 0, 2] - tz).max()), 5)])
    # B1
    for tag, R in (("park", P), ("legacy", L)):
        qd = np.minimum(np.abs(R["cap_quat"][:, 0] - R["cap_root"][:, 0, 3:7]).max(-1),
                        np.abs(R["cap_quat"][:, 0] + R["cap_root"][:, 0, 3:7]).max(-1))
        yd = np.abs(wrap_angle(yaw_from_quat_xyzw(R["cap_quat"][:, 0]) - yaw_from_quat_xyzw(R["cap_root"][:, 0, 3:7])))
        R["_b1"] = (float(qd.max()), float(yd.max()))
    crit("B1_fp_quat_target_is_captured", dict(park_max_quat_diff_up_to_sign=P["_b1"][0], park_max_dyaw=P["_b1"][1],
                                               legacy_max_quat_diff_up_to_sign=L["_b1"][0], legacy_max_dyaw=L["_b1"][1]),
         "|dyaw| <= 1e-5 rad and quaternions equal up to sign (1e-6), both runs",
         max(P["_b1"][1], L["_b1"][1]) <= 1e-5 and max(P["_b1"][0], L["_b1"][0]) <= 1e-6)
    pre_dyaw = np.abs(wrap_angle(yaw_from_quat_xyzw(L["cap_presweep_quat"][:, 0]) - L["cap_yaw"]))
    V["reports"]["B3"] = dict(legacy_presweep_target_differs_from_captured=int(((pre_dyaw >= 0.01) | (mL["dxy_cap"] >= 1e-3)).sum()), n=n,
                              park_presweep_vs_captured_max_dyaw=float(np.abs(wrap_angle(yaw_from_quat_xyzw(P["cap_presweep_quat"][:, 0]) - P["cap_yaw"])).max()))
    # C1, C2
    c1 = {}
    for tag, R in (("park", P), ("legacy", L)):
        rows = R["cap_state_rows"]
        c1[tag] = float(max(np.abs(R["goal_pos"] - rows[:, 1:2, :3]).max(), np.abs(R["goal_state_obs"] - rows).max(),
                            np.abs(R["goal_pos"][:, 0, :2] - R["cap_pos"][:, 0, :2]).max(),
                            np.abs(R["goal_image"].astype(np.int32) - R["cap_media"][:, :R["goal_image"].shape[1]].astype(np.int32)).max()))
    crit("C1_evaluator_target_equals_capture", c1, "<= 1e-6", max(c1.values()) <= 1e-6)
    c2 = {tag: float(np.abs(R["desired_goal"] - R["reencoded_goal"]).max()) for tag, R in (("park", P), ("legacy", L))}
    crit("C2_policy_goal_equals_goal_image_encoding", c2, "<= 1e-4", max(c2.values()) <= 1e-4)
    # C3
    off = t_centroid_offset()
    unmoved = ~mL["moved_cap"]
    c3a, c3b, ctrl = {}, {}, {}
    for v in range(P["goal_image"].shape[1]):
        mPv = np.stack([mask_of(P["goal_image"][i, v]) for i in range(n)]); mLv = np.stack([mask_of(L["goal_image"][i, v]) for i in range(n)])
        aP, aL = mPv.sum((1, 2)), mLv.sum((1, 2))
        med = float(np.median(aL[unmoved])); thr = 0.5 * med
        occP, occL = aP < thr, aL < thr
        sel = unmoved & ~occP & ~occL
        iou = np.array([(mPv[i] & mLv[i]).sum() / max((mPv[i] | mLv[i]).sum(), 1) for i in range(n)])
        c3a["view%d" % v] = dict(n_pairs=int(sel.sum()), median_iou=round(float(np.median(iou[sel])), 4),
                                 frac_iou_ge_0p7=round(float((iou[sel] >= 0.7).mean()), 4), min_iou=round(float(iou[sel].min()), 4),
                                 passed=bool(np.median(iou[sel]) >= 0.9 and (iou[sel] >= 0.7).mean() >= 0.95))
        H, W = mPv.shape[1:]; yy, xx = np.mgrid[:H, :W]
        cen = lambda m: np.array([(xx * m).sum() / max(m.sum(), 1), (yy * m).sum() / max(m.sum(), 1)])  # noqa: E731

        def world(R, i, presweep=False):
            if presweep:
                x, y, yw = R["init"][i, 0, 0], R["init"][i, 0, 1], R["yaw0"][i]
            else:
                x, y, yw = R["cap_pos"][i, 0, 0], R["cap_pos"][i, 0, 1], R["cap_yaw"][i]
            return np.array([x + np.cos(yw) * off[0] - np.sin(yw) * off[1], y + np.sin(yw) * off[0] + np.cos(yw) * off[1]])
        fit = np.where(unmoved & ~occL)[0]
        src = np.stack([world(L, i) for i in fit]); dst = np.stack([cen(mLv[i]) for i in fit])
        Hm = homography_fit(src, dst)
        res_fit = np.linalg.norm(homography_apply(Hm, src) - dst, axis=1)
        ev = np.where(~occP)[0]
        res_P = np.linalg.norm(homography_apply(Hm, np.stack([world(P, i) for i in ev])) - np.stack([cen(mPv[i]) for i in ev]), axis=1)
        lim = max(2.0, 1.5 * float(np.percentile(res_fit, 95)))
        c3b["view%d" % v] = dict(n_fit=int(len(fit)), fit_p95_px=round(float(np.percentile(res_fit, 95)), 3),
                                 fit_max_px=round(float(res_fit.max()), 3), park_non_occluded_frac=round(float(len(ev) / n), 4),
                                 park_p95_px=round(float(np.percentile(res_P, 95)), 3), park_median_px=round(float(np.median(res_P)), 3),
                                 park_max_px=round(float(res_P.max()), 3), p95_limit_px=round(lim, 3),
                                 median_mask_area_px=med, park_occluded=int(occP.sum()), legacy_occluded=int(occL.sum()),
                                 passed=bool(len(ev) / n >= 0.9 and np.percentile(res_P, 95) <= lim))
        mv = np.where(mL["moved_cap"] & ~occL)[0]
        if len(mv):
            r_pre = np.linalg.norm(homography_apply(Hm, np.stack([world(L, i, True) for i in mv])) - np.stack([cen(mLv[i]) for i in mv]), axis=1)
            r_cap = np.linalg.norm(homography_apply(Hm, np.stack([world(L, i) for i in mv])) - np.stack([cen(mLv[i]) for i in mv]), axis=1)
            ctrl["view%d" % v] = dict(n=int(len(mv)), residual_at_presweep_pose_px=[round(float(x), 2) for x in r_pre],
                                      residual_at_captured_pose_px=[round(float(x), 2) for x in r_cap])
        P["_mask%d" % v], L["_mask%d" % v] = mPv, mLv
    crit("C3a_goal_image_matches_legacy_where_legacy_untouched", c3a,
         "per view median IoU >= 0.90 and >= 95% IoU >= 0.70", all(x["passed"] for x in c3a.values()))
    crit("C3b_goal_image_shows_captured_pose", c3b,
         "per view >= 90% non-occluded and p95 residual <= max(2.0 px, 1.5 x fit p95)", all(x["passed"] for x in c3b.values()),
         positive_control_legacy_moved=ctrl)
    # D2
    def req(R, goal_xy, goal_yaw):
        return (np.linalg.norm(goal_xy - R["start_init"][:, 0, :2], axis=-1), np.abs(wrap_angle(goal_yaw - R["start_yaw"])))
    qs = [10, 25, 50, 75, 90]

    def cmp(a, b):
        ks = ks_2samp(a, b)
        return dict(ks_stat=round(float(ks.statistic), 4), ks_p=round(float(ks.pvalue), 4),
                    quantile_abs_diff=[round(float(x), 5) for x in np.abs(np.percentile(a, qs) - np.percentile(b, qs))])
    ixy, iyaw = req(P, P["init"][:, 0, :2], P["yaw0"])
    pxy, pyaw = req(P, P["cap_pos"][:, 0, :2], P["cap_yaw"])
    lxy, lyaw = req(L, L["cap_pos"][:, 0, :2], L["cap_yaw"])
    dxy, dyw = cmp(pxy, ixy), cmp(pyaw, iyaw)
    ok = (dxy["ks_p"] >= 0.05 and dyw["ks_p"] >= 0.05 and max(dxy["quantile_abs_diff"]) <= 0.002 and max(dyw["quantile_abs_diff"]) <= 0.02)
    crit("D2_required_motion_vs_intended", dict(d_xy=dxy, d_yaw=dyw, n=n,
                                                intended_quantiles=dict(d_xy=np.percentile(ixy, qs).round(4).tolist(), d_yaw=np.percentile(iyaw, qs).round(4).tolist())),
         "KS p >= 0.05 both; |quantile diff| <= 2 mm / 0.02 rad", bool(ok),
         report_legacy_with_knock_vs_intended=dict(d_xy=cmp(lxy, ixy), d_yaw=cmp(lyaw, iyaw),
                                                   legacy_quantiles=dict(d_xy=np.percentile(lxy, qs).round(4).tolist(), d_yaw=np.percentile(lyaw, qs).round(4).tolist())))
    # D3
    dee = np.abs(P["cap_ee"] - L["cap_ee"]).max(-1)
    pix = []
    for i in np.where(unmoved)[0]:
        for v in range(P["goal_image"].shape[1]):
            m = ~(P["_mask%d" % v][i] | L["_mask%d" % v][i])
            pix.append(np.abs(P["goal_image"][i, v].astype(np.int32) - L["goal_image"][i, v].astype(np.int32))[:, m].mean())
    crit("D3_arm_pose_matches_legacy", dict(n=int(unmoved.sum()), max_abs_dxyz_m=float(dee[unmoved].max()),
                                            median_abs_dxyz_m=float(np.median(dee[unmoved])),
                                            all_placements_max_abs_dxyz_m=float(dee.max())),
         "max |d xyz| <= 2e-3 m (legacy-unmoved placements)", bool(dee[unmoved].max() <= 2e-3),
         report_mean_abs_pixel_diff_outside_T_masks=dict(mean=round(float(np.mean(pix)), 4), max=round(float(np.max(pix)), 4)))
    # E
    if collector:
        s = json.load(open(os.path.join(collector, "summary.json")))
        k = int(round(s["fullpose_success_final"] * s["n_episodes"]))
        crit("E_expert_gate", dict(fullpose_success_final=s["fullpose_success_final"], k=k, n=s["n_episodes"],
                                   wilson95=wilson(k, s["n_episodes"]), clamp_events=s["clamp_events"]),
             ">= 0.80 and clamp_events == 0", bool(s["fullpose_success_final"] >= 0.8 and s["clamp_events"] == 0),
             report=dict(legacy_ori_success_final=s["legacy_ori_success_final"], fullpose_ever=s["fullpose_ever"],
                         steps_to_first_success_median=s["steps_to_first_success_median"],
                         steps_to_first_success_p90=s["steps_to_first_success_p90"],
                         tilt_events=s["tilt_events_gt_0p1rad"], off_table_events=s["off_table_events"],
                         chunk_status=s["chunk_status"], contended_chunks=s["contended_chunks"], config=s["config"],
                         collector_dir=os.path.relpath(collector, ROOT)))
        crit("A2_collector_goal_shift", dict(goal_settle_yaw_shift_max=s["goal_settle_yaw_shift_max"], n=s["n_episodes"]),
             "< 0.01 rad", bool(s["goal_settle_yaw_shift_max"] < 0.01))
    # ---- diagnostics (report only; criteria above are unchanged)
    def max_diffs(pa, pb):
        A, B = np.load(pa), np.load(pb); out = {}
        for k in A.files:
            if A[k].dtype.kind == "f":
                out[k] = float(np.nanmax(np.abs(A[k] - B[k]))) if A[k].size else 0.0
        return dict(max_abs_diff=max(out.values()), arrays_differing=sorted(k for k, v in out.items() if v > 0))
    head = os.path.join(RES, "goalfix_repro_head.npz")
    if os.path.exists(head):
        V["reports"]["R1_diagnosis"] = dict(
            note="goal_sweep_check.run from a clean git-HEAD worktree (unmodified env code) in a fresh process",
            original_vs_head_rerun=max_diffs(os.path.join(RES, "goal_sweep_check.npz"), head),
            head_rerun_vs_modified_flag_off=max_diffs(head, REPRO_NPZ))
    l2 = npz_path("legacy2")
    if os.path.exists(l2):
        L2 = load_run(l2)
        dg = np.abs(L["init"] - L2["init"]).reshape(n, -1).max(1); ds = np.abs(L["start_init"] - L2["start_init"]).reshape(n, -1).max(1)
        dgp = np.abs(P["init"] - L2["init"]).reshape(n, -1).max(1); dsp = np.abs(P["start_init"] - L2["start_init"]).reshape(n, -1).max(1)
        V["reports"]["R3_diagnosis"] = dict(
            note="second flag-off (legacy) run in a fresh process, same seeds",
            legacy_vs_legacy2=dict(goal_init_mismatch=int((dg > 1e-6).sum()), start_init_mismatch=int((ds > 1e-6).sum())),
            park_vs_legacy2=dict(goal_init_mismatch=int((dgp > 1e-6).sum()), start_init_mismatch=int((dsp > 1e-6).sum())),
            legacy_vs_park=dict(goal_init_mismatch=int((np.abs(L["init"] - P["init"]).reshape(n, -1).max(1) > 1e-6).sum()),
                                start_init_mismatch=int((np.abs(L["start_init"] - P["start_init"]).reshape(n, -1).max(1) > 1e-6).sum())))
    match = np.abs(L["init"] - P["init"]).reshape(n, -1).max(1) <= 1e-6
    sup = {}
    for v in range(P["goal_image"].shape[1]):
        mPv, mLv = P["_mask%d" % v], L["_mask%d" % v]
        aL = mLv.sum((1, 2)); thr = 0.5 * float(np.median(aL[unmoved]))
        sel = unmoved & match & (mPv.sum((1, 2)) >= thr) & (aL >= thr)
        iou = np.array([(mPv[i] & mLv[i]).sum() / max((mPv[i] | mLv[i]).sum(), 1) for i in range(n)])[sel]
        sup["view%d" % v] = dict(n_pairs=int(sel.sum()), median_iou=round(float(np.median(iou)), 4),
                                 frac_iou_ge_0p7=round(float((iou >= 0.7).mean()), 4), min_iou=round(float(iou.min()), 4))
    V["reports"]["C3a_D3_matched_pairs_only"] = dict(
        note="C3a and D3 recomputed on placements whose sampled goal is identical in both runs (R3 found unpaired ones)",
        n_unpaired=int((~match).sum()), C3a=sup,
        D3_max_abs_dxyz_m=float(dee[unmoved & match].max()), D3_n=int((unmoved & match).sum()))
    V["all_pass"] = all(c["result"] == "PASS" for c in C.values())
    V["summary"] = {k: c["result"] for k, c in C.items()}
    old = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for k in ("cpu_tests", "gpu_h", "notes", "supplementary_vs_legacy2"):
        if k in old:
            V[k] = old[k]
    json.dump(V, open(out_path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps(V["summary"], indent=1))
    return V


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repro", action="store_true"); ap.add_argument("--run", choices=("legacy", "park"))
    ap.add_argument("--seeds", default=",".join(map(str, FRESH_SEEDS)))
    ap.add_argument("--summarize", action="store_true"); ap.add_argument("--collector", default=None)
    ap.add_argument("--legacy_tag", default="legacy"); ap.add_argument("--out", default=OUT_VAL)
    ap.add_argument("--tag", default=None, help="output results/goalfix_<tag>.npz (diagnostic reruns; default = mode)")
    a = ap.parse_args()
    if a.repro:
        repro()
    if a.run:
        run(a.run, [int(s) for s in a.seeds.split(",")], a.tag)
    if a.summarize:
        sys.path.insert(0, HERE)
        summarize(a.collector, a.legacy_tag, a.out)
