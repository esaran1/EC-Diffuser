"""Round-2 validation of goalArmPark='raised' and the task config pusht1T_fp150 (pre-registered: gates_goalfix2.json).

GPU (through the lease):
  --run random [--seeds 9601,...,9608]   wrapper.reset() random goals                  -> results/goalfix2_random.npz
  --run grid                             wrapper.reset(set_goal_states=grid) (256)     -> results/goalfix2_grid.npz
  Env built like collect_fullpose.IsaacAdapter (1T, fullPose, 16 envs, DLP) with goalArmPark='raised'. Read-only logging:
  the state right after the goal reset's simulate, every goal_park_hold substep (env._goal_park_substep_hook) and
  NEXTRA = 3 x n_sub extra zero-effort substeps after the capture (inside the goal_capture hook, before the wrapper's
  start reset). Logged per substep: T root state, every Panda rigid body pose (world/env frame, xyzw), grip site.
CPU:
  --summarize [--collector DIR]   -> results/goalfix2_validation.json
"""
import argparse, json, os, random, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "results"); OUT = os.path.join(RES, "goalfix2_validation.json")
GATES = os.path.join(HERE, "gates_goalfix2.json")
SEEDS = [9601, 9602, 9603, 9604, 9605, 9606, 9607, 9608]; GRID_SEED = 9650


def grid_states():
    xs, ys = np.round(np.arange(-0.15, 0.151, 0.05), 3), np.round(np.arange(-0.20, 0.201, 0.05), 3)
    yaws = [0.0, np.pi / 2, np.pi, -np.pi / 2]
    g = [(x, y, a) for x in xs for y in ys for a in yaws] + [(-0.15, 0.0, a) for a in yaws]
    assert len(g) == 256
    return np.array(g, np.float32)


def run(kind, seeds):
    from collect_fullpose import IsaacAdapter
    import goal_capture
    ad = IsaacAdapter(150, 16, goal_arm_park="raised")
    import torch
    w, env = ad.env, ad.env.env
    gym, sim, nE = env.gym, env.sim, env.num_envs
    keys = list(env._obj_state_dict.keys())
    n_sub = int(env.control_timestep / env.sim_timestep); NEXTRA = 3 * n_sub
    names = gym.get_actor_rigid_body_names(env.envs[0], 0)
    nb = len(names)
    t_body = nb + 2          # franka bodies, table, table stand, then the T (single body)
    print("kind", kind, "mode", env.goal_arm_park_mode, "q_park", env.goal_arm_park_q, "n_sub", n_sub, "franka bodies", nb, flush=True)
    cur = {}

    def snap(tag):
        gym.refresh_actor_root_state_tensor(sim); gym.refresh_rigid_body_state_tensor(sim)
        cur.setdefault(tag + "_root", []).append(env._obj_state_dict[keys[0]].detach().cpu().numpy().astype(np.float64))
        rb = env._rigid_body_state.detach().cpu().numpy()
        cur.setdefault(tag + "_links", []).append(rb[:, :nb, :7].astype(np.float32))
        cur.setdefault(tag + "_tbody", []).append(rb[:, t_body, :7].astype(np.float64))

    orig_hold = env.goal_park_hold

    def hold():
        snap("reset")
        return orig_hold()
    env.goal_park_hold = hold
    env._goal_park_substep_hook = lambda i: snap("hold")

    def after(wrapper, g):
        rec = wrapper._goal_capture
        cur["init"] = np.stack([wrapper.goal_obs_dict[k].detach().cpu().numpy() for k in keys], 1).astype(np.float64)
        cur["cap_pos"], cur["cap_quat"], cur["cap_ee"] = rec["pos"], rec["quat"], rec["ee"]
        cur["cap_presweep_quat"] = rec["presweep_quat"]
        gym.refresh_actor_root_state_tensor(sim)
        cur["cap_root"] = np.stack([env._obj_state_dict[k].detach().cpu().numpy() for k in keys], 1).astype(np.float64)
        cur["cap_media"] = g["media"].detach().cpu().numpy()
        cur["cap_state_rows"] = np.asarray(wrapper._get_state_obs(g), np.float64)
        env._effort_control[:, :] = 0.0
        from isaacgym import gymtorch
        gym.set_dof_actuation_force_tensor(sim, gymtorch.unwrap_tensor(env._effort_control))
        for _ in range(NEXTRA):
            gym.simulate(sim); snap("extra")
        gym.fetch_results(sim, True)
    goal_capture.install(w, after=after)

    out = {}
    if kind == "random":
        batches = [(sd, None) for sd in seeds]
    else:
        G = grid_states(); batches = [(GRID_SEED + b, G[b * nE:(b + 1) * nE]) for b in range(len(G) // nE)]
    for sd, gs in batches:
        cur.clear()
        torch.manual_seed(sd); np.random.seed(sd % (1 << 32)); random.seed(sd)
        obs = w.reset() if gs is None else w.reset(set_goal_states={keys[0]: gs})
        start_init = np.stack([env.get_init_obj_state_dict()[k].detach().cpu().numpy() for k in keys], 1).astype(np.float64)
        gi = w.goal_image
        reenc = w._get_latent_obs({"media": torch.as_tensor(gi, device=env.device)})
        p = "b%d_" % sd
        rec = dict(init=cur["init"], cap_pos=cur["cap_pos"], cap_quat=cur["cap_quat"], cap_ee=cur["cap_ee"],
                   cap_presweep_quat=cur["cap_presweep_quat"], cap_root=cur["cap_root"], cap_media=cur["cap_media"],
                   cap_state_rows=cur["cap_state_rows"], goal_image=gi, goal_pos=np.asarray(w.goal_pos, np.float64),
                   goal_state_obs=np.asarray(w.goal_state_obs, np.float64), desired_goal=np.asarray(obs["desired_goal"], np.float32),
                   reencoded_goal=np.asarray(reenc, np.float32), start_init=start_init)
        for tag in ("reset", "hold", "extra"):
            rec[tag + "_root"] = np.stack(cur[tag + "_root"], 1); rec[tag + "_links"] = np.stack(cur[tag + "_links"], 1)
            rec[tag + "_tbody"] = np.stack(cur[tag + "_tbody"], 1)
        if gs is not None:
            rec["requested"] = gs
        out.update({p + k: v for k, v in rec.items()})
        print("batch", sd, "done", flush=True)
    out["batches"] = np.array([b for b, _ in batches], np.int64); out["link_names"] = np.array(names)
    out["n_sub"] = np.array(n_sub); out["table_z"] = np.array(float(env._table_surface_pos[2]))
    out["q_park"] = np.array(env.goal_arm_park_q)
    np.savez_compressed(os.path.join(RES, "goalfix2_%s.npz" % kind), **out)
    print("wrote", kind, flush=True)


# ----------------------------------------------------------------------------- CPU summary
def load(kind):
    from fullpose_metric import yaw_from_quat_xyzw
    from collect_fullpose import tilt_from_quat_xyzw
    d = np.load(os.path.join(RES, "goalfix2_%s.npz" % kind)); bs = [int(b) for b in d["batches"]]
    keys = [k.split("_", 1)[1] for k in d.files if k.startswith("b%d_" % bs[0])]
    r = {k: np.concatenate([d["b%d_%s" % (b, k)] for b in bs]) for k in keys}
    r["names"] = [str(x) for x in d["link_names"]]; r["n_sub"] = int(d["n_sub"]); r["table_z"] = float(d["table_z"])
    r["yaw0"] = yaw_from_quat_xyzw(r["init"][:, 0, 3:7]); r["cap_yaw"] = yaw_from_quat_xyzw(r["cap_quat"][:, 0])
    traj = np.concatenate([r["reset_root"], r["hold_root"], r["extra_root"]], 1)          # (n, S, 13)
    r["traj"] = traj; r["traj_yaw"] = yaw_from_quat_xyzw(traj[..., 3:7]); r["traj_tilt"] = tilt_from_quat_xyzw(traj[..., 3:7])
    r["links"] = np.concatenate([r["reset_links"], r["hold_links"], r["extra_links"]], 1)  # (n, S, nb, 7)
    r["start_yaw"] = yaw_from_quat_xyzw(r["start_init"][:, 0, 3:7])
    return r


def summarize(collector=None):
    from scipy.stats import ks_2samp
    from fullpose_metric import wrap_angle, yaw_from_quat_xyzw, fullpose_success
    import park_geometry as pg
    import goalfix_check as g1
    gates = json.load(open(GATES))
    V = dict(preregistration="experiments/v2/pusht/gates_goalfix2.json", preregistration_timestamp=gates["timestamp"],
             script="experiments/v2/pusht/goalfix2_check.py", criteria={}, reports={})
    C = V["criteria"]

    def crit(name, value, threshold, passed, **kw):
        C[name] = dict(value=value, threshold=threshold, result="PASS" if passed else "FAIL", **kw)
    hulls = pg.collision_hulls()
    R = {k: load(k) for k in ("random", "grid") if os.path.exists(os.path.join(RES, "goalfix2_%s.npz" % k))}
    # G1 clearance from simulator link poses
    g1v, g2v, g3v = {}, {}, {}
    for kind, r in R.items():
        names = r["names"]; L = r["links"]; n, S, nb, _ = L.shape
        mins = {nm: np.inf for nm in names if nm in hulls}
        for j, nm in enumerate(names):
            if nm not in hulls:
                continue
            H = hulls[nm]
            for i in range(n):
                for s in range(S):
                    p, q = L[i, s, j, :3].astype(np.float64), L[i, s, j, 3:7].astype(np.float64)
                    mins[nm] = min(mins[nm], pg.link_separation(H @ pg.quat_xyzw_mat(q).T + p))
        g1v[kind] = dict(min_clearance_m=round(float(min(mins.values())), 4), binding_link=min(mins, key=mins.get),
                         per_link={k: round(float(v), 4) for k, v in mins.items()}, n_placements=n, substeps_per_placement=S)
        # G2 stationarity (all logged substeps + capture)
        dxy = np.linalg.norm(r["traj"][..., :2] - r["init"][:, None, 0, :2], axis=-1).max(1)
        dyaw = np.abs(wrap_angle(r["traj_yaw"] - r["yaw0"][:, None])).max(1)
        dxy = np.maximum(dxy, np.linalg.norm(r["cap_pos"][:, 0, :2] - r["init"][:, 0, :2], axis=-1))
        dyaw = np.maximum(dyaw, np.abs(wrap_angle(r["cap_yaw"] - r["yaw0"])))
        tilt = r["traj_tilt"].max(1)
        ok = (dxy < 1e-3) & (dyaw < 0.01) & (tilt < 0.01)
        g2v[kind] = dict(n_stationary=int(ok.sum()), n=int(n), max_dxy_m=float(dxy.max()), max_dyaw_rad=float(dyaw.max()),
                         max_tilt_rad=float(tilt.max()), failing=[int(i) for i in np.where(~ok)[0]])
        gi = names.index("panda_grip_site")
        gs = L[:, :, gi, :3].astype(np.float64)
        g3v[kind] = dict(max_grip_site_disp_m=float(np.linalg.norm(gs - gs[:, :1], axis=-1).max()),
                         grip_site_mean=gs[:, -1].mean(0).round(4).tolist())
        if kind == "grid":
            rq = r["requested"]
            g2v[kind]["set_vs_requested_max_dxy_m"] = float(np.linalg.norm(r["init"][:, 0, :2] - rq[:, :2], axis=-1).max())
            g2v[kind]["set_vs_requested_max_dyaw"] = float(np.abs(wrap_angle(r["yaw0"] - rq[:, 2])).max())
        # frame check: T body from the rigid-body tensor == T root state
        g3v[kind]["T_body_vs_root_max_diff"] = float(np.abs(np.concatenate([r["reset_tbody"], r["hold_tbody"], r["extra_tbody"]], 1)[..., :3]
                                                         - r["traj"][..., :3]).max())
    crit("G1_geometric_clearance", g1v, ">= 0.05 m (every link, substep, placement)", all(v["min_clearance_m"] >= 0.05 for v in g1v.values()) and len(g1v) == 2)
    crit("G2_goal_stationary", g2v, "all: |dxy| < 1e-3, |dyaw| < 0.01, tilt < 0.01", all(v["n_stationary"] == v["n"] for v in g2v.values()) and len(g2v) == 2)
    crit("G3_arm_static", g3v, "max grip-site displacement <= 1e-3 m", all(v["max_grip_site_disp_m"] <= 1e-3 for v in g3v.values()))
    P = R["random"]; n = len(P["init"])
    c1 = max(np.abs(P["goal_pos"] - P["cap_state_rows"][:, 1:2, :3]).max(), np.abs(P["goal_state_obs"] - P["cap_state_rows"]).max(),
             np.abs(P["goal_pos"][:, 0, :2] - P["cap_pos"][:, 0, :2]).max(),
             np.abs(P["goal_image"].astype(np.int32) - P["cap_media"][:, :P["goal_image"].shape[1]].astype(np.int32)).max())
    crit("C1_evaluator_target_equals_capture", float(c1), "<= 1e-6", c1 <= 1e-6)
    c2 = float(np.abs(P["desired_goal"] - P["reencoded_goal"]).max())
    crit("C2_policy_goal_equals_goal_image_encoding", c2, "<= 1e-4", c2 <= 1e-4)
    qd = np.minimum(np.abs(P["cap_quat"][:, 0] - P["cap_root"][:, 0, 3:7]).max(-1), np.abs(P["cap_quat"][:, 0] + P["cap_root"][:, 0, 3:7]).max(-1))
    yd = np.abs(wrap_angle(yaw_from_quat_xyzw(P["cap_quat"][:, 0]) - yaw_from_quat_xyzw(P["cap_root"][:, 0, 3:7])))
    crit("B1_fp_quat_target_is_captured", dict(max_quat_diff=float(qd.max()), max_dyaw=float(yd.max())), "<= 1e-5 rad, quats equal up to sign",
         float(yd.max()) <= 1e-5 and float(qd.max()) <= 1e-6)
    # C3b homography from the round-1 legacy run
    Lg = g1.load_run(g1.npz_path("legacy2")); mL = g1.moved_stats(Lg); unm = ~mL["moved_cap"]; off = g1.t_centroid_offset()
    c3 = {}
    for v in range(P["goal_image"].shape[1]):
        mLv = np.stack([g1.mask_of(Lg["goal_image"][i, v]) for i in range(len(Lg["init"]))]); aL = mLv.sum((1, 2))
        med = float(np.median(aL[unm])); thr = 0.5 * med
        H_, W_ = mLv.shape[1:]; yy, xx = np.mgrid[:H_, :W_]
        cen = lambda m: np.array([(xx * m).sum() / max(m.sum(), 1), (yy * m).sum() / max(m.sum(), 1)])  # noqa: E731
        wld = lambda x, y, yw: np.array([x + np.cos(yw) * off[0] - np.sin(yw) * off[1], y + np.sin(yw) * off[0] + np.cos(yw) * off[1]])  # noqa: E731
        fit = np.where(unm & (aL >= thr))[0]
        src = np.stack([wld(Lg["cap_pos"][i, 0, 0], Lg["cap_pos"][i, 0, 1], Lg["cap_yaw"][i]) for i in fit])
        dst = np.stack([cen(mLv[i]) for i in fit]); Hm = g1.homography_fit(src, dst)
        rf = np.linalg.norm(g1.homography_apply(Hm, src) - dst, axis=1)
        mPv = np.stack([g1.mask_of(P["goal_image"][i, v]) for i in range(n)]); aP = mPv.sum((1, 2)); ev = np.where(aP >= thr)[0]
        rp = np.linalg.norm(g1.homography_apply(Hm, np.stack([wld(P["cap_pos"][i, 0, 0], P["cap_pos"][i, 0, 1], P["cap_yaw"][i]) for i in ev]))
                            - np.stack([cen(mPv[i]) for i in ev]), axis=1)
        lim = max(2.0, 1.5 * float(np.percentile(rf, 95)))
        c3["view%d" % v] = dict(fit_n=int(len(fit)), fit_p95_px=round(float(np.percentile(rf, 95)), 3), park_non_occluded_frac=round(len(ev) / n, 4),
                                park_p95_px=round(float(np.percentile(rp, 95)), 3), park_max_px=round(float(rp.max()), 3), limit_px=round(lim, 3),
                                median_mask_area_round1=med, median_mask_area_raised=float(np.median(aP)),
                                passed=bool(len(ev) / n >= 0.9 and np.percentile(rp, 95) <= lim))
    crit("C3b_goal_image_shows_captured_pose", c3, "per view >= 90% non-occluded and p95 <= max(2 px, 1.5 x fit p95)", all(x["passed"] for x in c3.values()))
    # D2 required motion (random run)
    qs = [10, 25, 50, 75, 90]

    def cmp(a, b):
        ks = ks_2samp(a, b)
        return dict(ks_p=round(float(ks.pvalue), 4), ks_stat=round(float(ks.statistic), 4),
                    quantile_abs_diff=[round(float(x), 5) for x in np.abs(np.percentile(a, qs) - np.percentile(b, qs))])
    ixy = np.linalg.norm(P["init"][:, 0, :2] - P["start_init"][:, 0, :2], axis=1); iyaw = np.abs(wrap_angle(P["yaw0"] - P["start_yaw"]))
    cxy = np.linalg.norm(P["cap_pos"][:, 0, :2] - P["start_init"][:, 0, :2], axis=1); cyaw = np.abs(wrap_angle(P["cap_yaw"] - P["start_yaw"]))
    dx, dy = cmp(cxy, ixy), cmp(cyaw, iyaw)
    crit("D2_required_motion_vs_intended", dict(d_xy=dx, d_yaw=dy, n=n), "KS p >= 0.05; quantile diff <= 2 mm / 0.02 rad",
         dx["ks_p"] >= 0.05 and dy["ks_p"] >= 0.05 and max(dx["quantile_abs_diff"]) <= 0.002 and max(dy["quantile_abs_diff"]) <= 0.02)
    V["reports"]["goal_scene_arm"] = dict(capture_grip_site_mean=P["cap_ee"].mean(0).round(4).tolist(),
                                          legacy_capture_grip_site_round1=Lg["cap_ee"].mean(0).round(4).tolist(),
                                          goal_state_ee_row_mean=P["goal_state_obs"][:, 0, :3].mean(0).round(4).tolist())
    # ---- gate run
    if collector:
        s = json.load(open(os.path.join(collector, "summary.json"))); d = np.load(os.path.join(collector, "fullpose_sidecar.npz"))
        fs = d["fp_success_t"]; N = len(fs); T = fs.shape[1] - 1
        k150 = int(fs[:, -1].sum()); k100 = int(fs[:, 100].sum())
        crit("E_expert_gate", dict(success_final=k150 / N, k=k150, n=N, T=T, wilson95=g1.wilson(k150, N), clamp_events=s["clamp_events"],
                                   success_at_100=k100 / N, wilson95_at_100=g1.wilson(k100, N)),
             ">= 0.80 at step 150 and clamp_events == 0", bool(k150 / N >= 0.8 and s["clamp_events"] == 0 and T == 150))
        po, gp = d["poses"][:, :, 0], d["goal_pose"][:, 0]
        pe = np.linalg.norm(po[..., :2] - gp[:, None, :2], axis=-1); ye = np.abs(wrap_angle(po[..., 2] - gp[:, None, 2]))
        st_pos, st_yaw = pe[:, 0] <= 0.02, ye[:, 0] < 0.3
        crit("P1_pose_genuinely_required", dict(start_full_pose_frac=float((st_pos & st_yaw).mean())), "<= 0.01", float((st_pos & st_yaw).mean()) <= 0.01,
             report=dict(start_pos_only_frac=float(st_pos.mean()), start_yaw_only_frac=float(st_yaw.mean()),
                         final_fullpose=float(fs[:, -1].mean()), final_pos_only=float((pe[:, -1] <= 0.02).mean()),
                         final_yaw_only=float((ye[:, -1] < 0.3).mean()), final_legacy_orientation=s["legacy_ori_success_final"],
                         pos_only_not_fullpose=int(((pe[:, -1] <= 0.02) & ~fs[:, -1]).sum()), yaw_only_not_fullpose=int(((ye[:, -1] < 0.3) & ~fs[:, -1]).sum())))
        e = np.maximum(pe / 0.02, ye / 0.3); ever = fs[:, 1:].any(1); first = np.where(ever, fs[:, 1:].argmax(1) + 1, -1)
        from fullpose_metric import yaw_from_quat_xyzw as yq  # noqa: F401
        rxy = np.linalg.norm(gp[:, :2] - po[:, 0, :2], axis=1); ryaw = np.abs(wrap_angle(gp[:, 2] - po[:, 0, 2]))
        tert = lambda v: np.digitize(v, np.percentile(v, [100 / 3, 200 / 3]))  # noqa: E731
        ok = fs[:, -1]
        by = {nm: [dict(tertile=k, range=[round(float(v[tert(v) == k].min()), 3), round(float(v[tert(v) == k].max()), 3)],
                        success=round(float(ok[tert(v) == k].mean()), 3), n=int((tert(v) == k).sum())) for k in range(3)]
              for nm, v in (("req_xy", rxy), ("req_yaw", ryaw))}
        # failure classes (diag_gate128 rules, on steps T-20..T)
        tilt, z, ph = d["tilt"][..., 0], d["z"][..., 0], d["phase"]
        import fullpose_expert as fe
        Pi = {p: i for i, p in enumerate(fe.PHASES)}; cls = {}; rows = []
        for i in np.where(~ok)[0]:
            a0 = T - 20; wv = e[i, a0:T + 1]; blocks = [wv[k * 5] - wv[k * 5 + 5] for k in range(4)]
            if (tilt[i] > 0.1).any() or (z[i] < 1.015).any():
                c = "tilt_or_offtable"
            elif (ph[i, a0:T] == Pi["BLOCKED"]).mean() >= 0.25:
                c = "blocked"
            elif e[i, T] <= 0.8 * e[i, a0] and sum(b > 0 for b in blocks) >= 2:
                c = "still_converging"
            elif (wv.max() - wv.min()) >= 0.3 * wv.mean():
                c = "oscillating"
            else:
                c = "stalled"
            cls[c] = cls.get(c, 0) + 1
            row = dict(ep=int(i), cls=c, pos_err_final=round(float(pe[i, -1]), 4), yaw_err_final=round(float(ye[i, -1]), 3),
                       e={t: round(float(e[i, t]), 2) for t in (0, 50, 100, 130, 150)}, max_tilt=round(float(tilt[i].max()), 3),
                       req_xy=round(float(rxy[i]), 3), req_yaw=round(float(ryaw[i]), 3), goal_xy=gp[i, :2].round(3).tolist())
            if "ee_z" in d.files:
                row["ee_z_last20"] = [round(float(d["ee_z"][i, a0:].min()), 4), round(float(d["ee_z"][i, a0:].max()), 4)]
            rows.append(row)
        V["reports"]["E_details"] = dict(
            final_pos_err_median=float(np.median(pe[:, -1])), final_yaw_err_median=float(np.median(ye[:, -1])),
            norm_err_median={t: round(float(np.median(e[:, t])), 3) for t in (0, 50, 100, 150)},
            first_success_step=dict(median=float(np.median(first[ever])), p90=float(np.percentile(first[ever], 90)),
                                    n_first_after_100=int((first[ever] > 100).sum())) if ever.any() else None,
            success_ever=float(ever.mean()), lost_after_success=int((ever & ~ok).sum()),
            contended_chunks=s["contended_chunks"], chunk_status=s["chunk_status"], config=s["config"],
            goal_settle_yaw_shift_max=s["goal_settle_yaw_shift_max"])
        V["reports"]["M1"] = dict(success_by_tertile=by, tilt_events_gt_0p1rad=s["tilt_events_gt_0p1rad"], episodes_with_tilt=int((tilt > 0.1).any(1).sum()),
                                  off_table_events=s["off_table_events"], failure_classes=cls, failures=rows)
        if "ee_z" in d.files:
            V["reports"]["M1"]["ee_z_all_steps"] = dict(min=float(d["ee_z"].min()), median=float(np.median(d["ee_z"])), max=float(d["ee_z"].max()))
        gyq = d["goal_yaw_init_quat"][:, 0]
        V["reports"]["D2_gate_run"] = dict(rotation=cmp(np.abs(wrap_angle(gp[:, 2] - po[:, 0, 2])), np.abs(wrap_angle(gyq - po[:, 0, 2]))),
                                           max_goal_yaw_shift=float(np.abs(wrap_angle(gp[:, 2] - gyq)).max()))
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for k in ("cpu_tests", "gpu_h", "notes", "diagnosis"):
        if k in old:
            V[k] = old[k]
    V["summary"] = {k: c["result"] for k, c in C.items()}
    json.dump(V, open(OUT, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps(V["summary"], indent=1))
    return V


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=("random", "grid")); ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--summarize", action="store_true"); ap.add_argument("--collector", default=None)
    a = ap.parse_args()
    if a.run:
        run(a.run, [int(s) for s in a.seeds.split(",")])
    if a.summarize:
        summarize(a.collector)
