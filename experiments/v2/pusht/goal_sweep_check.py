"""Simulator confirmation of the goal-scene arm sweep (diagnosis only; no env/script edits, no data collection).

Reproduces isaac_env_wrappers.get_random_goal (l.453-467) on the 1T fullPose env built exactly like
collect_fullpose.IsaacAdapter (env_config/push_one_t, numEnvs 16, fullPose=True), but runs the two "move arm back"
steps through a step loop that is a line-for-line copy of IsaacPandaPush.step (isaac_panda_push_env.py:929-984)
with read-only logging after every gym.simulate. Then NSETTLE extra zero-motion steps ([0,0,0,0,0,0,-1]) follow.
Logged per physics step: goal-T xy/z, quaternion yaw, tilt, linear/angular velocity, net contact force on the T,
EE (grip site) xyz, finger-tip xy. Also logged: the pre-sweep sampled goal pose (env.get_init_obj_state_dict(),
the same object as wrapper.goal_obs_dict) and the captured goal (states after step 2, = wrapper goal_pos).

Seeding mimics collect_fullpose: env created, one env.reset() (as the wrapper __init__ does), then
torch/np/random seeded with the batch seed right before the goal construction. The first seed is the smoke16 batch
seed (batch_seed(0, 0)), so the captured goals can be compared with data/smoke16/fullpose_sidecar.npz.

  GPU : goal_sweep_check.py --run   [--seeds 2968811710,1,2] -> results/goal_sweep_check.npz
  CPU : goal_sweep_check.py --summarize                       -> adds key "sim_check" to results/goal_yaw_audit.json
"""
import argparse, json, os, random, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT_NPZ = os.path.join(HERE, "results", "goal_sweep_check.npz")
AUDIT = os.path.join(HERE, "results", "goal_yaw_audit.json")
SMOKE_SEED = 2968811710
NSETTLE = 3


def run(seeds):
    import isaacgym  # noqa: F401
    from isaacgym import gymapi, gymtorch
    import torch, yaml
    from pathlib import Path
    os.chdir(ROOT); sys.path[:0] = [ROOT, HERE]
    from isaac_panda_push_env import IsaacPandaPush
    cdir = "env_config/push_one_t"
    config = yaml.safe_load(Path(f"{cdir}/Config.yaml").read_text())
    cfg = yaml.safe_load(Path(f"{cdir}/IsaacPandaPushConfig.yaml").read_text())
    cfg["env"].update(numObjects=1, numColors=1, numGoalObjects=1, episodeLength=100, numEnvs=16, PushT=True, fullPose=True)
    dev = f"cuda:{config['cudaDevice']}"
    env = IsaacPandaPush(cfg=cfg, rl_device=dev, sim_device=dev, graphics_device_id=config["cudaDevice"], headless=True,
                         virtual_screen_capture=False, force_render=False)
    assert not env.dr_randomizations.get("actions") and not env.dr_randomizations.get("observations")
    gym, sim, nE = env.gym, env.sim, env.num_envs
    t_body = gym.find_actor_rigid_body_index(env.envs[0], env._obj_id_dict["cube1"], "t_block", gymapi.DOMAIN_ENV)
    try:
        cf = gymtorch.wrap_tensor(gym.acquire_net_contact_force_tensor(sim)).view(nE, -1, 3)
    except Exception as exc:  # noqa: BLE001
        print("no contact tensor:", exc); cf = None
    n_sub = int(env.control_timestep / env.sim_timestep)
    print("physics steps per env.step:", n_sub, "T body index", t_body, flush=True)

    def snap(rec, stage):
        gym.refresh_actor_root_state_tensor(sim); gym.refresh_rigid_body_state_tensor(sim)
        s = env._obj_state_dict["cube1"].detach().cpu().numpy().astype(np.float64)
        rec["stage"].append(stage); rec["root"].append(s)
        rec["ee"].append(env._eef_state[:, :3].cpu().numpy().astype(np.float64))
        rec["lf"].append(env._eef_lf_state[:, :3].cpu().numpy().astype(np.float64))
        rec["rf"].append(env._eef_rf_state[:, :3].cpu().numpy().astype(np.float64))
        if cf is not None:
            gym.refresh_net_contact_force_tensor(sim)
            rec["fT"].append(cf[:, t_body].cpu().numpy().astype(np.float64))
        else:
            rec["fT"].append(np.full((nE, 3), np.nan))

    def logged_step(actions, rec, stage):
        # == IsaacPandaPush.step (isaac_panda_push_env.py:929-984) + read-only snapshots after each simulate
        action_tensor = torch.clamp(actions, -env.clip_actions, env.clip_actions)
        env.pre_physics_step(action_tensor)
        for _ in range(n_sub):
            env._refresh()
            u_arm = env.controller.compute_control(env.get_control_dict())
            env._arm_control[:, :] = u_arm
            gym.set_dof_actuation_force_tensor(sim, gymtorch.unwrap_tensor(env._effort_control))
            gym.simulate(sim)
            snap(rec, stage)
        if env.viewer is None:
            gym.fetch_results(sim, True); gym.step_graphics(sim)
        env.post_physics_step()

    env.reset()  # as IsaacPandaPushGoalSB3Wrapper.__init__ (isaac_env_wrappers.py:94)
    out = {}
    back = torch.tensor([-1, 0, 0, 0, 0, 0, -1], device=env.device).unsqueeze(0).expand(nE, -1).float()
    hold = torch.tensor([0, 0, 0, 0, 0, 0, -1], device=env.device).unsqueeze(0).expand(nE, -1).float()
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd % (1 << 32)); random.seed(sd)
        rec = {k: [] for k in ("stage", "root", "ee", "lf", "rf", "fT")}
        env.goal_reset = True
        env.reset()                                            # 1 simulate (isaac_panda_push_env.py:675)
        init = env.get_init_obj_state_dict()["cube1"].cpu().numpy().astype(np.float64)   # == wrapper.goal_obs_dict
        snap(rec, 0)
        env.goal_reset = False
        logged_step(back, rec, 1)
        logged_step(back, rec, 2)
        cap_pos = env.states["cube1_pos"].cpu().numpy().astype(np.float64)
        cap_aa = env.states["cube1_ori"].cpu().numpy().astype(np.float64)
        cap_quat = env.states["cube1_quat"].cpu().numpy().astype(np.float64)
        cap_ee = env.states["eef_pos"].cpu().numpy().astype(np.float64)
        cap_ee_aa = env.states["eef_ori"].cpu().numpy().astype(np.float64)
        for k in range(NSETTLE):
            logged_step(hold, rec, 3 + k)
        p = "s%d_" % sd
        out.update({p + "stage": np.array(rec["stage"]), p + "root": np.stack(rec["root"], 1), p + "ee": np.stack(rec["ee"], 1),
                    p + "lf": np.stack(rec["lf"], 1), p + "rf": np.stack(rec["rf"], 1), p + "fT": np.stack(rec["fT"], 1),
                    p + "init": init, p + "cap_pos": cap_pos, p + "cap_aa": cap_aa, p + "cap_quat": cap_quat,
                    p + "cap_ee": cap_ee, p + "cap_ee_aa": cap_ee_aa})
        print("seed", sd, "done", flush=True)
    out["seeds"] = np.array(seeds, np.int64); out["n_sub"] = np.array(n_sub)
    out["table_z"] = np.array(float(env._table_surface_pos[2]))
    np.savez_compressed(OUT_NPZ, **out)
    print("wrote", OUT_NPZ, flush=True)


# ----------------------------------------------------------------------------- CPU summary
def summarize():
    sys.path.insert(0, HERE)
    from fullpose_metric import t_convex_parts, wrap_angle, yaw_from_quat_xyzw
    from collect_fullpose import tilt_from_quat_xyzw
    d = np.load(OUT_NPZ)
    parts = t_convex_parts()

    def ee_to_T(ee, x, y, yaw):
        """Distance from a point to the T footprint (0 inside)."""
        c, s = np.cos(yaw), np.sin(yaw); q = np.array([[c, s], [-s, c]]) @ (ee - [x, y])   # into body frame
        best = np.inf
        for P in parts:
            lo, hi = P.min(0), P.max(0)
            dd = np.maximum(np.maximum(lo - q, q - hi), 0)
            best = min(best, float(np.linalg.norm(dd)))
        return best

    smoke = np.load(os.path.join(HERE, "data", "smoke16", "fullpose_sidecar.npz"))
    res = dict(script="experiments/v2/pusht/goal_sweep_check.py", npz="experiments/v2/pusht/results/goal_sweep_check.npz",
               protocol="1T fullPose env (push_one_t, 16 envs); goal reset + 1 simulate (stage 0), two -x move-back steps "
                        "(stages 1-2, %d physics steps each; capture after stage 2 = wrapper goal), %d zero-motion settle "
                        "steps (stages 3..). Logging is read-only inside a copy of IsaacPandaPush.step." % (int(d["n_sub"]), NSETTLE),
               moved_threshold=dict(xy_m=1e-3, yaw_rad=0.01), seeds={})
    allrows = []
    for sd in d["seeds"]:
        p = "s%d_" % sd
        st, root, ee = d[p + "stage"], d[p + "root"], d[p + "ee"]            # root (nE, S, 13)
        init = d[p + "init"]
        yaw = yaw_from_quat_xyzw(root[..., 3:7]); tilt = tilt_from_quat_xyzw(root[..., 3:7])
        yaw0 = yaw_from_quat_xyzw(init[:, 3:7])
        cap_yaw = yaw_from_quat_xyzw(d[p + "cap_quat"])
        fT = d[p + "fT"]; fxy = np.linalg.norm(fT[..., :2], axis=-1)
        rows = []
        for e in range(root.shape[0]):
            dist = np.array([ee_to_T(ee[e, k, :2], root[e, k, 0], root[e, k, 1], yaw[e, k]) for k in range(len(st))])
            def stage_delta(s):
                k = np.where(st == s)[0][-1]
                return dict(dxy=round(float(np.linalg.norm(root[e, k, :2] - init[e, :2])), 4),
                            dyaw=round(float(wrap_angle(yaw[e, k] - yaw0[e])), 4), tilt=round(float(tilt[e, k]), 4))
            cap_k = np.where(st == 2)[0][-1]
            settle_k = len(st) - 1
            sweep = (st >= 1) & (st <= 2)
            moving = np.linalg.norm(root[e, :, 7:10], axis=-1) > 1e-3
            first_move = int(np.argmax((np.linalg.norm(root[e, :, :2] - init[e, :2], axis=-1) > 1e-3)
                                       | (np.abs(wrap_angle(yaw[e] - yaw0[e])) > 0.01))) if True else -1
            moved = bool(np.linalg.norm(d[p + "cap_pos"][e, :2] - init[e, :2]) > 1e-3 or abs(wrap_angle(cap_yaw[e] - yaw0[e])) > 0.01)
            r = dict(env=e, moved_by_capture=moved,
                     init_pose=[round(float(init[e, 0]), 4), round(float(init[e, 1]), 4), round(float(yaw0[e]), 4)],
                     captured_pose=[round(float(d[p + "cap_pos"][e, 0]), 4), round(float(d[p + "cap_pos"][e, 1]), 4), round(float(cap_yaw[e]), 4)],
                     captured_aa_z=round(float(d[p + "cap_aa"][e, 2]), 4),
                     after_reset=stage_delta(0), after_step1=stage_delta(1), after_step2_capture=stage_delta(2),
                     after_settle=stage_delta(int(st.max())),
                     settle_motion_after_capture=dict(
                         dxy=round(float(np.linalg.norm(root[e, settle_k, :2] - root[e, cap_k, :2])), 4),
                         dyaw=round(float(wrap_angle(yaw[e, settle_k] - yaw[e, cap_k])), 4)),
                     lin_speed_at_capture=round(float(np.linalg.norm(root[e, cap_k, 7:10])), 4),
                     ang_speed_z_at_capture=round(float(root[e, cap_k, 12]), 4),
                     min_ee_to_T_during_sweep_m=round(float(dist[sweep].min()), 4),
                     min_ee_to_T_after_reset_m=round(float(dist[st == 0].min()), 4),
                     first_motion_physics_step=(first_move if moved else None),
                     ee_to_T_at_first_motion_m=(round(float(dist[first_move]), 4) if moved else None),
                     max_T_lateral_contact_force_sweep_N=round(float(np.nanmax(fxy[e, sweep])), 3),
                     max_T_tilt_sweep=round(float(tilt[e, sweep].max()), 4),
                     min_T_z_minus_table=round(float(root[e, :, 2].min() - float(d["table_z"])), 4),
                     captured_ee_xy=[round(float(v), 4) for v in d[p + "cap_ee"][e, :2]],
                     captured_ee_aa_z=round(float(d[p + "cap_ee_aa"][e, 2]), 4))
            if int(sd) == SMOKE_SEED:
                r["smoke16_goal_pose"] = smoke["goal_pose"][e, 0].round(4).tolist()
                r["smoke16_match_xy_m"] = round(float(np.linalg.norm(smoke["goal_pose"][e, 0, :2] - d[p + "cap_pos"][e, :2])), 5)
                r["smoke16_match_yaw"] = round(float(abs(wrap_angle(smoke["goal_pose"][e, 0, 2] - d[p + "cap_aa"][e, 2]))), 5)
            rows.append(r); allrows.append(r)
        mv = [r for r in rows if r["moved_by_capture"]]
        res["seeds"][str(int(sd))] = dict(
            smoke16=bool(int(sd) == SMOKE_SEED), moved_envs=[r["env"] for r in mv],
            moved_min_ee_to_T_during_sweep_m=[r["min_ee_to_T_during_sweep_m"] for r in mv],
            unmoved_min_ee_to_T_during_sweep_min_m=min([r["min_ee_to_T_during_sweep_m"] for r in rows if not r["moved_by_capture"]], default=None),
            rows=rows)
    mv = [r for r in allrows if r["moved_by_capture"]]; st_ = [r for r in allrows if not r["moved_by_capture"]]
    res["pooled"] = dict(
        n_envs=len(allrows), n_moved=len(mv),
        moved_after_reset_only=sum(r["after_reset"]["dxy"] > 1e-3 or abs(r["after_reset"]["dyaw"]) > 0.01 for r in allrows),
        moved_max_min_ee_to_T_sweep_m=max([r["min_ee_to_T_during_sweep_m"] for r in mv], default=None),
        unmoved_min_min_ee_to_T_sweep_m=min([r["min_ee_to_T_during_sweep_m"] for r in st_], default=None),
        moved_still_moving_at_capture=sum(r["lin_speed_at_capture"] > 1e-3 or abs(r["ang_speed_z_at_capture"]) > 0.01 for r in mv),
        moved_max_post_capture_settle_dxy_m=max([r["settle_motion_after_capture"]["dxy"] for r in mv], default=None),
        moved_max_post_capture_settle_dyaw=max([abs(r["settle_motion_after_capture"]["dyaw"]) for r in mv], default=None),
        unmoved_max_post_capture_settle_dyaw=max([abs(r["settle_motion_after_capture"]["dyaw"]) for r in st_], default=None),
        moved_xy_disp_m=[r["after_step2_capture"]["dxy"] for r in mv],
        moved_yaw_disp=[r["after_step2_capture"]["dyaw"] for r in mv])
    if str(SMOKE_SEED) in res["seeds"]:
        rr = res["seeds"][str(SMOKE_SEED)]["rows"]
        res["smoke16_reproduction"] = dict(max_xy_err_m=max(r["smoke16_match_xy_m"] for r in rr),
                                           max_yaw_err=max(r["smoke16_match_yaw"] for r in rr))
    a = json.load(open(AUDIT))
    a["sim_check"] = res
    json.dump(a, open(AUDIT, "w"), indent=1)
    print(json.dumps(res["pooled"], indent=1)); print(json.dumps(res.get("smoke16_reproduction")))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true"); ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--seeds", default="%d,1,2" % SMOKE_SEED)
    a = ap.parse_args()
    if a.run:
        run([int(s) for s in a.seeds.split(",")])
    if a.summarize:
        summarize()
