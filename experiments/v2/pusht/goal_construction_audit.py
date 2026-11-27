"""Task-5 audit (REPORT ONLY; gates_goalfix.json audit_task5_report_only): how often do goal objects move during goal
construction in the other configurations? No benchmark semantics are changed; every config runs the repo code with
its legacy defaults unless the config name says park.

Goal construction is the real IsaacPandaPushGoalSB3Wrapper.get_random_goal / get_set_goal, called unbound on a thin
namespace (env, device) so no DLP model is needed. A read-only wrapper on env.step snapshots the object states at
the first move-back step (= after the reset's single simulate) to separate motion at reset (spawn overlap) from
motion during the arm sweep. Compared: sampled / set goal state (wrapper.goal_obs_dict) -> after reset -> captured.

  GPU: goal_construction_audit.py --config NAME [--seeds 9301,9302,9303,9304]  -> results/goal_audit_<NAME>.npz
  CPU: goal_construction_audit.py --summarize -> results/goal_construction_audit_other.json
Configs: t3_c3, t3_c1, t1_legacy, t1_fp_setgoal, t3_c3_setgoal, cubes3, cubes3_setgoal_rep0, t3_c3_park,
         t3_c3_raised, cubes3_raised, cubes3_setgoal_rep0_raised (round 2)
"""
import argparse, json, os, pickle, random, sys, types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "goal_construction_audit_other.json")
SEEDS = [9301, 9302, 9303, 9304]
REP0 = os.path.join(ROOT, "experiments/isaacgym_episode_sets/replicate0_n96.pkl")
CONFIGS = {
    "t3_c3": dict(dir="env_config/push_n_t", env=dict(numObjects=3, numColors=3, numGoalObjects=3, episodeLength=150, PushT=True), path="random",
                  desc="3T push_n_t legacy (fullPose off), colors 3 = primary eval_fullpose / training-data distribution"),
    "t3_c1": dict(dir="env_config/push_n_t", env=dict(numObjects=3, numColors=1, numGoalObjects=1, episodeLength=150, PushT=True), path="random",
                  desc="3T push_n_t legacy, colors 1 = README orientation-only eval mode (1 goal T placed, 2 at the zeros state)"),
    "t1_legacy": dict(dir="env_config/push_one_t", env=dict(numObjects=1, numColors=1, numGoalObjects=1, episodeLength=50, PushT=True), path="random",
                      desc="1T push_one_t orientation-only legacy (fullPose off; the ecdiffuser-data/push_t/1T config)"),
    "t1_fp_setgoal": dict(dir="env_config/push_one_t", env=dict(numObjects=1, numColors=1, numGoalObjects=1, episodeLength=100, PushT=True, fullPose=True),
                          path="set_from_random_xyyaw", desc="get_set_goal on the 1T fullPose env with (x, y, yaw) goals taken from a random goal sample"),
    "t3_c3_setgoal": dict(dir="env_config/push_n_t", env=dict(numObjects=3, numColors=3, numGoalObjects=3, episodeLength=150, PushT=True),
                          path="set_from_random_xy", desc="get_set_goal on 3T legacy with xy goals (legacy semantics: quaternion inherited from the previous start reset)"),
    "cubes3": dict(dir="env_config/generalization_num_cubes", env=dict(numObjects=3, episodeLength=100), path="random",
                   desc="EXTRA: 3C cubes (isaacgym_control canonical config), get_random_goal"),
    "cubes3_setgoal_rep0": dict(dir="env_config/generalization_num_cubes", env=dict(numObjects=3, episodeLength=100), path="episode_set",
                                desc="EXTRA: 3C cubes get_set_goal on the canonical fixed set experiments/isaacgym_episode_sets/replicate0_n96.pkl"),
    "t3_c3_raised": dict(dir="env_config/push_n_t", env=dict(numObjects=3, numColors=3, numGoalObjects=3, episodeLength=150, PushT=True, goalArmPark="raised"),
                         path="random", desc="EXTRA round 2: opt-in goalArmPark='raised' on 3T colors 3 (report only)"),
    "cubes3_raised": dict(dir="env_config/generalization_num_cubes", env=dict(numObjects=3, episodeLength=100, goalArmPark="raised"), path="random",
                          desc="EXTRA round 2: opt-in goalArmPark='raised' on 3C cubes (report only)"),
    "cubes3_setgoal_rep0_raised": dict(dir="env_config/generalization_num_cubes", env=dict(numObjects=3, episodeLength=100, goalArmPark="raised"),
                                       path="episode_set", desc="EXTRA round 2: goalArmPark='raised' on the canonical replicate0_n96 goals (report only)"),
    "t3_c3_park": dict(dir="env_config/push_n_t", env=dict(numObjects=3, numColors=3, numGoalObjects=3, episodeLength=150, PushT=True, goalArmPark=True),
                       path="random", desc="EXTRA: opt-in goalArmPark=True on 3T colors 3 (report only)"),
}


def run(name, seeds):
    import isaacgym  # noqa: F401
    import torch, yaml
    from pathlib import Path
    os.chdir(ROOT); sys.path[:0] = [ROOT, HERE]
    from isaac_panda_push_env import IsaacPandaPush
    from isaac_env_wrappers import IsaacPandaPushGoalSB3Wrapper as W
    c = CONFIGS[name]
    config = yaml.safe_load(Path(f"{c['dir']}/Config.yaml").read_text())
    cfg = yaml.safe_load(Path(f"{c['dir']}/IsaacPandaPushConfig.yaml").read_text())
    cfg["env"].update(numEnvs=16, **c["env"])
    dev = f"cuda:{config['cudaDevice']}"
    env = IsaacPandaPush(cfg=cfg, rl_device=dev, sim_device=dev, graphics_device_id=config["cudaDevice"], headless=True,
                         virtual_screen_capture=False, force_render=False)
    keys = list(env._obj_state_dict.keys()); nE = env.num_envs
    ng = env.num_goal_objects if env.push_t else env.num_objects
    ns = types.SimpleNamespace(env=env, device=env.device)
    snap = {}
    orig_step = env.step

    def step(a):
        if snap.get("arm"):
            env.gym.refresh_actor_root_state_tensor(env.sim)
            snap["after_reset"] = np.stack([env._obj_state_dict[k].detach().cpu().numpy() for k in keys], 1).astype(np.float64)
            snap["arm"] = False
        return orig_step(a)
    env.step = step
    if hasattr(env, "goal_park_hold"):
        orig_hold = env.goal_park_hold

        def hold():
            if snap.get("arm"):
                env.gym.refresh_actor_root_state_tensor(env.sim)
                snap["after_reset"] = np.stack([env._obj_state_dict[k].detach().cpu().numpy() for k in keys], 1).astype(np.float64)
                snap["arm"] = False
            return orig_hold()
        env.goal_park_hold = hold

    def goal(set_states=None):
        snap["arm"] = True
        if set_states is None:
            W.get_random_goal(ns)
        else:
            W.get_set_goal(ns, set_states)
        sampled = np.stack([ns.goal_obs_dict[k].detach().cpu().numpy() for k in keys], 1).astype(np.float64)
        cap = np.stack([np.concatenate([env.states[f"{k}_pos"].cpu().numpy(), env.states[f"{k}_quat"].cpu().numpy()], -1) for k in keys], 1)
        return dict(sampled=sampled, after_reset=snap["after_reset"], captured=cap.astype(np.float64),
                    ee=env.states["eef_pos"].cpu().numpy().astype(np.float64))

    env.reset()   # as the wrapper __init__
    recs = []
    if c["path"] == "episode_set":
        es = pickle.load(open(REP0, "rb")); assert list(es["keys"]) == keys, (es["keys"], keys)
        torch.manual_seed(seeds[0]); np.random.seed(seeds[0]); random.seed(seeds[0])
        for b in range(0, len(es["goal"]), nE):
            g = es["goal"][b:b + nE]; ini = es["init"][b:b + nE]
            assert len(g) == nE
            recs.append(goal({k: np.ascontiguousarray(g[:, i]) for i, k in enumerate(keys)}))
            env.reset(set_init_states={k: np.ascontiguousarray(ini[:, i]) for i, k in enumerate(keys)})
    else:
        for sd in seeds:
            torch.manual_seed(sd); np.random.seed(sd % (1 << 32)); random.seed(sd)
            if c["path"] == "random":
                recs.append(goal()); env.reset()
            else:
                r0 = goal(); env.reset()                           # random goal sample, then a start reset (as the wrapper)
                from fullpose_metric import yaw_from_quat_xyzw
                if c["path"] == "set_from_random_xyyaw":
                    st = {k: np.c_[r0["sampled"][:, i, :2], yaw_from_quat_xyzw(r0["sampled"][:, i, 3:7])].astype(np.float32) for i, k in enumerate(keys)}
                else:
                    st = {k: r0["sampled"][:, i, :2].astype(np.float32) for i, k in enumerate(keys)}
                r = goal(st); r["requested"] = np.stack([st[k] for k in keys], 1).astype(np.float64)
                recs.append(r); env.reset()
    out = {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}
    out.update(n_goal=np.array(ng), push_t=np.array(bool(env.push_t)), table_z=np.array(float(env._table_surface_pos[2])),
               goal_arm_park=np.array(bool(getattr(env, "goal_arm_park", False))), full_pose=np.array(bool(env.full_pose)))
    np.savez_compressed(os.path.join(RES, "goal_audit_%s.npz" % name), **out)
    print("wrote", name, {k: v.shape for k, v in out.items()}, flush=True)


def summarize():
    sys.path.insert(0, HERE)
    from fullpose_metric import wrap_angle, yaw_from_quat_xyzw
    res = dict(scope="REPORT ONLY (gates_goalfix.json audit_task5_report_only); defaults unchanged",
               script="experiments/v2/pusht/goal_construction_audit.py",
               rule="moved = |dxy| >= 1 mm or |dyaw| >= 0.01 rad (T) / |dxy| >= 1 mm (cubes), goal objects only; "
                    "at_reset = sampled -> after the reset's simulate (spawn overlap / settling), during_sweep = after reset -> captured",
               seeds=SEEDS, configs={})
    for name, c in CONFIGS.items():
        p = os.path.join(RES, "goal_audit_%s.npz" % name)
        if not os.path.exists(p):
            res["configs"][name] = dict(desc=c["desc"], status="not run"); continue
        d = np.load(p); ng, pt = int(d["n_goal"]), bool(d["push_t"])
        s, a, cp = d["sampled"][:, :ng], d["after_reset"][:, :ng], d["captured"][:, :ng]

        def mv(x, y):
            dxy = np.linalg.norm(x[..., :2] - y[..., :2], axis=-1)
            dyaw = np.abs(wrap_angle(yaw_from_quat_xyzw(x[..., 3:7]) - yaw_from_quat_xyzw(y[..., 3:7])))
            m = (dxy >= 1e-3) | ((dyaw >= 0.01) if pt else False)
            return dxy, dyaw, m
        dxy_r, dyaw_r, m_r = mv(a, s); dxy_s, dyaw_s, m_s = mv(cp, a); dxy_t, dyaw_t, m_t = mv(cp, s)
        n = len(s)
        r = dict(desc=c["desc"], n_placements=n, n_goal_objects=ng, goal_arm_park=bool(d["goal_arm_park"]), full_pose=bool(d["full_pose"]),
                 placements_moved_total=int(m_t.any(1).sum()), frac_moved_total=round(float(m_t.any(1).mean()), 4),
                 placements_moved_at_reset=int(m_r.any(1).sum()), placements_moved_during_sweep=int(m_s.any(1).sum()),
                 objects_moved_total=int(m_t.sum()), n_objects=int(m_t.size),
                 moved_dxy_m=dict(median=round(float(np.median(dxy_t[m_t])), 4), max=round(float(dxy_t[m_t].max()), 4)) if m_t.any() else None,
                 moved_dyaw_rad=dict(median=round(float(np.median(dyaw_t[m_t])), 4), max=round(float(dyaw_t[m_t].max()), 4)) if (m_t.any() and pt) else None)
        if "requested" in d.files:
            rq = d["requested"][:, :ng]
            r["set_vs_requested_max_dxy_m"] = round(float(np.linalg.norm(s[..., :2] - rq[..., :2], axis=-1).max()), 6)
            if rq.shape[-1] >= 3:
                r["set_vs_requested_max_dyaw"] = round(float(np.abs(wrap_angle(yaw_from_quat_xyzw(s[..., 3:7]) - rq[..., 2])).max()), 6)
        res["configs"][name] = r
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps({k: (v.get("placements_moved_total"), v.get("n_placements"), v.get("placements_moved_at_reset"),
                          v.get("placements_moved_during_sweep")) for k, v in res["configs"].items()}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS)); ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.config:
        run(a.config, [int(s) for s in a.seeds.split(",")])
    if a.summarize:
        summarize()
