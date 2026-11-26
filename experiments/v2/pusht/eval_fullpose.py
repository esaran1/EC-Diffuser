"""Full-pose evaluation of the shipped EC-Diffuser PushT checkpoint (PROPOSAL; GPU + Isaac Gym; NOT run by the audit).

Same protocol as experiments/v2/official_eval.py (= diffuser/eval_utils.evaluate_policy semantics: env-sampled random
scenes, 16 envs, GoalConditionedPolicy, scored at the final step) with the PushT settings of
diffuser/config/plan_pandapush_pint.py mode 'dlp_pusht' (env_config/push_n_t, GaussianDiffusion T=5, H=5,
override dataset ecdiffuser-data/push_t/3T). Per episode it records, at the final step:
  legacy   : goal_success_frac == 1                         (orientation only, isaac_env_wrappers.check_success)
  fullpose : wrapper.fullpose_success_frac == 1             (additive hook: pos <= 0.02 m & yaw < 0.3, clamp = fail)
  fp_quat  : same thresholds from the unclamped quaternions: env.states[*_quat] at the final step vs the goal quaternion
             read from env.states right after the goal scene is CAPTURED (goal_capture.py hook; the scene that the goal
             image / DLP goal / goal_pos show). Changed 2026-11-26 (gates_goalfix.json, criterion B): it used to be scored
             against wrapper.goal_obs_dict, the SAMPLED pre-sweep state, which differs whenever the 'move arm back'
             steps knock the goal T (results/goal_yaw_audit.json sim_check). That old score is kept as
  fp_quat_presweep_legacy (documented legacy column; results/pusht3T_c3.json predates the change: its fp_quat is this).
  tiers    : fullpose_metric grid (0.0495 m / 0.3 rad, 0.01 m / 0.1 rad), per-T pos/yaw errors, ever-fullpose.
--colors 3 (primary): numColors = numGoalObjects = 3, every T has its own goal (the 3T training-data distribution).
--colors 1 (README mode): one goal pose tiled over all Ts -> full pose infeasible for n > 1; legacy number only.
Usage: eval_fullpose.py --tag pusht3T_c3 [--colors 3] [--num_entity 3] [--episode_length 150] [--seeds 0,1,2]
"""
import argparse, json, os, random, sys, time
import isaacgym  # noqa: F401
import numpy as np
import torch

ROOT = "/home/jren313/EC-Diffuser-1"; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(ROOT, "experiments/scripts"), os.path.join(ROOT, "diffuser"), ROOT]
import diffuser.utils as utils  # noqa: E402
from diffuser.eval_utils import setup_isaac_env  # noqa: E402
from isaacgym_control import Args  # noqa: E402
from fullpose_metric import fullpose_success, yaw_from_quat_xyzw, yaw_from_state_aa_z  # noqa: E402
import goal_capture  # noqa: E402

LOADBASE, LOADPATH = "ecdiffuser-data/pretrained_models", "diffusion/PushT_3C_dlp_pintlarge_H5_T5"
DATASET = "ecdiffuser-data/push_t/3T/panda_push_replay_buffer_dlp.pkl"


def fp_quat_scores(pos, yaw_now, gpos, goal_quat_captured, goal_quat_presweep):
    """fp_quat (vs the captured goal quaternion) and the legacy pre-sweep column. pos/gpos (n, k, >=2)."""
    return (fullpose_success(pos[..., :2], yaw_now, gpos[..., :2], yaw_from_quat_xyzw(goal_quat_captured)),
            fullpose_success(pos[..., :2], yaw_now, gpos[..., :2], yaw_from_quat_xyzw(goal_quat_presweep)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--episodes", type=int, default=96); ap.add_argument("--colors", type=int, default=3)
    ap.add_argument("--num_entity", type=int, default=3); ap.add_argument("--episode_length", type=int, default=150)
    ap.add_argument("--epoch", default="latest")
    a = ap.parse_args(); os.chdir(ROOT)
    args = Args(); args.env_config_dir = "env_config/push_n_t"; args.push_t = True; args.num_entity = a.num_entity
    args.push_t_num_color = a.colors; args.max_episode_length = a.episode_length
    utils.set_global_device(args.device)
    env = setup_isaac_env(args); env.horizon = args.max_episode_length
    goal_capture.install(env)   # read-only: records the captured goal quaternions after every goal construction
    exp = utils.load_diffusion(LOADBASE, args.dataset, LOADPATH, epoch=a.epoch, seed=args.seed, is_diffusion=True,
                               override_dataset_path=DATASET)
    diff = exp.ema; diff.eval()
    policy = utils.Config("sampling.GoalConditionedPolicy", diffusion_model=diff, normalizer=exp.dataset.normalizer,
                          preprocess_fns=[], verbose=False, horizon=args.horizon)()
    keys = list(env.env._obj_state_dict.keys())
    out = dict(tag=a.tag, loadpath=LOADPATH, epoch=str(exp.epoch), colors=a.colors, num_entity=a.num_entity,
               episode_length=int(env.horizon), num_envs=env.num_envs, fullpose_valid=bool(a.colors == a.num_entity),
               protocol="official_evaluate_policy+fixed_seed+fullpose", runs={},
               fp_quat_definition="goal quaternion captured after goal construction (goal_capture.py); "
                                  "fp_quat_presweep_legacy = old definition (wrapper.goal_obs_dict, pre-sweep)")
    for sd in [int(s) for s in a.seeds.split(",")]:
        torch.manual_seed(sd); np.random.seed(sd); random.seed(sd); R = []; t0 = time.time()
        for _ in range(a.episodes // env.num_envs):
            obs = env.reset(); ever = np.zeros(env.num_envs, bool)
            gq = goal_capture.goal_quats(env, env.num_goal_objects, "captured")
            gq_old = goal_capture.goal_quats(env, env.num_goal_objects, "presweep_legacy")
            for t in range(env.horizon):
                o = obs["achieved_goal"].reshape(env.num_envs, -1); g = obs["desired_goal"].reshape(env.num_envs, -1)
                with torch.no_grad():
                    _, samples = policy({0: o, args.horizon - 1: g}, batch_size=1, verbose=False)
                obs, _, _, infos = env.step(samples.actions[:, 0])
                ever |= np.asarray(env.fullpose_success_frac) == 1
            pos = np.stack([i["position"] for i in infos]); gpos = np.stack([i["goal_pos"] for i in infos])
            if gpos.shape[1] < pos.shape[1]:
                gpos = np.tile(gpos, (1, int(np.ceil(pos.shape[1] / gpos.shape[1])), 1))[:, :pos.shape[1]]
                gq = np.tile(gq, (1, int(np.ceil(pos.shape[1] / gq.shape[1])), 1))[:, :pos.shape[1]]
                gq_old = np.tile(gq_old, (1, int(np.ceil(pos.shape[1] / gq_old.shape[1])), 1))[:, :pos.shape[1]]
            ya, va = yaw_from_state_aa_z(pos[..., 2]); yg, vg = yaw_from_state_aa_z(gpos[..., 2])
            yq = yaw_from_quat_xyzw(np.stack([env.env.states[f"{k}_quat"].cpu().numpy() for k in keys], 1))
            fq, fq_old = fp_quat_scores(pos, yq, gpos, gq, gq_old)
            tiers = {f"{p}_{y}": fullpose_success(pos[..., :2], ya, gpos[..., :2], yg, p, y, valid=va & vg)["success"]
                     for p, y in ((0.02, 0.3), (0.0495, 0.3), (0.01, 0.1))}
            for e in range(env.num_envs):
                R.append(dict(legacy=int(infos[e]["goal_success_frac"] == 1),
                              fullpose=int(env.fullpose_success_frac[e] == 1), fp_quat=int(fq["success"][e]),
                              fp_quat_presweep_legacy=int(fq_old["success"][e]),
                              ever_fullpose=int(ever[e]), **{"tier_" + k: int(v[e]) for k, v in tiers.items()},
                              pos_err=fq["pos_err"][e].round(4).tolist(), yaw_err_quat=fq["yaw_err"][e].round(4).tolist(),
                              yaw_clamped=(~va[e]).tolist()))
        summ = {k: float(np.mean([r[k] for r in R])) for k in R[0] if isinstance(R[0][k], int)}
        out["runs"][str(sd)] = dict(n=len(R), wall_s=time.time() - t0, **summ, per_episode=R)
        print(a.tag, "seed", sd, json.dumps(summ), flush=True)
    allR = [r for v in out["runs"].values() for r in v["per_episode"]]
    out["pooled"] = {k: float(np.mean([r[k] for r in allR])) for k in allR[0] if isinstance(allR[0][k], int)}
    out["n_pooled"] = len(allR)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "%s.json" % a.tag), "w"), indent=1)
    print("POOLED", a.tag, json.dumps(out["pooled"]))


if __name__ == "__main__":
    main()
