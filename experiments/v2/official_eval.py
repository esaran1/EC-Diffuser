"""Official-compatible EC-Diffuser evaluation (diffuser/eval_utils.evaluate_policy semantics).

Random scenarios sampled by the env itself (env.reset() without set states),
cube colors drawn by the env once per batch reset, 16 envs (shipped layout),
GoalConditionedPolicy, success = env goal_success_frac == 1 at the final step
(scored against the rendered goal, env.goal_pos). Only addition: a fixed eval
seed per run (torch/numpy/random) so a run is reproducible.
Usage: official_eval.py --loadpath canon/seed42 --epoch 400000 --seeds 0,1,2 [--nfe 4] [--episodes 96]
"""
import argparse, hashlib, json, os, random, sys, time
import isaacgym  # noqa: F401
import numpy as np
import torch

ROOT = "/home/jren313/EC-Diffuser-1"; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(ROOT, "experiments/scripts"), os.path.join(ROOT, "diffuser"), ROOT]
import diffuser.utils as utils  # noqa: E402
from diffuser.eval_utils import setup_isaac_env  # noqa: E402
from diffuser.configuration import flow_sampling_kwargs  # noqa: E402
from isaacgym_control import Args  # noqa: E402
DATASET = "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loadpath", required=True); ap.add_argument("--epoch", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--nfe", type=int, default=4); ap.add_argument("--episodes", type=int, default=96)
    ap.add_argument("--num_entity", type=int, default=3)
    a = ap.parse_args(); os.chdir(ROOT)
    args = Args(); utils.set_global_device(args.device); args.num_entity = a.num_entity
    env = setup_isaac_env(args); env.horizon = args.max_episode_length
    exp = utils.load_diffusion("data", args.dataset, a.loadpath, epoch=a.epoch, seed=args.seed,
                               is_diffusion=True, override_dataset_path=DATASET)
    diff = exp.ema; diff.eval()
    policy = utils.Config("sampling.GoalConditionedPolicy", diffusion_model=diff, normalizer=exp.dataset.normalizer,
                          preprocess_fns=[], verbose=False, horizon=args.horizon,
                          **flow_sampling_kwargs(diff, a.nfe))()
    ck = os.path.realpath(os.path.join(ROOT, "data", args.dataset, a.loadpath, "state_%s.pt" % a.epoch))
    sha = hashlib.sha256(open(ck, "rb").read()).hexdigest()
    out = dict(tag=a.tag, loadpath=a.loadpath, epoch=a.epoch, ckpt_sha256=sha, nfe=a.nfe, num_entity=a.num_entity,
               num_envs=env.num_envs, episode_length=int(env.horizon), protocol="official_evaluate_policy+fixed_seed",
               runs={})
    for sd in [int(s) for s in a.seeds.split(",")]:
        torch.manual_seed(sd); np.random.seed(sd); random.seed(sd)
        succ, t0 = [], time.time()
        for _ in range(a.episodes // env.num_envs):
            obs = env.reset()
            for t in range(env.horizon):
                o = obs["achieved_goal"].reshape(env.num_envs, -1); g = obs["desired_goal"].reshape(env.num_envs, -1)
                with torch.no_grad():
                    _, samples = policy({0: o, args.horizon - 1: g}, batch_size=1, verbose=False)
                obs, _, _, infos = env.step(samples.actions[:, 0])
            succ.extend([int(i["goal_success_frac"] == 1) for i in infos])
        out["runs"][str(sd)] = dict(success=float(np.mean(succ)), n=len(succ), per_episode=succ, wall_s=time.time() - t0)
        print(a.tag, "seed", sd, "success %.4f" % np.mean(succ), flush=True)
    allv = [x for r in out["runs"].values() for x in r["per_episode"]]
    out["success_pooled"] = float(np.mean(allv)); out["n_pooled"] = len(allv)
    os.makedirs(os.path.join(HERE, "results/official"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results/official/%s.json" % a.tag), "w"), indent=1)
    print("POOLED", a.tag, out["success_pooled"])


if __name__ == "__main__":
    main()
