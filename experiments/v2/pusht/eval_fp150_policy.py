"""Closed-loop evaluation of a trained EC-Diffuser policy on the labeled pusht1T_fp150 benchmark (GPU + Isaac Gym).

Environment, reset, goal construction (goalArmPark='raised', captured goal), action interface, 150-step horizon and
recording are EXACTLY those of the expert runs: this script calls collect_fullpose.run_batch on an IsaacAdapter built
as for --task_config pusht1T_fp150, and replaces only the actor. The actor (PolicyActor) ignores the privileged
arguments run_batch passes to an expert (EE xy, T pose, goal pose) and acts from the DLP observation of the current
scene (wrapper achieved_goal) and the DLP goal (wrapper desired_goal) -- the same arrays the training buffer stores
as observations / goals -- through sampling.GoalConditionedPolicy (first action of the sampled plan, replanned every
step, NFE --nfe Euler steps of the flow).

Scoring (unchanged): full-pose success at the FINAL step (pos <= 0.02 m AND |yaw| <= 0.3 rad, unclamped quaternion
yaw, vs the CAPTURED goal pose) = fp_success_t[:, 150]. Output directory in the collector format (buffer pkl,
fullpose_sidecar.npz, summary.json) so the expert analysis code applies; plus policy latency.

Usage: eval_fp150_policy.py --loadpath pusht_fp150/<run> --epoch final --seed 9990 --n 256 --envs 32 --out data/<dir>
"""
import argparse, hashlib, json, os, pickle, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import collect_fullpose as cf  # noqa: E402

PHASES = ("POLICY", "PUSH")   # run_batch phase table; every step is POLICY (PUSH listed only for the analysis code)


class PolicyActor:
    """Pool-interface actor for run_batch: act() reads the adapter's current DLP observation and goal."""

    def __init__(self, adapter, policy, horizon, torch):
        self.adapter, self.policy, self.H, self.torch = adapter, policy, horizon, torch
        self.lat_ms = []

    def reset(self, nE, n_obj):
        pass

    def act(self, ee_in, poses, goals):   # privileged arguments deliberately unused
        obs = self.adapter._obs; nE = self.adapter.num_envs
        o = np.asarray(obs["achieved_goal"], np.float32).reshape(nE, -1)
        g = np.asarray(obs["desired_goal"], np.float32).reshape(nE, -1)
        torch = self.torch
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            _, samples = self.policy({0: o, self.H - 1: g}, batch_size=1, verbose=False)
        a = np.asarray(samples.actions[:, 0], np.float32)
        torch.cuda.synchronize(); self.lat_ms.append(1e3 * (time.time() - t0))
        return a, ["POLICY"] * nE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loadpath", required=True); ap.add_argument("--epoch", default="final")
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--envs", type=int, default=32); ap.add_argument("--nfe", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out); cdir = os.path.join(out, "chunks"); os.makedirs(cdir, exist_ok=True)
    T = 150
    adapter = cf.IsaacAdapter(T, a.envs, goal_arm_park="raised")   # = --task_config pusht1T_fp150
    import torch
    sys.path[:0] = [os.path.join(ROOT, "diffuser"), ROOT]
    import diffuser.utils as utils
    from diffuser.configuration import flow_sampling_kwargs
    utils.set_global_device("cuda:0")
    exp = utils.load_diffusion("data", "panda_push", a.loadpath, epoch=a.epoch, seed=0, is_diffusion=True)
    diff = exp.ema; diff.eval()
    H = int(exp.dataset.horizon)
    policy = utils.Config("sampling.GoalConditionedPolicy", diffusion_model=diff, normalizer=exp.dataset.normalizer,
                          preprocess_fns=[], verbose=False, horizon=H, **flow_sampling_kwargs(diff, a.nfe))()
    ck = os.path.join(ROOT, "data", "panda_push", a.loadpath, "state_%s.pt" % a.epoch)
    actor = PolicyActor(adapter, policy, H, torch)
    sys.modules[PolicyActor.__module__].PHASES = PHASES
    cfg = dict(task_config="pusht1T_fp150", goal_arm_park="raised", T=T, n=a.n, seed=a.seed, envs=a.envs, nfe=a.nfe,
               loadpath=a.loadpath, epoch=a.epoch, ckpt_sha256=hashlib.sha256(open(ck, "rb").read()).hexdigest(),
               dataset_path=exp.dataset_config["dataset_path"] if hasattr(exp, "dataset_config") else None,
               evaluator_sha256=cf.sha256(os.path.abspath(__file__)), collector_sha256=cf.sha256(cf.__file__),
               actor="EC-Diffuser policy (DLP obs + DLP goal only)")
    sys.path.insert(0, os.path.join(ROOT, "experiments/submission"))
    from sub_eval import monitored
    n_batches = -(-a.n // a.envs); metas = []
    for b in range(n_batches):
        p = os.path.join(cdir, "b%04d.pkl" % b)
        if os.path.exists(p):
            continue
        sd = cf.batch_seed(a.seed, b); t0 = time.time(); actor.lat_ms = []
        res, val = monitored(lambda: cf.run_batch(adapter, T, sd, expert_cls=PolicyActor, pool=actor))
        if res is None:
            print("chunk", b, val["status"], "-> stop; re-launch to resume", flush=True)
            return 7
        res["policy_latency_ms"] = np.array(actor.lat_ms)
        res["chunk_meta"] = dict(batch=b, seed=sd, wall_s=time.time() - t0, **val)
        pickle.dump(res, open(p + ".tmp", "wb"), protocol=4); os.replace(p + ".tmp", p)
        print("chunk %d/%d seed %d %s fullpose %.3f wall %.0fs lat %.1f ms" % (b + 1, n_batches, sd, val["status"],
              res["fp_success_t"][:, -1].mean(), time.time() - t0, np.median(actor.lat_ms)), flush=True)
    chunks = [pickle.load(open(os.path.join(cdir, "b%04d.pkl" % b), "rb")) for b in range(n_batches)]
    metas = [c.pop("chunk_meta") for c in chunks]; lat = np.concatenate([c.pop("policy_latency_ms") for c in chunks])
    buf, cat = cf.to_replay_buffer(chunks, "fullpose")
    cat = {k: (v if k == "act_ms" else v[:a.n]) for k, v in cat.items()}; buf = {k: v[:a.n] for k, v in buf.items()}
    pickle.dump(buf, open(os.path.join(out, "panda_push_replay_buffer_dlp.pkl"), "wb"), protocol=4)
    np.savez_compressed(os.path.join(out, "fullpose_sidecar.npz"), kept=np.ones(a.n, bool),
                        **{k: cat[k] for k in cf.SIDECAR_KEYS + tuple(k for k in ("ee_z",) if k in cat)})
    summ = cf.summarize(cat, T, adapter.table_z, phases=PHASES, extra=dict(
        config=cfg, env=adapter.meta, chunk_status=[m.get("status") for m in metas],
        contended_chunks=int(sum(m.get("status") != "VALID" for m in metas)), wall_s_chunks=float(sum(m["wall_s"] for m in metas)),
        policy_latency_ms=dict(per_call_batch=a.envs, median=float(np.median(lat)), p90=float(np.percentile(lat, 90)),
                               mean=float(lat.mean()), n_calls=int(lat.size))))
    summ.pop("acceptance_gate", None); summ.pop("expert_act_ms_mean", None)
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)
    print(json.dumps({k: summ[k] for k in ("n_episodes", "fullpose_success_final", "fullpose_success_at_100", "clamp_events",
                                           "tilt_events_gt_0p1rad", "off_table_events", "policy_latency_ms", "contended_chunks")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
