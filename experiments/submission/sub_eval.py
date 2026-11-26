"""Submission-phase closed-loop evaluator (batch-invariant policy noise).

One process = one checkpoint x cube count x batch size; loops over units
(scenario set, realization, NFE/solver/precision config). Each unit writes
results/units/<name>.json (+ .npz with per-episode arrays) and is skipped if a
VALID result already exists, so the runner can simply re-launch after contention.

Differences from phase2_diagnostics.control (kept unchanged for old results):
  * policy noise x0 is drawn per (realization, set, episode, control step) via
    noise.batch_noise -> independent of batch size/grouping, and realizations
    now differ in policy noise (old R1/R2 shared NOISE_SEED + batch offset);
  * solver (euler/midpoint/rk4) and precision (fp32/fp16, SDPA) per unit;
  * synchronized per-call sampling latency.
"""
import argparse, hashlib, json, os, pickle, sys, threading, time, types

import isaacgym  # noqa: F401
import numpy as np
import torch

ROOT = "/home/jren313/EC-Diffuser-1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(ROOT, "experiments/scripts"), os.path.join(ROOT, "diffuser")]
import diffuser.utils as utils  # noqa: E402
from diffuser.eval_utils import setup_isaac_env  # noqa: E402
from diffuser.utils import gpu_guard  # noqa: E402
from isaacgym_control import Args, array_to_state_dict, entity_positions  # noqa: E402
from noise import batch_noise, set_key, episode_colors  # noqa: E402
from isaacgym import gymapi  # noqa: E402

from units import UNITS, CALLS, unit_name, is_valid  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "experiments/v2/control"))
from action_cap import cap_xy, parse_head, SimProbe, consensus_noise_realization, medoid_index  # noqa: E402
SETS = {"E0": "replicate0_n96.pkl", "E1s": "replicate1_n96.pkl", "E2s": "replicate2_n96.pkl",
        "E3s": "replicate3_n96.pkl", "E4s": "replicate4_n96.pkl"}
SUCCESS_THRESH = 0.04
DATASET = "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl"


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def install_precision(model):
    """Network-only autocast switch; solver state stays FP32 (output cast back)."""
    if getattr(model, "_prec_wrapped", False):
        return
    orig = model.forward

    def fwd(*a, **k):
        if model._prec == "fp16":
            with torch.autocast("cuda", dtype=torch.float16):
                return orig(*a, **k).float()
        return orig(*a, **k)
    model.forward = fwd
    model._prec, model._prec_wrapped = "fp32", True


def rollout(diff, env, args, ep, set_id, R, nfe, solver, dev, norm, head=None, tau=1.0, cap_m=None, probe=None, med_k=1, cand_k=1):
    """Success is scored against the RENDERED goal (env.goal_pos, the state the goal
    image shows; official EC-Diffuser semantics). Goal construction moves the arm two
    steps and can knock a cube several cm (3/16 E0 episodes, 4-6 cm), so the intended
    scenario goal is also kept (success_intended) but is not the primary metric."""
    nE = env.num_envs; keys = ep["keys"]; n_ep = len(ep["init"]); n_obj = env.env.num_objects
    H, T = args.horizon, env.horizon
    acts = np.zeros((n_ep, T, diff.action_dim), np.float32)
    dtr = np.zeros((n_ep, T), np.float32); lat = []
    g_rend = np.zeros((n_ep, n_obj, 2), np.float32); g_int = np.zeros((n_ep, n_obj, 2), np.float32)
    fxy = np.zeros((n_ep, n_obj, 2), np.float32)
    extra = cap_m is not None or probe is not None or med_k > 1 or cand_k > 1   # extra per-step records only for non-canonical units
    if med_k > 1:
        pick = np.zeros((n_ep, T), np.int8)
    assert not (med_k > 1 and cand_k > 1)
    KK = max(med_k, cand_k)
    ad = diff.action_dim
    pcond = bool(getattr(diff, "prev_action_cond", False))   # prev-action-conditioned models only; else unchanged
    if cand_k > 1:
        cand = np.zeros((n_ep, T, cand_k, H - 1, diff.action_dim), np.float32)     # normalised planned actions
    if extra:
        acts_raw = np.zeros_like(acts); ent = np.zeros((n_ep, T, n_obj + 1, 3), np.float32)
    if probe is not None:
        PK = {}
    for bs in range(0, n_ep, nE):
        idx = list(range(bs, min(bs + nE, n_ep))); na = len(idx)
        idx += [idx[-1]] * (nE - na)
        inner = env.env
        if inner.random_obj_colors:          # per-episode colors (see noise.episode_colors)
            for i, e in enumerate(idx):
                for j, key in zip(episode_colors(set_id, e, inner.num_colors, inner.num_objects),
                                  inner._obj_id_dict):
                    inner.gym.set_rigid_body_color(inner.envs[i], inner._obj_id_dict[key], 0,
                                                   gymapi.MESH_VISUAL, inner.object_colors[j])
        rc, inner.random_obj_colors = inner.random_obj_colors, False
        try:
            obs = env.reset(set_init_states=array_to_state_dict(ep["init"][idx], keys, dev),
                            set_goal_states=array_to_state_dict(ep["goal"][idx], keys, dev))
        finally:
            inner.random_obj_colors = rc
        gp = np.asarray(env.goal_pos, dtype=np.float32)[:, :n_obj, :2]
        g_rend[bs:bs + na] = gp[:na]; g_int[bs:bs + na] = np.asarray(ep["goal"][idx])[:na]
        if pcond:   # [normalized previously EXECUTED action, valid]; zeros + invalid before the first step
            prev = np.zeros((nE, ad + 1), np.float32)
        for t in range(T):
            o = np.asarray(obs["achieved_goal"]).reshape(nE, -1)
            g = np.asarray(obs["desired_goal"]).reshape(nE, -1)
            c = {0: torch.as_tensor(norm.normalize(o, "observations"), device=dev, dtype=torch.float32),
                 H - 1: torch.as_tensor(norm.normalize(g, "observations"), device=dev, dtype=torch.float32)}
            x0 = batch_noise(R, set_id, idx, t, (H, diff.transition_dim), dev)
            if tau != 1.0:           # source-noise scale diagnostic: same draw, scaled (tau=0 -> zeros)
                x0 = x0 * tau
            if KK > 1:               # K candidates: sample 0 = the baseline draw, others from derived realizations
                x0 = torch.cat([x0] + [batch_noise(consensus_noise_realization(R, k), set_id, idx, t, (H, diff.transition_dim), dev)
                                       for k in range(1, KK)], 0)
                c = {kk: v.repeat(KK, 1) for kk, v in c.items()}
            pkw = {}
            if pcond:
                pkw["prev_action"] = torch.as_tensor(prev, device=dev, dtype=torch.float32).repeat(KK, 1)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.no_grad():
                s = diff.conditional_sample(c, n_steps=nfe, noise=x0, solver=solver, verbose=False, **pkw)
                if med_k > 1:
                    tr = s.trajectories.view(med_k, nE, H, -1)
                    mi = medoid_index(tr[:, :, :H - 1, :diff.action_dim].reshape(med_k, nE, -1))
                    s = types.SimpleNamespace(trajectories=tr[mi, torch.arange(nE, device=tr.device)])
                    pick[bs:bs + na, t] = mi.cpu().numpy()[:na]
                elif cand_k > 1:     # log all candidates, execute the baseline candidate 0
                    tr = s.trajectories.view(cand_k, nE, H, -1)
                    cand[bs:bs + na, t] = tr[:, :na, :H - 1, :diff.action_dim].permute(1, 0, 2, 3).float().cpu().numpy()
                    s = types.SimpleNamespace(trajectories=tr[0])
            torch.cuda.synchronize(); lat.append((time.perf_counter() - t0) * 1e3)
            if head is None:
                a_n = s.trajectories[:, 0, :diff.action_dim]
            else:          # state-first: action from (current obs, PLANNED next state) via inverse dynamics
                with torch.no_grad():
                    a_n = head(torch.stack([c[0], s.trajectories[:, 1, diff.action_dim:]], 1).float())
            a_pol = norm.unnormalize(a_n.cpu().numpy(), "actions")
            a = cap_xy(a_pol, cap_m)                      # identity (same object) when cap_m is None
            acts[bs:bs + na, t] = a[:na]
            if probe is not None:
                probe.begin()
            obs, _, _, _ = env.step(torch.as_tensor(a, device=dev, dtype=torch.float32))
            if pcond:
                prev[:, :ad] = norm.normalize(np.asarray(a, np.float32), "actions"); prev[:, ad] = 1.0
            st = entity_positions(env)
            if extra:
                acts_raw[bs:bs + na, t] = a_pol[:na]; ent[bs:bs + na, t] = st[:na]
            if probe is not None:
                for k, v in probe.end().items():
                    if k not in PK:
                        PK[k] = np.zeros((n_ep, T) + v.shape[1:], np.float16 if k != "goal_pos" else np.float32)
                    PK[k][bs:bs + na, t] = v[:na]
            dtr[bs:bs + na, t] = np.linalg.norm(st[:, 1:, :2] - gp, axis=-1).max(axis=1)[:na]
        fxy[bs:bs + na] = entity_positions(env)[:na, 1:, :2]
    fd = np.linalg.norm(fxy - g_rend, axis=-1).max(1); fdi = np.linalg.norm(fxy - g_int, axis=-1).max(1)
    more = {}
    if extra:
        more.update(actions_policy=acts_raw, ent_xyz=ent)
    if med_k > 1:
        more.update(medoid_pick=pick)
    if cand_k > 1:
        more.update(candidates_norm=cand.astype(np.float16))
    if probe is not None:
        more.update({"probe_" + k: v for k, v in PK.items()})
    return dict(**more, success=(fd <= SUCCESS_THRESH).astype(np.int8), final_d=fd,
                success_intended=(fdi <= SUCCESS_THRESH).astype(np.int8), final_d_intended=fdi,
                goal_shift=np.linalg.norm(g_rend - g_int, axis=-1).max(1), final_xy=fxy,
                goal_rendered=g_rend, goal_intended=g_int, actions=acts, d=dtr.astype(np.float16),
                lat_ms=np.asarray(lat, np.float32))


def monitored(fn):
    me = os.getpid(); mon = {"max": 0, "events": [], "stop": False}

    def poll():
        while not mon["stop"]:
            try:
                if not gpu_guard.monitoring_ok():
                    mon["events"].append({"monitoring_lost": True, "iso": time.strftime("%H:%M:%S")})
                for pid_, nm_, mib_ in gpu_guard.compute_apps():
                    if pid_ != me and mib_ >= 1000:
                        mon["max"] = max(mon["max"], mib_)
                        mon["events"].append({"pid": pid_, "name": nm_, "mib": mib_,
                                              "iso": time.strftime("%H:%M:%S")})
            except Exception:
                pass
            time.sleep(5)
    pre = gpu_guard.snapshot()
    foreign_pre = [a for a in pre["compute_apps"] if a["pid"] != me and a["used_mib"] >= 1000]
    if foreign_pre:
        return None, {"status": "ABORTED_CONTENDED", "foreign": foreign_pre}
    th = threading.Thread(target=poll, daemon=True); th.start()
    out = fn()
    mon["stop"] = True; th.join(timeout=8)
    post = gpu_guard.snapshot()
    foreign_post = [a for a in post["compute_apps"] if a["pid"] != me and a["used_mib"] >= 1000]
    bad = bool(foreign_post) or bool(mon["events"])
    return out, {"status": "INVALID_CONTENDED_DURING" if bad else "VALID",
                 "midset_events": mon["events"][:20], "midset_max_foreign_mib": mon["max"],
                 "foreign_post": foreign_post,
                 "foreign_small_pre": [a for a in pre["compute_apps"] if a["pid"] != me]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="short name, e.g. s42_400k")
    ap.add_argument("--loadpath", required=True)
    ap.add_argument("--epoch", required=True)
    ap.add_argument("--train_seed", type=int, required=True)
    ap.add_argument("--num_entity", type=int, default=3)
    ap.add_argument("--num_envs", type=int, default=16,
                    help="16 = canonical layout (shipped config / training collection); rendering\n"
                         "depends on env grid position, so other values change the scenario")
    ap.add_argument("--configs", required=True, help="nfe:solver:prec,...  e.g. 4:euler:fp16")
    ap.add_argument("--R", default="1,2")
    ap.add_argument("--sets", default="E0,E1s,E2s,E3s,E4s")
    ap.add_argument("--max_episodes", type=int, default=None, help="first K episodes of each set")
    cli = ap.parse_args()
    os.makedirs(UNITS, exist_ok=True)
    cfgs = [(int(c[0]), c[1], c[2], c[3] if len(c) > 3 else "joint") for c in (x.split(":") for x in cli.configs.split(","))]
    Rs = [int(r) for r in cli.R.split(",")]; sets = cli.sets.split(",")
    sfx = "" if cli.max_episodes is None else "_k{}".format(cli.max_episodes)
    todo = [(s, R, c) for s in sets for R in Rs for c in cfgs
            if not is_valid(unit_name(cli.ckpt, cli.num_entity, cli.num_envs, c[0], c[1], c[2], R, s, c[3]) + sfx)]
    if not todo:
        print("nothing to do"); return 0

    os.chdir(ROOT)
    args = Args(); utils.set_global_device(args.device)
    args.num_entity = cli.num_entity; args.num_envs = cli.num_envs
    env = setup_isaac_env(args); env.horizon = args.max_episode_length
    os.environ["EC_LOAD_WEIGHTS_ONLY"] = "1"   # eval: weights/EMA/step only; the training data-stream replay is irrelevant (and fails for ckpts fine-tuned on other buffers)
    exp = utils.load_diffusion("data", args.dataset, cli.loadpath, epoch=cli.epoch, seed=args.seed,
                               is_diffusion=True, override_dataset_path=DATASET)
    dev = args.device; norm = exp.dataset.normalizer; diff = exp.ema; diff.eval()
    ck_path = os.path.realpath(os.path.join(ROOT, "data", args.dataset, cli.loadpath,
                                            "state_{}.pt".format(cli.epoch)))
    meta = dict(ckpt=cli.ckpt, train_seed=cli.train_seed, loadpath=cli.loadpath, epoch=cli.epoch,
                ckpt_path=ck_path, ckpt_sha256=sha256(ck_path), internal_step=int(exp.trainer.step),
                weights="ema", num_entity=cli.num_entity, batch=cli.num_envs,
                episode_length=int(env.horizon), noise="per_episode_v2", colors="per_episode_v1", sdpa=True, metric="rendered_goal_v3",
                env_spacing=float(env.env.cfg["env"]["envSpacing"]),
                layout="canonical_16" if cli.num_envs == 16 and env.env.cfg["env"]["envSpacing"] == 1.5
                else "noncanonical")
    install_precision(diff.model)
    for b in diff.model.particle_transformer.blocks:
        assert b.attn.use_sdpa, "SDPA expected to be the default"

    cache = {}
    heads = {}
    for s, R, (nfe, solver, prec, hd) in todo:
        name = unit_name(cli.ckpt, cli.num_entity, cli.num_envs, nfe, solver, prec, R, s, hd) + sfx
        opt = parse_head(hd); tau, idh = opt["tau"], opt["id_head"]
        if idh is not None and idh not in heads:
            sys.path.insert(0, os.path.join(ROOT, "experiments/inverse"))
            from inverse_dynamics import SetTransformer
            hm = SetTransformer(10, 2, 48).to(dev); hm.load_state_dict(torch.load(
                os.path.join(ROOT, "experiments/inverse/results/%s.pt" % idh), map_location=dev)); heads[idh] = hm.eval()
        if s not in cache:
            fn = SETS[s] if cli.num_entity == 3 else "c{}_{}".format(cli.num_entity, SETS[s])
            ep = pickle.load(open(os.path.join(ROOT, "experiments/isaacgym_episode_sets", fn), "rb"))
            if cli.max_episodes:
                ep = dict(ep, init=ep["init"][:cli.max_episodes], goal=ep["goal"][:cli.max_episodes])
            cache[s] = (fn, ep)
        fn, ep = cache[s]
        diff.model._prec = prec
        t0 = time.time()
        pr = SimProbe(env.env) if opt["probe"] else None
        try:
            out, val = monitored(lambda: rollout(diff, env, args, ep, set_key(ep["sha256"]), R,
                                                 nfe, solver, dev, norm, heads.get(idh), tau, opt["cap_m"], pr, opt["med_k"], opt["cand_k"]))
        finally:
            if pr is not None:
                pr.uninstall()
        rec = dict(meta, unit=name, set=s, set_file=fn, set_sha256=ep["sha256"], realization=R,
                   nfe=nfe, solver=solver, calls_per_plan=nfe * CALLS[solver], precision=prec, action_head=idh or "joint", noise_scale=tau, cap_xy_m=opt["cap_m"], probe=opt["probe"], consensus_k=opt["med_k"], candidates_logged=opt["cand_k"],
                   wall_s=time.time() - t0, **val)
        if out is not None:
            succ, lat = out["success"], out["lat_ms"]
            rec.update(n=int(len(succ)), successes=int(succ.sum()), success=float(succ.mean()),
                       success_intended=float(out["success_intended"].mean()),
                       frac_goal_shift_gt_1cm=float((out["goal_shift"] > 0.01).mean()),
                       lat_ms_mean=float(lat.mean()), lat_ms_p50=float(np.median(lat)),
                       lat_ms_p95=float(np.percentile(lat, 95)), n_calls_timed=int(len(lat)))
            np.savez_compressed(os.path.join(UNITS, name + ".npz"), **out)
        json.dump(rec, open(os.path.join(UNITS, name + ".json"), "w"), indent=1)
        print("{} {} success={} lat={:.1f}ms wall={:.0f}s".format(
            name, rec["status"], rec.get("success"), rec.get("lat_ms_mean", float("nan")), rec["wall_s"]),
            flush=True)
        if rec["status"] != "VALID":
            print("contention: stopping so the runner can wait for a clean GPU", flush=True)
            return 7
    return 0


if __name__ == "__main__":
    sys.exit(main())
