"""On-policy corrective rollouts (GPU, Isaac Gym). Mirrors experiments/submission/sub_eval.rollout exactly
(reset with recorded scenario states, per-episode colours, keyed per-episode policy noise, NFE4 Euler FP16,
SDPA, rendered-goal success) with one addition: a PRIVILEGED trigger (teacher.trigger, ground-truth state) hands
an environment to the scripted teacher for <= MAX_SEG steps; then control returns to the policy (cooldown
COOLDOWN steps before the next trigger). --teacher off: triggers are detected and logged, never acted on
(matched policy-only comparison on the same scenarios).
Records per step: DLP observation and goal exactly as the policy receives them (raw, unnormalised), executed
action, mode (0 policy / 1 teacher), teacher phase, segment id, ground-truth EE/cube xy.
Scenario sets are fresh (record_episode_set with seeds disjoint from E0-E4s) and stored under
experiments/isaacgym_episode_sets/corr_<name>.pkl.
Usage: collect.py --sets V0,V1 --seeds 20272000,20272001 --teacher on|off --R 1 --tag val"""
import argparse, json, os, pickle, sys, time
import isaacgym  # noqa: F401
import numpy as np
import torch
ROOT = "/home/jren313/EC-Diffuser-1"; HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(ROOT, "experiments/submission")
sys.path[:0] = [HERE, SUB, os.path.join(ROOT, "experiments/scripts"), os.path.join(ROOT, "diffuser")]
import diffuser.utils as utils  # noqa: E402
from diffuser.eval_utils import setup_isaac_env  # noqa: E402
from isaacgym_control import Args, array_to_state_dict, entity_positions, record_episode_set  # noqa: E402
from noise import batch_noise, set_key, episode_colors  # noqa: E402
from isaacgym import gymapi  # noqa: E402
from sub_eval import install_precision, monitored, sha256, DATASET, SUCCESS_THRESH  # noqa: E402
from teacher import Teacher, trigger, PHASES  # noqa: E402
from teacher_short import ShortTeacher  # noqa: E402
import teacher_v3  # noqa: E402
import teacher_v3m  # noqa: E402
import teacher_v3m2  # noqa: E402
from prevention_trigger import prevention_trigger  # noqa: E402
from prevention_trigger2 import prevention_trigger2  # noqa: E402
from hover_trigger import hover_trigger, W as HW  # noqa: E402
KIND_PHASES = dict(full=PHASES, short=PHASES, v3=teacher_v3.PHASES, v3m=teacher_v3m.PHASES, v3m2=teacher_v3m2.PHASES, gen=[])   # gen: phases of a generated controller, appended as seen
GEN_CLS = None   # --kind gen: Controller class from --controller (agentic/ framework; static-checked by agentic/core/sandbox.py)

MAX_SEG, COOLDOWN = 30, 5
LOG_Z = os.environ.get("LOG_Z") == "1"   # opt-in: also store entity heights (diagnostic)
OUT = os.path.join(ROOT, "experiments/v2/results/corrective")


def uniform_trigger(ee, cubes, goals, set_id, e, t, q):
    """UNIFORM baseline (not risk-targeted): with probability q per policy step (keyed by set/episode/step), hand the
    unsolved on-table cube nearest the EE to the teacher, whatever the contact side or edge distance."""
    rng = np.random.RandomState((hash((int(set_id) % (1 << 31), int(e), int(t))) & 0x7fffffff))
    if rng.rand() >= q:
        return None
    cand = [j for j in range(len(cubes)) if np.linalg.norm(goals[j] - cubes[j]) > 0.04 and teacher_v3.edge_dist(cubes[j]) >= 0]
    return min(cand, key=lambda j: np.linalg.norm(ee - cubes[j])) if cand else None


def rollout(diff, env, args, ep, set_id, R, dev, norm, use_teacher, kind="full", trig="risk", q=0.0):
    nE = env.num_envs; keys = ep["keys"]; n_ep = len(ep["init"]); n_obj = env.env.num_objects
    H, T = args.horizon, env.horizon
    rec = {k: [] for k in ("obs", "goal", "act", "mode", "phase", "seg", "ee", "cubes")}
    obs_a = np.zeros((n_ep, T + 1, 48, 10), np.float32); goal_a = np.zeros((n_ep, 48, 10), np.float32)   # exact (training data)
    act_a = np.zeros((n_ep, T, 3), np.float32); mode_a = np.zeros((n_ep, T), np.int8); ph_a = np.full((n_ep, T), -1, np.int8)
    seg_a = np.full((n_ep, T), -1, np.int16); st_a = np.zeros((n_ep, T + 1, n_obj + 1, 2), np.float32)
    z_a = np.zeros((n_ep, T + 1, n_obj + 1), np.float32)   # entity heights, only filled/returned with LOG_Z=1 (opt-in diagnostic)
    g_rend = np.zeros((n_ep, n_obj, 2), np.float32); fxy = np.zeros((n_ep, n_obj, 2), np.float32)
    segs = []
    for bs in range(0, n_ep, nE):
        idx = list(range(bs, min(bs + nE, n_ep))); na = len(idx); idx += [idx[-1]] * (nE - na)
        inner = env.env
        if inner.random_obj_colors:
            for i, e in enumerate(idx):
                for j, key in zip(episode_colors(set_id, e, inner.num_colors, inner.num_objects), inner._obj_id_dict):
                    inner.gym.set_rigid_body_color(inner.envs[i], inner._obj_id_dict[key], 0, gymapi.MESH_VISUAL, inner.object_colors[j])
        rc, inner.random_obj_colors = inner.random_obj_colors, False
        try:
            obs = env.reset(set_init_states=array_to_state_dict(ep["init"][idx], keys, dev),
                            set_goal_states=array_to_state_dict(ep["goal"][idx], keys, dev))
        finally:
            inner.random_obj_colors = rc
        gp = np.asarray(env.goal_pos, dtype=np.float32)[:, :n_obj, :2]; g_rend[bs:bs + na] = gp[:na]
        goal_a[bs:bs + na] = np.asarray(obs["desired_goal"]).reshape(nE, 48, 10)[:na]
        teach = [None] * nE; cool = [0] * nE; seg_id = [-1] * nE
        pcond = bool(getattr(diff, "prev_action_cond", False))   # prev-action-conditioned models only; else unchanged
        if pcond:   # [normalized previously EXECUTED action (policy or teacher), valid]; zeros + invalid at t=0
            prev = np.zeros((nE, diff.action_dim + 1), np.float32)
        for t in range(T):
            o = np.asarray(obs["achieved_goal"]).reshape(nE, -1); g = np.asarray(obs["desired_goal"]).reshape(nE, -1)
            obs_a[bs:bs + na, t] = o.reshape(nE, 48, 10)[:na]
            P3 = entity_positions(env); st = P3[:, :, :2].astype(np.float64); st_a[bs:bs + na, t] = st[:na]
            if LOG_Z:
                z_a[bs:bs + na, t] = P3[:na, :, 2]
            c = {0: torch.as_tensor(norm.normalize(o, "observations"), device=dev, dtype=torch.float32),
                 H - 1: torch.as_tensor(norm.normalize(g, "observations"), device=dev, dtype=torch.float32)}
            x0 = batch_noise(R, set_id, idx, t, (H, diff.transition_dim), dev)
            pkw = {"prev_action": torch.as_tensor(prev, device=dev, dtype=torch.float32)} if pcond else {}
            with torch.no_grad():
                s = diff.conditional_sample(c, n_steps=4, noise=x0, solver="euler", verbose=False, **pkw)
            a = norm.unnormalize(s.trajectories[:, 0, :diff.action_dim].cpu().numpy(), "actions").astype(np.float32)
            for i in range(na):
                ee, cubes = st[i, 0], st[i, 1:]
                if teach[i] is None and cool[i] <= 0:
                    if trig == "prevent2":  # gates_prev2.json: shared contact model + teacher plan exists
                        j = prevention_trigger2(ee, cubes, gp[i].astype(np.float64))
                    elif trig == "prevent":   # gates_prev.json: recoverable cube close to the measured base-side dead zone, EE on its far side
                        j = prevention_trigger(ee, cubes, gp[i].astype(np.float64))
                    elif trig == "hover":   # gates_hov.json: causal stall trigger over steps t-W..t, policy-only window
                        j = (hover_trigger(st_a[bs + i, t - HW:t + 1], gp[i]) if t >= HW and (mode_a[bs + i, t - HW:t] == 0).all() else None)
                    else:
                        j = (trigger(ee, cubes, gp[i], on_table_only=(kind in ("v3", "v3m", "v3m2", "gen"))) if trig == "risk"
                             else uniform_trigger(ee, cubes, gp[i].astype(np.float64), set_id, idx[i], t, q))
                    if j is not None:
                        seg_id[i] = len(segs)
                        segs.append(dict(set_ep=int(idx[i]), t0=t, cube=int(j), ee0=ee.tolist(), cubes0=cubes.tolist(),
                                         goals=gp[i].tolist(), acted=bool(use_teacher)))
                        teach[i] = (ShortTeacher(j) if kind == "short" else teacher_v3.ShortTeacherV3(j) if kind == "v3" else teacher_v3m.ShortTeacherV3(j) if kind == "v3m" else teacher_v3m2.ShortTeacherV3(j) if kind == "v3m2" else GEN_CLS(j) if kind == "gen" else Teacher(j)) if use_teacher else "observe"
                if teach[i] is not None:
                    sg = segs[seg_id[i]]
                    if use_teacher:
                        at, ph = teach[i].act(ee, cubes, gp[i].astype(np.float64))
                    else:
                        at, ph = None, None
                    if kind == "gen" and use_teacher and at is None:
                        teach[i].status = ph
                    elif kind == "gen" and use_teacher and t - sg["t0"] >= 17:   # hard cap: framework, not controller
                        at = None; teach[i].status = "timeout"
                    if kind in ("short", "v3", "v3m", "v3m2", "gen") and use_teacher:
                        over = at is None
                    else:
                        over = t - sg["t0"] >= (MAX_SEG if kind == "full" else 15 if kind == "short" else 17) or ph in ("DONE", "INFEASIBLE")
                    if over:
                        sg.update(t1=t, end_phase=ph or "OBSERVE_END", cubes1=cubes.tolist()); cool[i] = COOLDOWN
                        if kind in ("short", "v3", "v3m", "v3m2", "gen") and use_teacher:
                            sg.update(status=teach[i].status, t_reach=teach[i].t_reach, n_push=getattr(teach[i], "n_push", None))
                        teach[i] = None
                    elif use_teacher:
                        if kind == "gen" and str(ph) not in KIND_PHASES["gen"]:
                            KIND_PHASES["gen"].append(str(ph))
                        a[i] = at; mode_a[bs + i, t] = 1; ph_a[bs + i, t] = KIND_PHASES[kind].index(str(ph) if kind == "gen" else ph); seg_a[bs + i, t] = seg_id[i]
                    else:
                        seg_a[bs + i, t] = seg_id[i]
                else:
                    cool[i] -= 1
            act_a[bs:bs + na, t] = a[:na]
            obs, _, _, _ = env.step(torch.as_tensor(a, device=dev, dtype=torch.float32))
            if pcond:
                prev[:, :diff.action_dim] = norm.normalize(a, "actions"); prev[:, diff.action_dim] = 1.0
        P3 = entity_positions(env); st = P3[:, :, :2]; st_a[bs:bs + na, T] = st[:na]
        if LOG_Z:
            z_a[bs:bs + na, T] = P3[:na, :, 2]
        obs_a[bs:bs + na, T] = np.asarray(obs["achieved_goal"]).reshape(nE, 48, 10)[:na]
        for i in range(na):
            if teach[i] is not None:
                segs[seg_id[i]].update(t1=T, end_phase="EPISODE_END", cubes1=st[i, 1:].tolist())
        fxy[bs:bs + na] = st[:na, 1:]
    fd = np.linalg.norm(fxy - g_rend, axis=-1).max(1)
    return dict(success=(fd <= SUCCESS_THRESH).astype(np.int8), final_d=fd, final_xy=fxy, goal_rendered=g_rend,
                obs=obs_a, goal_obs=goal_a, actions=act_a, mode=mode_a, phase=ph_a, seg=seg_a, states=st_a, **(dict(z=z_a) if LOG_Z else {})), segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True); ap.add_argument("--seeds", required=True)
    ap.add_argument("--teacher", choices=("on", "off"), required=True); ap.add_argument("--R", type=int, default=1)
    ap.add_argument("--tag", required=True); ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--kind", choices=("full", "short", "v3", "v3m", "v3m2", "gen"), default="full"); ap.add_argument("--controller", default=None)
    ap.add_argument("--loadpath", default="canon/seed42"); ap.add_argument("--epoch", default="400000")   # policy under test (default: canonical s42)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--trigger", choices=("risk", "uniform", "hover", "prevent", "prevent2"), default="risk"); ap.add_argument("--q", type=float, default=0.0)
    cli = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    if cli.kind == "gen":
        global GEN_CLS
        sys.path.insert(0, os.path.join(ROOT, "experiments/v2/agentic/core")); import sandbox, importlib.util
        bad = sandbox.static_check(open(cli.controller).read()); assert not bad, bad
        sp = importlib.util.spec_from_file_location("gen_controller", cli.controller); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); GEN_CLS = m.Controller
    os.chdir(ROOT)
    args = Args(); utils.set_global_device(args.device); args.num_entity = 3; args.num_envs = cli.envs
    env = setup_isaac_env(args); env.horizon = args.max_episode_length
    os.environ["EC_LOAD_WEIGHTS_ONLY"] = "1"   # rollouts only: weights/EMA; no data-stream replay
    exp = utils.load_diffusion("data", args.dataset, cli.loadpath, epoch=cli.epoch, seed=args.seed, is_diffusion=True,
                               override_dataset_path=DATASET)
    dev = args.device; norm = exp.dataset.normalizer; diff = exp.ema; diff.eval(); install_precision(diff.model); diff.model._prec = "fp16"
    for name, seed in zip(cli.sets.split(","), [int(x) for x in cli.seeds.split(",")]):
        unit = "%s_%s_teacher%s_R%d" % (cli.tag, name, cli.teacher, cli.R)
        if os.path.exists(os.path.join(OUT, unit + ".json")) and json.load(open(os.path.join(OUT, unit + ".json")))["status"] == "VALID":
            continue
        fn = os.path.join(ROOT, "experiments/isaacgym_episode_sets", "corr_%s.pkl" % name)
        if not os.path.exists(fn):
            pickle.dump(record_episode_set(env, cli.n, seed=seed), open(fn, "wb"))
        ep = pickle.load(open(fn, "rb"))
        t0 = time.time()
        res, val = monitored(lambda: rollout(diff, env, args, ep, set_key(ep["sha256"]), cli.R, dev, norm, cli.teacher == "on", cli.kind, cli.trigger, cli.q))
        meta = dict(unit=unit, set=name, set_seed=seed, set_sha256=ep["sha256"], teacher=cli.teacher, R=cli.R, nfe=4, precision="fp16",
                    ckpt="%s@%s" % (cli.loadpath, cli.epoch), ckpt_sha256=sha256(os.path.realpath(os.path.join(ROOT, "data/panda_push", cli.loadpath, "state_%s.pt" % cli.epoch))),
                    max_seg=MAX_SEG if cli.kind == "full" else 15 if cli.kind == "short" else 17, controller=cli.controller, controller_sha256=sha256(cli.controller) if cli.controller else None, phases=list(KIND_PHASES[cli.kind]), num_envs=cli.envs, trigger=cli.trigger, q=cli.q, cooldown=COOLDOWN, kind=cli.kind, wall_s=time.time() - t0, **val)
        if res is not None:
            out, segs = res
            np.savez_compressed(os.path.join(OUT, unit + ".npz"), **out)
            meta.update(n=int(len(out["success"])), success=float(out["success"].mean()), n_segments=len(segs), segments=segs)
        json.dump(meta, open(os.path.join(OUT, unit + ".json"), "w"), indent=1)
        print(unit, meta["status"], meta.get("success"), meta.get("n_segments"), flush=True)
        if meta["status"] != "VALID":
            return 7
    return 0


if __name__ == "__main__":
    sys.exit(main())
