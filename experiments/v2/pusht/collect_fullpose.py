"""1-T full-pose (x, y, yaw) PushT demonstration collector (GPU + Isaac Gym; --dry_run is CPU-only).

Creates the 1T PushT env exactly like diffuser/eval_utils.setup_isaac_env does for env_config/push_one_t (the config
whose DLP encoder, latent_rep_chkpts/dlp_push_T, produced ecdiffuser-data/push_t/1T: 40 particles = 2 views x 20,
10 features), with the OPT-IN flag env.fullPose=True (isaac_panda_push_env.py: canonical quaternion sign -> unclamped
yaw, P1; settable yaw, P2; spawn gaps 0.11 m EE-T / 0.17 m T-T, P3; isaac_env_wrappers.py: fullpose_* info keys, P5)
and episodeLength --T (P4). The privileged expert fullpose_expert.FullPoseExpert drives the env through the SAME
action interface as the policy (wrapper.step(a_xyz), gripper closed; no teleporting).

Recorded per step, in the format of ecdiffuser-data/push_t/1T/panda_push_replay_buffer_dlp.pkl (SCHEMA below,
inspected on CPU): observations[t] = DLP particles of the scene BEFORE action t (wrapper achieved_goal), goals[t] =
goal-scene DLP (wrapper desired_goal, constant), state_observations[t] = wrapper._get_state_obs rows [x, y, aa_z,
one-hot] (EE row 0), state_goals[t] = goal-scene state rows (constant, EE moved back as in get_random_goal),
actions[t], rewards[t] = reward returned by step t (legacy orientation reward of s_{t+1}), terminals = 0,
info_* = success at the FINAL step (after action T-1).
  info_goals_reached / info_goal_success_frac: --success fullpose (default) = full-pose success (pos <= 0.02 m AND
  yaw <= 0.3 rad, quaternion yaw). This matters: datasets/sequence.py uses info_goals_reached == 1 to decide between
  the true goal and the hindsight (final-observation) goal. --success legacy reproduces the old orientation-only field.
The unclamped poses (xy + yaw from the quaternion), EE xy, raw aa_z, tilt, height, expert phase, per-step full-pose
success and both success definitions go to a sidecar fullpose_sidecar.npz; a summary.json reports n, full-pose
success, clamp/tilt/off-table events, steps-to-success and GPU-contention status.

Lease-friendly: one chunk per batch of --envs episodes (chunks/b####.pkl, written atomically, skipped on re-launch),
each run under experiments/submission/sub_eval.monitored. A foreign GPU process at chunk start -> exit 7 (re-launch to
resume); contention during a chunk is recorded (data stay valid: contention changes wall time, not physics) unless
--strict. Seeds: batch b of --seed s resets with seed SeedSequence([s, b]) for torch/numpy/random.

Usage:
  python experiments/v2/pusht/collect_fullpose.py --n 16 --seed 0 --out experiments/v2/pusht/data/smoke16
  python experiments/v2/pusht/collect_fullpose.py --n 64 --seed 0 --out /tmp/x --dry_run   # CPU mock, no Isaac Gym
"""
import argparse, hashlib, json, os, pickle, random, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import fullpose_expert as fe  # noqa: E402
from fullpose_metric import CLIP_OBS, fullpose_success, legacy_ori_only_success, wrap_angle, yaw_from_quat_xyzw  # noqa: E402

REF_1T = os.path.join(ROOT, "ecdiffuser-data/push_t/1T/panda_push_replay_buffer_dlp.pkl")
N_PART, N_FEAT, N_VIEWS = 40, 10, 2
TILT_EVENT = 0.1          # rad: the T is no longer flat (aa_z != yaw)
PHASE_IDS = {p: i for i, p in enumerate(fe.PHASES)}


def schema(T, n_obj=1, P=N_PART, F=N_FEAT):
    """Per-key (shape after the episode axis, dtype) of push_t/<n>T/panda_push_replay_buffer_dlp.pkl (1T inspected:
    4000 eps x 50 steps; info_* (N,) float64; goals/observations (N,T,40,10) f32; state_* (N,T,2,5) f32; actions
    (N,T,3) f32; rewards (N,T,1) f32; terminals (N,T,1) int64). Key order as in the file."""
    S = 3 + n_obj + 1
    return {"info_goal_success_frac": ((), "float64"), "info_goals_reached": ((), "float64"),
            "goals": ((T, P, F), "float32"), "observations": ((T, P, F), "float32"),
            "state_observations": ((T, n_obj + 1, S), "float32"), "state_goals": ((T, n_obj + 1, S), "float32"),
            "actions": ((T, 3), "float32"), "rewards": ((T, 1), "float32"), "terminals": ((T, 1), "int64")}


def check_schema(d, T, n_obj=1):
    """List of mismatches between buffer dict d and schema(T, n_obj) (empty = OK)."""
    sc, bad = schema(T, n_obj), []
    if list(d.keys()) != list(sc.keys()):
        bad.append("keys %s != %s" % (list(d.keys()), list(sc.keys())))
    N = len(d.get("observations", []))
    for k, (shp, dt) in sc.items():
        if k not in d:
            continue
        v = d[k]
        if not isinstance(v, np.ndarray) or v.shape != (N,) + shp or str(v.dtype) != dt:
            bad.append("%s: %s %s != %s %s" % (k, getattr(v, "shape", None), getattr(v, "dtype", None), (N,) + shp, dt))
    return bad


def batch_seed(seed, b):
    return int(np.random.SeedSequence([int(seed), int(b)]).generate_state(1)[0])


def tilt_from_quat_xyzw(q):
    """Angle between the body z axis and world z (0 = flat)."""
    q = np.asarray(q, np.float64)
    return np.arccos(np.clip(1.0 - 2.0 * (q[..., 0] ** 2 + q[..., 1] ** 2), -1.0, 1.0))


# ----------------------------------------------------------------------------- env adapters
class IsaacAdapter:
    """Thin view of IsaacPandaPushGoalSB3Wrapper (env.fullPose=True). GPU only."""

    def __init__(self, T, n_envs, n_obj=1, config_dir="env_config/push_one_t", goal_arm_park=False):
        import isaacgym  # noqa: F401  (must precede torch)
        import torch, yaml
        from pathlib import Path
        os.chdir(ROOT); sys.path[:0] = [ROOT]
        from isaac_panda_push_env import IsaacPandaPush
        from isaac_env_wrappers import IsaacPandaPushGoalSB3Wrapper
        from dlp_utils import check_config, load_pretrained_rep_model
        self.torch = torch
        config = yaml.safe_load(Path(f"{config_dir}/Config.yaml").read_text())
        cfg = yaml.safe_load(Path(f"{config_dir}/IsaacPandaPushConfig.yaml").read_text())
        cfg["env"].update(numObjects=n_obj, numColors=n_obj, numGoalObjects=n_obj, episodeLength=int(T),
                          numEnvs=int(n_envs), PushT=True, fullPose=True)
        if goal_arm_park:  # OPT-IN (gates_goalfix.json): park the goal T while the arm moves back; key absent otherwise
            cfg["env"]["goalArmPark"] = goal_arm_park   # True (round 1, 'offtable') or 'raised' (round 2, gates_goalfix2.json)
        check_config(config, cfg, None)
        inner = IsaacPandaPush(cfg=cfg, rl_device=f"cuda:{config['cudaDevice']}", sim_device=f"cuda:{config['cudaDevice']}",
                               graphics_device_id=config["cudaDevice"], headless=True, virtual_screen_capture=False,
                               force_render=False)
        rep = load_pretrained_rep_model(dir_path=config["Model"]["latentRepPath"], model_type=config["Model"]["obsMode"])
        self.env = IsaacPandaPushGoalSB3Wrapper(env=inner, obs_mode=config["Model"]["obsMode"], n_views=config["Model"]["numViews"],
                                                latent_rep_model=rep, latent_classifier=None,
                                                reward_cfg=config["Reward"]["GT"], smorl=False)
        assert inner.full_pose and inner.push_t and inner.num_objects == n_obj
        assert inner.goal_arm_park_mode == ("raised" if goal_arm_park == "raised" else ("offtable" if goal_arm_park else None))
        self.record_ee_z = goal_arm_park == "raised"   # extra sidecar key ee_z only for the round-2 config
        self.num_envs, self.n_obj, self.keys = self.env.num_envs, n_obj, list(inner._obj_state_dict.keys())
        self.meta = dict(config_dir=config_dir, latent_rep=config["Model"]["latentRepPath"], env_cfg=cfg["env"])
        self._obs = None

    def _dlp(self, x):
        x = np.asarray(x, np.float32)
        return x.reshape(self.num_envs, -1, x.shape[-1])

    def reset(self, seed):
        torch = self.torch
        torch.manual_seed(seed); np.random.seed(seed % (1 << 32)); random.seed(seed)
        self._obs = self.env.reset()
        gp = np.asarray(self.env.goal_pos, np.float64)
        gq = np.stack([self.env.goal_obs_dict[k][:, 3:7].cpu().numpy() for k in self.keys[:self.n_obj]], 1)
        return dict(goal_dlp=self._dlp(self._obs["desired_goal"]), goal_state=np.asarray(self.env.goal_state_obs, np.float32),
                    goal_xy=gp[..., :2], goal_aa_z=gp[..., 2], goal_quat_init=gq)

    def observe(self):
        inner = self.env.env
        st = self.env._get_state_obs(inner.obs_dict)
        return dict(ee_z=inner.states["eef_pos"][:, 2].cpu().numpy().astype(np.float64),
                    dlp=self._dlp(self._obs["achieved_goal"]), state=np.asarray(st, np.float32),
                    ee=inner.states["eef_pos"][:, :2].cpu().numpy().astype(np.float64),
                    xy=np.stack([inner.states[f"{k}_pos"][:, :2].cpu().numpy() for k in self.keys], 1).astype(np.float64),
                    z=np.stack([inner.states[f"{k}_pos"][:, 2].cpu().numpy() for k in self.keys], 1).astype(np.float64),
                    quat=np.stack([inner.states[f"{k}_quat"].cpu().numpy() for k in self.keys], 1).astype(np.float64))

    def step(self, a):
        self._obs, rew, _, infos = self.env.step(np.asarray(a, np.float32))
        return dict(reward=np.asarray(rew, np.float32), legacy_frac=np.array([i["goal_success_frac"] for i in infos], np.float64),
                    hook_frac=np.array([i["fullpose_success_frac"] for i in infos], np.float64))

    @property
    def table_z(self):
        return float(self.env.env._table_surface_pos[2])


class MockAdapter:
    """CPU stand-in with the IsaacAdapter interface: the kinematic / quasi-static world of test_fullpose_expert.py
    (EE executes gain x commanded displacement, T pushed by fe.sim_push), the env's spawn rule with the P3 gaps, flat
    yaw quaternions (random sign, like PhysX), legacy reward / success formulas of isaac_env_wrappers, and FAKE DLP
    particles (a deterministic function of the state; shapes/dtypes only). Exercises everything except Isaac Gym."""
    table_z = 1.025

    def __init__(self, T, n_envs, n_obj=1, gain=0.87, noise=0.0, params=None):
        self.num_envs, self.n_obj, self.gain, self.noise = n_envs, n_obj, gain, noise
        self.params = fe.NOMINAL if params is None else params
        self.meta = dict(mock=True, gain=gain, noise=noise)
        self.rng = np.random.RandomState(0)

    def _sample(self, rng):
        while True:
            p = np.c_[rng.uniform([-0.15, -0.2], [0.15, 0.2], (self.n_obj, 2)), rng.uniform(-np.pi, np.pi, self.n_obj)]
            if np.min(np.linalg.norm(p[:, :2], axis=1)) < 0.11:
                continue
            if self.n_obj > 1 and min(np.linalg.norm(p[a, :2] - p[b, :2]) for a in range(self.n_obj) for b in range(a)) < 0.17:
                continue
            return p

    def _state(self, ee, poses, ee_aa=0.2):
        S = np.zeros((self.num_envs, self.n_obj + 1, 3 + self.n_obj + 1), np.float32)
        S[:, 0, :2], S[:, 0, 2] = ee, ee_aa
        S[:, 1:, :2], S[:, 1:, 2] = poses[..., :2], wrap_angle(poses[..., 2])   # canonical aa_z == yaw (flat)
        S[:, :, 3:] = np.eye(self.n_obj + 1)
        return S

    def _fake_dlp(self, S):
        base = np.concatenate([S.reshape(self.num_envs, -1), np.sin(S.reshape(self.num_envs, -1))], -1)
        return np.stack([np.resize(r, N_PART * N_FEAT).reshape(N_PART, N_FEAT) for r in base]).astype(np.float32)

    def reset(self, seed):
        self.rng = np.random.RandomState(seed % (1 << 32))
        self.goals = np.stack([self._sample(self.rng) for _ in range(self.num_envs)])
        self.poses = np.stack([self._sample(self.rng) for _ in range(self.num_envs)])
        self.ee = np.tile([-0.002, 0.0], (self.num_envs, 1))
        self.sign = np.where(self.rng.rand(self.num_envs, self.n_obj) < 0.5, -1.0, 1.0)
        gs = self._state(np.tile([-0.193, 0.0018], (self.num_envs, 1)), self.goals, -0.16)
        q = np.stack([np.zeros_like(self.goals[..., 2])] * 2 + [np.sin(self.goals[..., 2] / 2), np.cos(self.goals[..., 2] / 2)], -1)
        return dict(goal_dlp=self._fake_dlp(gs), goal_state=gs, goal_xy=self.goals[..., :2].copy(),
                    goal_aa_z=wrap_angle(self.goals[..., 2]), goal_quat_init=q)

    def observe(self):
        S = self._state(self.ee, self.poses)
        h = self.poses[..., 2] / 2
        quat = self.sign[..., None] * np.stack([np.zeros_like(h), np.zeros_like(h), np.sin(h), np.cos(h)], -1)
        return dict(dlp=self._fake_dlp(S), state=S, ee=self.ee.copy(), xy=self.poses[..., :2].copy(),
                    z=np.full(self.poses.shape[:2], self.table_z + 0.015), quat=quat)

    def step(self, a):
        a = np.clip(np.asarray(a, np.float64), -1, 1)
        for e in range(self.num_envs):
            d = self.gain * fe.M_PER_UNIT * a[e, :2]
            if self.noise > 0 and np.linalg.norm(a[e, :2]) > 0:
                d = d + self.rng.normal(0, self.noise, 2)
            d = np.clip(self.ee[e] + d, -fe.REACH, fe.REACH) - self.ee[e]
            for j in range(self.n_obj):
                self.poses[e, j], _, _ = fe.sim_push(self.poses[e, j], self.ee[e], d, self.params)
            self.ee[e] = self.ee[e] + d
        ay, gy = wrap_angle(self.poses[..., 2]), wrap_angle(self.goals[..., 2])
        ok, o = legacy_ori_only_success(ay, gy)
        an, gn = ay / np.pi, gy / np.pi                       # isaac_env_wrappers.compute_reward, push_t branch
        dd = np.minimum(np.minimum(np.abs(an - gn), np.abs(an - (gn + 2))), np.abs((an + 2) - gn))
        fp = fullpose_success(self.poses[..., :2], ay, self.goals[..., :2], gy)["obj_success"]
        return dict(reward=(-2.0 * dd.mean(-1)).astype(np.float32), legacy_frac=ok.mean(-1).astype(np.float64),
                    hook_frac=fp.mean(-1).astype(np.float64))


# ----------------------------------------------------------------------------- collection
def run_batch(adapter, T, seed, n_obj=1, expert_cls=fe.FullPoseExpert, pool=None):
    """One reset + T expert steps on every env of the adapter. Returns per-env arrays (leading axis num_envs)."""
    nE = adapter.num_envs
    g = adapter.reset(seed)
    goal_yaw = wrap_angle(g["goal_aa_z"])            # canonical aa_z of the settled goal scene == yaw while flat
    goals = np.concatenate([g["goal_xy"], goal_yaw[..., None]], -1)
    phase_ids = {p: i for i, p in enumerate(getattr(sys.modules[expert_cls.__module__], "PHASES", fe.PHASES))}
    use_z = getattr(expert_cls, "uses_z", False)   # r1 expert: EE xyz input (z from the adapter when available)
    if pool is None:
        experts = [expert_cls(n_obj) for _ in range(nE)]
    else:
        pool.reset(nE, n_obj); experts = None
    o0 = adapter.observe(); P, F = o0["dlp"].shape[1:]
    out = dict(observations=np.zeros((nE, T, P, F), np.float32), state=np.zeros((nE, T + 1) + o0["state"].shape[1:], np.float32),
               actions=np.zeros((nE, T, 3), np.float32), rewards=np.zeros((nE, T), np.float32),
               poses=np.zeros((nE, T + 1, n_obj, 3)), ee=np.zeros((nE, T + 1, 2)), aa_z=np.zeros((nE, T + 1, n_obj)),
               tilt=np.zeros((nE, T + 1, n_obj)), z=np.zeros((nE, T + 1, n_obj)), phase=np.zeros((nE, T), np.int8),
               legacy_frac_t=np.zeros((nE, T)), hook_frac_t=np.zeros((nE, T)), act_ms=np.zeros(T))
    if getattr(adapter, "record_ee_z", False):
        out["ee_z"] = np.zeros((nE, T + 1))
    o = o0
    for t in range(T + 1):
        yaw = yaw_from_quat_xyzw(o["quat"])
        out["poses"][:, t] = np.concatenate([o["xy"], yaw[..., None]], -1); out["ee"][:, t] = o["ee"]
        out["aa_z"][:, t] = o["state"][:, 1:, 2]; out["tilt"][:, t] = tilt_from_quat_xyzw(o["quat"]); out["z"][:, t] = o["z"]
        out["state"][:, t] = o["state"]
        if "ee_z" in out:
            out["ee_z"][:, t] = o["ee_z"]
        if t == T:
            break
        out["observations"][:, t] = o["dlp"]
        a = np.zeros((nE, 3), np.float32); t0 = time.time()
        ee_in = np.concatenate([o["ee"], o["ee_z"][:, None]], 1) if (use_z and "ee_z" in o) else o["ee"]
        if pool is None:
            for e in range(nE):
                a[e], ph = experts[e].act(ee_in[e], out["poses"][e, t], goals[e])
                out["phase"][e, t] = phase_ids[ph]
        else:
            a, phs = pool.act(ee_in, out["poses"][:, t], goals)
            out["phase"][:, t] = [phase_ids[ph] for ph in phs]
        out["act_ms"][t] = 1e3 * (time.time() - t0) / nE
        out["actions"][:, t] = a
        s = adapter.step(a)
        out["rewards"][:, t], out["legacy_frac_t"][:, t], out["hook_frac_t"][:, t] = s["reward"], s["legacy_frac"], s["hook_frac"]
        o = adapter.observe()
    fp = fullpose_success(out["poses"][..., :2], out["poses"][..., 2], goals[:, None, :, :2], goals[:, None, :, 2])
    out.update(goal_dlp=g["goal_dlp"], goal_state=g["goal_state"], goal_pose=goals,
               goal_yaw_init_quat=yaw_from_quat_xyzw(g["goal_quat_init"]),
               fp_success_t=fp["success"], fp_frac_t=fp["success_frac"], pos_err_t=fp["pos_err"].astype(np.float32),
               yaw_err_t=fp["yaw_err"].astype(np.float32), seed=np.full(nE, seed, np.int64))
    if use_z:   # r1 expert: per-episode counters (ineffective pushes, escalations, bans, UNREACHABLE steps)
        st = pool.stats() if pool is not None else [x.stats for x in experts]
        out["expert_stats"] = np.array([[d[k] for k in sorted(d)] for d in st], np.int64)
        out["expert_stats_keys"] = np.array([sorted(st[0])] * nE)
    return out


def to_replay_buffer(batches, success="fullpose"):
    """Concatenate run_batch outputs into the exact push_t/1T pkl dict (see schema)."""
    cat = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    N, T = cat["actions"].shape[:2]
    if success == "fullpose":
        frac = cat["fp_frac_t"][:, -1]
    elif success == "legacy":
        frac = cat["legacy_frac_t"][:, -1]
    else:
        raise ValueError(success)
    return {"info_goal_success_frac": frac.astype(np.float64),
            "info_goals_reached": (frac == 1).astype(np.float64),
            "goals": np.ascontiguousarray(np.broadcast_to(cat["goal_dlp"][:, None], (N, T) + cat["goal_dlp"].shape[1:])).astype(np.float32),
            "observations": cat["observations"].astype(np.float32),
            "state_observations": cat["state"][:, :T].astype(np.float32),
            "state_goals": np.ascontiguousarray(np.broadcast_to(cat["goal_state"][:, None], (N, T) + cat["goal_state"].shape[1:])).astype(np.float32),
            "actions": cat["actions"].astype(np.float32), "rewards": cat["rewards"][..., None].astype(np.float32),
            "terminals": np.zeros((N, T, 1), np.int64)}, cat


SIDECAR_KEYS = ("poses", "ee", "aa_z", "tilt", "z", "phase", "goal_pose", "goal_yaw_init_quat", "fp_success_t", "fp_frac_t",
                "pos_err_t", "yaw_err_t", "legacy_frac_t", "hook_frac_t", "seed")


def summarize(cat, T, table_z, extra=None, phases=fe.PHASES):
    fs = cat["fp_success_t"]                       # (N, T+1); index t = state after t actions
    N = len(fs); ever = fs[:, 1:].any(1)
    first = np.where(ever, fs[:, 1:].argmax(1) + 1, -1)
    clamp = int((np.abs(cat["aa_z"]) >= CLIP_OBS - 1e-3).sum()); tilt_ev = int((cat["tilt"] > TILT_EVENT).sum())
    off = int((cat["z"] < table_z - 0.01).sum())
    flat = cat["tilt"] <= TILT_EVENT
    aa_vs_quat = np.abs(wrap_angle(cat["aa_z"] - cat["poses"][..., 2]))[flat]
    ph = np.bincount(cat["phase"].ravel(), minlength=len(phases)) / max(cat["phase"].size, 1)
    hook_agree = float(((cat["hook_frac_t"][:, -1] == 1) == fs[:, -1]).mean())
    s = dict(n_episodes=int(N), steps_per_episode=int(T),
             fullpose_success_final=float(fs[:, -1].mean()), fullpose_ever=float(ever.mean()),
             legacy_ori_success_final=float((cat["legacy_frac_t"][:, -1] == 1).mean()),
             hook_vs_quat_success_agreement=hook_agree,
             **{f"fullpose_success_at_{L}": float(fs[:, L].mean()) for L in (50, 100, 150, 200) if L <= T},
             steps_to_first_success_median=float(np.median(first[ever])) if ever.any() else None,
             steps_to_first_success_p90=float(np.percentile(first[ever], 90)) if ever.any() else None,
             final_pos_err_median=float(np.median(cat["pos_err_t"][:, -1])), final_yaw_err_median=float(np.median(cat["yaw_err_t"][:, -1])),
             clamp_events=clamp, tilt_events_gt_0p1rad=tilt_ev, off_table_events=off,
             aa_z_vs_quat_yaw_max_abs_err_flat=float(aa_vs_quat.max()) if aa_vs_quat.size else None,
             goal_settle_yaw_shift_max=float(np.abs(wrap_angle(cat["goal_pose"][..., 2] - cat["goal_yaw_init_quat"])).max()),
             phase_frac={p: round(float(ph[i]), 4) for i, p in enumerate(phases)},
             expert_act_ms_mean=float(cat["act_ms"].mean()) if "act_ms" in cat else None,
             acceptance_gate=dict(rule=">= 0.80 full-pose success at the final step and clamp_events == 0",
                                  passed=bool(fs[:, -1].mean() >= 0.8 and clamp == 0)))
    s.update(extra or {})
    return s


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=16, help="episodes"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="output directory"); ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--envs", type=int, default=16); ap.add_argument("--success", choices=("fullpose", "legacy"), default="fullpose")
    ap.add_argument("--keep", choices=("all", "success"), default="all", help="episodes written to the buffer pkl")
    ap.add_argument("--dry_run", action="store_true", help="CPU mock env (no Isaac Gym / CUDA)")
    ap.add_argument("--mock_noise", type=float, default=0.0); ap.add_argument("--strict", action="store_true",
                                                                                 help="discard chunks with mid-chunk GPU contention")
    ap.add_argument("--no_monitor", action="store_true", help="skip sub_eval.monitored (GPU path)")
    ap.add_argument("--goal_arm_park", action="store_true",
                    help="OPT-IN env.goalArmPark (gates_goalfix.json): goal T parked during the arm move-back; default off = legacy")
    ap.add_argument("--expert", choices=("orig", "r1", "r2"), default="orig",
                    help="r1 / r2 = fullpose_expert_r1 / _r2 (gates_expert_r1.json / gates_expert_r2.json); default = original expert")
    ap.add_argument("--workers", type=int, default=0, help="parallel expert processes (expert_pool.py); 0 = serial")
    ap.add_argument("--task_config", choices=("pusht1T_fp150",), default=None,
                    help="OPT-IN labeled config (gates_goalfix2.json): pusht1T_fp150 = 1T full pose, goalArmPark='raised', T=150")
    a = ap.parse_args(argv)
    park = True if a.goal_arm_park else False
    if a.task_config == "pusht1T_fp150":
        assert not a.goal_arm_park and a.T in (100, 150) and not a.dry_run, "pusht1T_fp150 fixes T=150 and the parking mode"
        a.T, park = 150, "raised"
    out = os.path.abspath(a.out); cdir = os.path.join(out, "chunks"); os.makedirs(cdir, exist_ok=True)
    n_batches = -(-a.n // a.envs); t_start = time.time()
    cfg = dict(n=a.n, seed=a.seed, T=a.T, envs=a.envs, success=a.success, keep=a.keep, dry_run=a.dry_run,
               expert_sha256=sha256(fe.__file__), collector_sha256=sha256(os.path.abspath(__file__)))
    if a.task_config:
        cfg["task_config"] = a.task_config; cfg["goal_arm_park"] = park
    expert_cls, phases = fe.FullPoseExpert, fe.PHASES
    if a.expert == "r1":
        import fullpose_expert_r1 as fe1
        expert_cls, phases = fe1.FullPoseExpertR1, fe1.PHASES
        cfg["expert"] = "r1"; cfg["expert_r1_sha256"] = sha256(fe1.__file__)
    if a.expert == "r2":
        import fullpose_expert_r1 as fe1
        import fullpose_expert_r2 as fe2
        expert_cls, phases = fe2.FullPoseExpertR2, fe2.PHASES
        cfg["expert"] = "r2"; cfg["expert_r2_sha256"] = sha256(fe2.__file__); cfg["expert_r1_sha256"] = sha256(fe1.__file__)
    if a.workers:
        cfg["workers"] = a.workers
    if a.goal_arm_park:
        cfg["goal_arm_park"] = True
        assert not a.dry_run, "--goal_arm_park needs the Isaac Gym env (the mock has no arm sweep)"
    todo = [b for b in range(n_batches) if not os.path.exists(os.path.join(cdir, "b%04d.pkl" % b))]
    if todo:
        adapter = (MockAdapter(a.T, a.envs, noise=a.mock_noise) if a.dry_run else
                   IsaacAdapter(a.T, a.envs, goal_arm_park=park) if park else IsaacAdapter(a.T, a.envs))
        monitored = None; pool = None
        if a.workers:
            from expert_pool import ExpertPool
            pool = ExpertPool(a.workers, expert_cls.__module__, expert_cls.__name__)
        if not a.dry_run and not a.no_monitor:
            sys.path.insert(0, os.path.join(ROOT, "experiments/submission"))
            from sub_eval import monitored  # noqa: F811  (imports isaacgym first; already loaded)
        for b in todo:
            sd = batch_seed(a.seed, b); t0 = time.time()
            if monitored is None:
                res, val = run_batch(adapter, a.T, sd, expert_cls=expert_cls, pool=pool), {"status": "UNMONITORED" if not a.dry_run else "DRY_RUN"}
            else:
                res, val = monitored(lambda: run_batch(adapter, a.T, sd, expert_cls=expert_cls, pool=pool))
            if res is None:
                print("chunk", b, val["status"], "-> stop; re-launch to resume", flush=True)
                if pool is not None:
                    pool.close()
                return 7
            if a.strict and val["status"] != "VALID":
                print("chunk", b, val["status"], "(strict) -> discarded; re-launch to resume", flush=True)
                if pool is not None:
                    pool.close()
                return 7
            res["chunk_meta"] = dict(batch=b, seed=sd, wall_s=time.time() - t0, **{k: v for k, v in val.items()})
            tmp = os.path.join(cdir, "b%04d.pkl.tmp" % b)
            pickle.dump(res, open(tmp, "wb"), protocol=4); os.replace(tmp, os.path.join(cdir, "b%04d.pkl" % b))
            print("chunk %d/%d seed %d %s fullpose %.3f wall %.0fs" % (b + 1, n_batches, sd, val["status"],
                  res["fp_success_t"][:, -1].mean(), time.time() - t0), flush=True)
        meta_env = adapter.meta; table_z = adapter.table_z
        if pool is not None:
            pool.close()
    else:
        meta_env, table_z = None, (MockAdapter.table_z if a.dry_run else 1.025)
    # ---- merge
    chunks = [pickle.load(open(os.path.join(cdir, "b%04d.pkl" % b), "rb")) for b in range(n_batches)]
    metas = [c.pop("chunk_meta") for c in chunks]
    for c in chunks:
        assert c["actions"].shape[1] == a.T, "chunk T mismatch: delete %s or pass the original --T" % cdir
    buf, cat = to_replay_buffer(chunks, a.success)
    cat = {k: (v if k == "act_ms" else v[:a.n]) for k, v in cat.items()}   # act_ms: per-step means of all chunks
    buf = {k: v[:a.n] for k, v in buf.items()}
    keep = np.ones(a.n, bool) if a.keep == "all" else cat["fp_success_t"][:, -1].astype(bool)
    buf = {k: v[keep] for k, v in buf.items()}
    bad = check_schema(buf, a.T)
    assert not bad, bad
    pickle.dump(buf, open(os.path.join(out, "panda_push_replay_buffer_dlp.pkl"), "wb"), protocol=4)
    np.savez_compressed(os.path.join(out, "fullpose_sidecar.npz"), kept=keep,
                        **{k: cat[k] for k in SIDECAR_KEYS + tuple(k for k in ("ee_z", "expert_stats", "expert_stats_keys") if k in cat)})
    summ = summarize(cat, a.T, table_z, phases=phases, extra=dict(
        config=cfg, env=meta_env, n_written=int(keep.sum()), chunk_status=[m.get("status") for m in metas],
        contended_chunks=int(sum(m.get("status") not in ("VALID", "DRY_RUN", "UNMONITORED") for m in metas)),
        wall_s_chunks=float(sum(m["wall_s"] for m in metas)), wall_s_this_call=time.time() - t_start,
        outputs=dict(buffer="panda_push_replay_buffer_dlp.pkl", sidecar="fullpose_sidecar.npz")))
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)
    print(json.dumps({k: summ[k] for k in ("n_episodes", "n_written", "fullpose_success_final", "legacy_ori_success_final",
                                           "clamp_events", "tilt_events_gt_0p1rad", "off_table_events",
                                           "steps_to_first_success_median", "acceptance_gate", "contended_chunks")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
