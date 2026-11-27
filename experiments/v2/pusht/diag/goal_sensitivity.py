"""Diagnostic 3 (PI 2026-11-27): does the frozen fp150 policy (state_final, EMA, NFE 4 Euler) respond appropriately to the
desired rotation? Offline, CPU, no environment rollouts.

States: held-out scenes (never trained on) from expert_r2_val128 (seed 9870, expert states) and fp150_eval_final_9990
(seed 9990, the policy's own closed-loop states, incl. 'position nearly right, yaw wrong' states).
Counterfactual goals: ONLY real captured goal images (DLP of a real goal scene) from fp150_r2_2000 episodes, so every goal
feature is a legitimate encoding. Per state two sets:
  YAW set  : goals whose captured position is within 4 cm of the state's own goal position, spanning yaw
  POS set  : goals whose yaw is within 0.25 rad of the state's own goal yaw, at 4-15 cm from its goal position (control)
Noise control: every (state, goal) query uses the SAME initial noise x0 per state (conditional_sample(noise=...)), so
differences between goals are caused by the goal only; noise-only variability = same state + own goal, 8 noise draws.
Measures: first-action change vs goal change; goal-induced action component (action minus the per-state mean over the
goal set) compared with the privileged r2 expert's goal-induced component (fresh FullPoseExpertR2.act at that state,
diagnostic reference only); predicted future T pose (transformer yaw/xy probe on the predicted particles of plan rows
1..3) -> predicted rotation direction vs the required one, predicted rotation vs translation; commanded torque proxy
(EE lever arm about the T centre x command direction) sign vs required rotation for near-contact states.
-> results/diag_goal_sensitivity.json"""
import json, os, pickle, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.dirname(HERE); ROOT = os.path.abspath(os.path.join(PT, "..", "..", ".."))
sys.path[:0] = [HERE, PT, os.path.join(ROOT, "diffuser"), ROOT]
os.environ["EC_LOAD_WEIGHTS_ONLY"] = "1"
torch.set_num_threads(16)
from fullpose_metric import wrap_angle  # noqa: E402
from goalfix_check import ee_to_T  # noqa: E402
import fullpose_expert_r2 as r2  # noqa: E402
from orientation_probe_tf import Probe  # noqa: E402

OUT = os.path.join(PT, "results", "diag_goal_sensitivity.json")
RUN = "pusht_fp150/PushT_1C_dlp_adalnpint_H5_T4_seed42"
rng = np.random.RandomState(0)


def load_model():
    import diffuser.utils as utils
    from diffuser.utils import config as _cfg
    _call = _cfg.Config.__call__
    def _cpu_call(self, *a, **k):   # pickled configs carry device cuda:0; load the same weights on the CPU
        self._device = "cpu" if self._device else self._device
        return _call(self, *a, **k)
    _cfg.Config.__call__ = _cpu_call
    _tl = torch.load
    torch.load = lambda *a, **k: _tl(*a, **{**k, "map_location": "cpu"})
    utils.set_global_device("cpu"); os.chdir(ROOT)
    exp = utils.load_diffusion("data", "panda_push", RUN, epoch="final", device="cpu", seed=0, is_diffusion=True)
    diff = exp.ema.to("cpu").eval()
    return diff, exp.dataset.normalizer


def main():
    t0 = time.time()
    diff, nz = load_model(); ad = diff.action_dim; H = diff.horizon
    probe = Probe(); probe.load_state_dict(torch.load(os.path.join(HERE, "orientation_probe_tf_current.pt"))); probe.eval()
    tr = pickle.load(open(os.path.join(PT, "data/fp150_r2_2000/panda_push_replay_buffer_dlp.pkl"), "rb"))
    trs = np.load(os.path.join(PT, "data/fp150_r2_2000/fullpose_sidecar.npz"))
    G_img = tr["goals"][:, 0].astype(np.float32); G_pose = trs["goal_pose"][:, 0]; del tr
    nG = lambda x: nz.normalize(x.reshape(len(x), -1), "observations").astype(np.float32)  # noqa: E731

    def sample(obs, goals, noise):
        """obs (40,10), goals (k,40,10), noise (H, D) -> actions (k,H,3), predicted obs (k,H,40,10)"""
        k = len(goals); o = np.repeat(nG(obs[None]), k, 0); g = nG(goals)
        cond = {0: torch.from_numpy(o), H - 1: torch.from_numpy(g)}
        x0 = torch.from_numpy(np.repeat(noise[None], k, 0))
        with torch.no_grad():
            s = diff.conditional_sample(cond, noise=x0, n_steps=4, sort_by_value=False, verbose=False)
        tr_ = s.trajectories.numpy()
        A = nz.unnormalize(tr_[..., :ad], "actions"); O = nz.unnormalize(tr_[..., ad:], "observations").reshape(k, H, 40, 10)
        return A, O

    def probe_pose(O):
        with torch.no_grad():
            P = probe(torch.from_numpy(O.reshape(-1, 40, 10).astype(np.float32))).numpy()
        return np.stack([P[:, 2] / 5, P[:, 3] / 5, np.arctan2(P[:, 1], P[:, 0])], -1).reshape(*O.shape[:-2], 3)

    def expert_act(ee, ez, pose, goal):
        e = r2.FullPoseExpertR2(1); a, ph = e.act(np.array([ee[0], ee[1], ez]), pose[None], goal[None]); return np.asarray(a)[:2], ph

    # ---------------- held-out states
    S = []
    for name, D in (("val_expert_9870", "data/expert_r2_val128"), ("eval_policy_9990", "data/fp150_eval_final_9990")):
        b = pickle.load(open(os.path.join(PT, D, "panda_push_replay_buffer_dlp.pkl"), "rb")); d = np.load(os.path.join(PT, D, "fullpose_sidecar.npz"))
        po, ee, gp = d["poses"][:, :, 0], d["ee"], d["goal_pose"][:, 0]; ez = d["ee_z"] if "ee_z" in d.files else np.full(ee.shape[:2], 1.045)
        pe = np.linalg.norm(po[..., :2] - gp[:, None, :2], axis=-1); ye = np.abs(wrap_angle(po[..., 2] - gp[:, None, 2]))
        cand = []
        for i in range(len(gp)):
            for t in (0, 15, 30, 60, 100):
                kind = "pos_close_yaw_wrong" if (pe[i, t] < 0.03 and ye[i, t] > 0.5) else ("unsolved" if (pe[i, t] > 0.02 or ye[i, t] > 0.3) else None)
                if kind:
                    cand.append((i, t, kind))
        # all 'pos_close_yaw_wrong' (up to 80) + 60 random unsolved
        pc = [c for c in cand if c[2] == "pos_close_yaw_wrong"]; un = [c for c in cand if c[2] == "unsolved"]
        pick = [pc[j] for j in rng.permutation(len(pc))[:80]] + [un[j] for j in rng.permutation(len(un))[:60]]
        for i, t, kind in pick:
            S.append(dict(src=name, ep=int(i), t=int(t), kind=kind, obs=b["observations"][i, t].astype(np.float32), pose=po[i, t], ee=ee[i, t], ez=float(ez[i, t]),
                          goal_img=b["goals"][i, 0].astype(np.float32), goal=gp[i], pe=float(pe[i, t]), ye=float(ye[i, t]),
                          dist=float(ee_to_T(ee[i, t], po[i, t, 0], po[i, t, 1], po[i, t, 2]))))
    print("states", len(S), {k: sum(s["kind"] == k for s in S) for k in ("pos_close_yaw_wrong", "unsolved")}, flush=True)

    rows = []
    for n, s in enumerate(S):
        dpos = np.linalg.norm(G_pose[:, :2] - s["goal"][:2], axis=1); dyaw = np.abs(wrap_angle(G_pose[:, 2] - s["goal"][2]))
        yaw_set = np.where(dpos < 0.04)[0]
        if len(yaw_set) > 14:   # spread over yaw
            yaw_set = yaw_set[np.argsort(G_pose[yaw_set, 2])][np.linspace(0, len(yaw_set) - 1, 14).astype(int)]
        pos_set = np.where((dyaw < 0.25) & (dpos > 0.04) & (dpos < 0.15))[0]
        if len(pos_set) > 14:
            pos_set = rng.choice(pos_set, 14, replace=False)
        if len(yaw_set) < 5 or len(pos_set) < 5:
            continue
        noise = rng.randn(H, diff.transition_dim).astype(np.float32)
        r = dict(src=s["src"], ep=s["ep"], t=s["t"], kind=s["kind"], pe=s["pe"], ye=s["ye"], dist=s["dist"])
        # noise-only variability (own goal, 8 noise draws)
        An = np.stack([sample(s["obs"], s["goal_img"][None], rng.randn(H, diff.transition_dim).astype(np.float32))[0][0, 0, :2] for _ in range(8)])
        r["noise_action_sd"] = float(np.linalg.norm(An - An.mean(0), axis=1).mean())
        cur = probe_pose(s["obs"][None, None])[0, 0]
        for setname, idx in (("yaw", yaw_set), ("pos", pos_set)):
            A, O = sample(s["obs"], G_img[idx], noise); a0 = A[:, 0, :2]
            Pp = probe_pose(O[:, 1:4])                 # predicted T pose at plan rows 1..3
            E = np.stack([expert_act(s["ee"], s["ez"], s["pose"], G_pose[j])[0] for j in idx])
            ca, ce = a0 - a0.mean(0), E - E.mean(0)
            need = wrap_angle(G_pose[idx, 2] - s["pose"][2])                    # required rotation (true current yaw)
            pred_rot = wrap_angle(Pp[:, -1, 2] - cur[2]); pred_tr = np.linalg.norm(Pp[:, -1, :2] - cur[:2], axis=1)
            lever = s["ee"] - s["pose"][:2]; torque = lever[0] * a0[:, 1] - lever[1] * a0[:, 0]   # z of lever x command
            torque_e = lever[0] * E[:, 1] - lever[1] * E[:, 0]
            big = np.abs(need) > 0.5
            r[setname] = dict(
                n_goals=int(len(idx)), goal_yaw_spread=float(np.ptp(G_pose[idx, 2])), goal_pos_spread_cm=float(100 * np.ptp(dpos[idx])),
                action_goal_sd=float(np.linalg.norm(ca, axis=1).mean()),
                expert_goal_sd=float(np.linalg.norm(ce, axis=1).mean()),
                cos_goal_component_policy_vs_expert=float((ca * ce).sum() / (np.linalg.norm(ca) * np.linalg.norm(ce) + 1e-12)),
                mean_cos_action_policy_vs_expert=float(np.mean((a0 * E).sum(1) / (np.linalg.norm(a0, axis=1) * np.linalg.norm(E, axis=1) + 1e-12))),
                pred_rot_sign_correct=float((np.sign(pred_rot[big]) == np.sign(need[big])).mean()) if big.any() else None,
                pred_rot_abs_mean=float(np.abs(pred_rot).mean()), pred_trans_mean_cm=float(100 * pred_tr.mean()),
                corr_pred_rot_vs_need=float(np.corrcoef(pred_rot, need)[0, 1]) if np.std(need) > 1e-6 and np.std(pred_rot) > 1e-9 else None,
                torque_sign_correct_policy=float((np.sign(torque[big]) == np.sign(need[big])).mean()) if big.any() else None,
                torque_sign_correct_expert=float((np.sign(torque_e[big]) == np.sign(need[big])).mean()) if big.any() else None,
                n_need_gt_0p5=int(big.sum()))
        rows.append(r)
        if n % 20 == 0:
            print(n, "%.0fs" % (time.time() - t0), json.dumps({k: (r[k] if not isinstance(r[k], dict) else {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                                                                   for kk, vv in r[k].items() if kk in ("action_goal_sd", "expert_goal_sd", "cos_goal_component_policy_vs_expert", "pred_rot_sign_correct", "torque_sign_correct_policy")})
                                                         for k in ("kind", "noise_action_sd", "yaw", "pos")}), flush=True)

    def agg(sel, setname, key):
        v = [r[setname][key] for r in sel if r[setname][key] is not None]
        return None if not v else dict(mean=round(float(np.mean(v)), 4), median=round(float(np.median(v)), 4), n=len(v))
    R = dict(note=__doc__.split("\n")[0], checkpoint=RUN + "/state_final.pt (EMA, NFE 4 Euler, fixed noise per state)", n_states=len(rows), groups={})
    for gname, sel in (("all", rows), ("pos_close_yaw_wrong", [r for r in rows if r["kind"] == "pos_close_yaw_wrong"]),
                       ("unsolved_random", [r for r in rows if r["kind"] == "unsolved"]),
                       ("near_contact_3cm", [r for r in rows if r["dist"] < 0.03]),
                       ("policy_states", [r for r in rows if r["src"] == "eval_policy_9990"]), ("expert_states", [r for r in rows if r["src"] == "val_expert_9870"])):
        R["groups"][gname] = dict(n=len(sel), noise_action_sd=dict(mean=round(float(np.mean([r["noise_action_sd"] for r in sel])), 4)) if sel else None,
                                  **{s_: {k: agg(sel, s_, k) for k in ("action_goal_sd", "expert_goal_sd", "cos_goal_component_policy_vs_expert",
                                                                        "mean_cos_action_policy_vs_expert", "pred_rot_sign_correct", "pred_rot_abs_mean",
                                                                        "pred_trans_mean_cm", "corr_pred_rot_vs_need", "torque_sign_correct_policy",
                                                                        "torque_sign_correct_expert")} for s_ in ("yaw", "pos")})
    R["rows"] = rows; R["wall_s"] = round(time.time() - t0)
    json.dump(R, open(OUT, "w"), indent=1)
    for g, v in R["groups"].items():
        print(g, json.dumps(v))


if __name__ == "__main__":
    main()
