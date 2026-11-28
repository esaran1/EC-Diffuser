"""P1 feasibility, PushT stage A (CPU torch; plan_p1_feasibility.json).
1. DLP probes (policy-available estimators; simulator labels used only to train them): T pose = existing transformer probe
   (pusht/diag/orientation_probe_tf_current.pt); EE xy = a new probe of the same architecture trained here on fp150_r2_2000
   episodes 0-1799 (early stop on 1800-1999). Estimates written for every logged transition of the source runs.
2. Difficult held-out states of the frozen baseline (seed 9990): S1 / S2 / S3 (see plan); K = 16 candidate plans each
   (independent noise), first action a0 stored.
-> consolidation/p1_pusht_stageA.npz"""
import os, pickle, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE); PT = os.path.join(V2, "pusht")
sys.path[:0] = [os.path.join(PT, "diag"), PT]
os.environ["EC_LOAD_WEIGHTS_ONLY"] = "1"; torch.set_num_threads(16)
from orientation_probe_tf import Probe, train as probe_train, predict as probe_predict  # noqa: E402
from offline_rot_check import loader  # noqa: E402
from goalfix_check import ee_to_T  # noqa: E402
from fullpose_metric import wrap_angle  # noqa: E402

SRC = {"expert_9900": "data/fp150_r2_2000", "curve100k_9980": "data/fp150_curve_100000_9980", "curve200k_9980": "data/fp150_curve_200000_9980",
       "curve300k_9980": "data/fp150_curve_300000_9980", "curve400k_9980": "data/fp150_curve_400000_9980",
       "explore_ctl_9975": "data/fp150_rot_explore_ctl_9975", "explore_rot_9975": "data/fp150_rot_explore_rot_9975", "eval_9990": "data/fp150_eval_final_9990"}
K = 16


def load(D):
    b = pickle.load(open(os.path.join(PT, D, "panda_push_replay_buffer_dlp.pkl"), "rb")); d = np.load(os.path.join(PT, D, "fullpose_sidecar.npz"))
    return b, d


def main():
    t0 = time.time(); rs = np.random.RandomState(0); out = {}
    tp = Probe(); tp.load_state_dict(torch.load(os.path.join(PT, "diag/orientation_probe_tf_current.pt"))); tp.eval()
    # ---- EE probe
    b, d = load(SRC["expert_9900"]); O = b["observations"][:, ::3].astype(np.float32); E = d["ee"][:, :150:3]
    tgt = lambda e: np.concatenate([np.zeros(e.shape[:-1] + (2,), np.float32), (5 * e).astype(np.float32)], -1)  # noqa: E731
    ep = probe_train(O[:1800].reshape(-1, 40, 10), tgt(E[:1800]).reshape(-1, 4), O[1800:].reshape(-1, 40, 10), tgt(E[1800:]).reshape(-1, 4), epochs=8)
    ep.eval(); torch.save(ep.state_dict(), os.path.join(HERE, "p1_ee_probe.pt"))
    hv = probe_predict(ep, O[1800:].reshape(-1, 40, 10))[:, 2:] / 5; out["ee_probe_heldout_median_cm"] = np.array(100 * np.median(np.linalg.norm(hv - E[1800:].reshape(-1, 2), axis=1)))
    print("EE probe held-out median cm", float(out["ee_probe_heldout_median_cm"]), "%.0fs" % (time.time() - t0), flush=True)
    del O, E
    # ---- estimates for every source
    for name, D in SRC.items():
        b, d = load(D); N, T = b["actions"].shape[:2]; obs = b["observations"].reshape(-1, 40, 10).astype(np.float32)
        Pt = probe_predict(tp, obs); Pe = probe_predict(ep, obs); Pg = probe_predict(tp, b["goals"][:, 0].astype(np.float32))
        out[f"{name}__estT"] = np.stack([Pt[:, 2] / 5, Pt[:, 3] / 5, np.arctan2(Pt[:, 1], Pt[:, 0])], -1).reshape(N, T, 3).astype(np.float32)
        out[f"{name}__estEE"] = (Pe[:, 2:] / 5).reshape(N, T, 2).astype(np.float32)
        out[f"{name}__estG"] = np.stack([Pg[:, 2] / 5, Pg[:, 3] / 5, np.arctan2(Pg[:, 1], Pg[:, 0])], -1).astype(np.float32)
        print("estimates", name, N, "%.0fs" % (time.time() - t0), flush=True)
    # ---- difficult states of the frozen baseline (seed 9990)
    b, d = load(SRC["eval_9990"]); A = b["actions"]; N, T = A.shape[:2]
    po, ee, gp, fs = d["poses"][:, :, 0], d["ee"], d["goal_pose"][:, 0], d["fp_success_t"].astype(bool); ok = fs[:, T]
    pe = np.linalg.norm(po[..., :2] - gp[:, None, :2], axis=-1); ye = np.abs(wrap_angle(po[..., 2] - gp[:, None, 2])); need = wrap_angle(gp[:, None, 2] - po[:, :T, 2])
    dist = np.array([[ee_to_T(ee[i, t], *po[i, t]) for t in range(T)] for i in range(N)])
    cmd = A[..., :2] * 0.125; cn = np.linalg.norm(cmd, axis=-1); lev = ee[:, :T] - po[:, :T, :2]
    tau = np.sign(lev[..., 0] * cmd[..., 1] - lev[..., 1] * cmd[..., 0])
    moving = (np.linalg.norm(np.diff(po[..., :2], axis=1), axis=-1) > 0.001) | (np.abs(wrap_angle(np.diff(po[..., 2], axis=1))) > 0.01)
    near = dist < 0.03
    cls = {"S1_pos_close_yaw_wrong": (pe[:, :T] < 0.03) & (ye[:, :T] > 0.5) & ~fs[:, :T],
           "S2_stalled_contact": near & (cn >= 0.005) & ~moving & ~ok[:, None],
           "S3_wrong_torque_contact": near & (cn >= 0.005) & (np.abs(need) > 0.4) & (tau != np.sign(need)) & ~fs[:, :T]}
    pick = []
    for cname, m in cls.items():
        idx = np.argwhere(m); rs.shuffle(idx); per = {}; sel = []
        for i, t in idx:
            if per.get(i, 0) < 3:
                per[i] = per.get(i, 0) + 1; sel.append((i, t))
            if len(sel) >= 200:
                break
        pick += [(cname, i, t) for i, t in sel]; print(cname, "available", int(m.sum()), "picked", len(sel), flush=True)
    diff, nz = loader()("pusht_fp150/PushT_1C_dlp_adalnpint_H5_T4_seed42", "final"); H, ad, Dm = diff.horizon, diff.action_dim, diff.transition_dim
    cand = np.zeros((len(pick), K, 3), np.float32); tl = []
    for j0 in range(0, len(pick), 16):
        chunk = pick[j0:j0 + 16]
        o = np.concatenate([np.repeat(b["observations"][i, t][None], K, 0) for _, i, t in chunk]).astype(np.float32)
        g = np.concatenate([np.repeat(b["goals"][i, 0][None], K, 0) for _, i, t in chunk]).astype(np.float32)
        on = nz.normalize(o.reshape(len(o), -1), "observations").astype(np.float32); gn = nz.normalize(g.reshape(len(g), -1), "observations").astype(np.float32)
        noise = torch.from_numpy(rs.randn(len(o), H, Dm).astype(np.float32)); t1 = time.time()
        with torch.no_grad():
            s = diff.conditional_sample({0: torch.from_numpy(on), H - 1: torch.from_numpy(gn)}, noise=noise, n_steps=4, sort_by_value=False, verbose=False)
        tl.append((time.time() - t1, len(o)))
        cand[j0:j0 + len(chunk)] = nz.unnormalize(s.trajectories.numpy()[:, 0, :ad], "actions").reshape(len(chunk), K, ad)
    out.update(pick_class=np.array([c for c, _, _ in pick]), pick_ep=np.array([i for _, i, _ in pick]), pick_t=np.array([t for _, _, t in pick]),
               cand=cand, executed=np.stack([A[i, t] for _, i, t in pick]), cpu_sample_s_per_256=np.array([s_ / n_ * 256 for s_, n_ in tl]))
    np.savez_compressed(os.path.join(HERE, "p1_pusht_stageA.npz"), **out); print("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
