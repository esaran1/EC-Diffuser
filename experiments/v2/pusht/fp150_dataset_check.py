"""Physical-validity and training-window checks for the pusht1T_fp150 demonstration dataset (gates_expert_r2.json,
dataset section; checks as pre-registered in gates_expert_r1.json dataset_if_gate_passes). CPU only.
Usage: fp150_dataset_check.py --data data/fp150_r2_2000 -> results/fp150_dataset_record.json"""
import argparse, hashlib, json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "diffuser")]
from goalfix_check import wilson  # noqa: E402
from fullpose_metric import wrap_angle  # noqa: E402

OUT = os.path.join(HERE, "results", "fp150_dataset_record.json")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--horizon", type=int, default=5)
    a = ap.parse_args(); D = os.path.abspath(a.data)
    pkl = os.path.join(D, "panda_push_replay_buffer_dlp.pkl")
    buf = pickle.load(open(pkl, "rb")); sc = np.load(os.path.join(D, "fullpose_sidecar.npz")); summ = json.load(open(os.path.join(D, "summary.json")))
    N, T = buf["actions"].shape[:2]
    R = dict(dataset=os.path.relpath(pkl, ROOT), sha256=hashlib.sha256(open(pkl, "rb").read()).hexdigest(), bytes=os.path.getsize(pkl),
             n_episodes=int(N), T=int(T), keys={k: [list(v.shape), str(v.dtype)] for k, v in buf.items()}, collection=summ["config"],
             chunk_status_counts={s: summ["chunk_status"].count(s) for s in set(summ["chunk_status"])}, checks={})
    C = R["checks"]
    # ---- success flags
    ok = buf["info_goals_reached"].astype(bool); k = int(ok.sum())
    C["success"] = dict(fullpose_final=k / N, k=k, wilson95=wilson(k, N), flags_match_sidecar=bool((ok == sc["fp_success_t"][:, -1]).all()),
                        success_at_100=float(sc["fp_success_t"][:, 100].mean()), legacy_orientation_final=summ["legacy_ori_success_final"])
    # ---- physical validity
    ee, po = sc["ee"], sc["poses"][:, :, 0]
    ee_jump = np.linalg.norm(np.diff(ee, axis=1), axis=-1).max(); t_jump = np.linalg.norm(np.diff(po[..., :2], axis=1), axis=-1).max()
    C["physical"] = dict(clamp_events=summ["clamp_events"], tilt_events_gt_0p1rad=summ["tilt_events_gt_0p1rad"],
                         episodes_with_tilt=int((sc["tilt"][..., 0] > 0.1).any(1).sum()), off_table_events=summ["off_table_events"],
                         max_ee_step_m=float(ee_jump), max_T_step_m=float(t_jump), no_teleport=bool(ee_jump <= 0.12 and t_jump <= 0.12),
                         goal_settle_yaw_shift_max=summ["goal_settle_yaw_shift_max"],
                         passed=bool(summ["clamp_events"] == 0 and ee_jump <= 0.12 and t_jump <= 0.12))
    # ---- alignment: obs t -> action t -> obs t+1
    so = buf["state_observations"]; A = buf["actions"]
    C["state_ee_row_equals_sidecar_ee"] = float(np.abs(so[:, :, 0, :2] - ee[:, :T]).max())
    dE = ee[:, 1:] - ee[:, :-1]
    def corr(x, y):
        x = x - x.mean(); y = y - y.mean(); return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))
    C["action_alignment"] = dict(corr_dEE_t_vs_action_t=corr(dE[:, :, 0], A[:, :, 0]),
                                 corr_dEE_t_vs_action_tm1=corr(dE[:, 1:, 0], A[:, :-1, 0]),
                                 corr_dEE_t_vs_action_tp1=corr(dE[:, :-1, 0], A[:, 1:, 0]))
    C["action_alignment"]["passed"] = bool(C["action_alignment"]["corr_dEE_t_vs_action_t"] > max(C["action_alignment"]["corr_dEE_t_vs_action_tm1"],
                                                                                                  C["action_alignment"]["corr_dEE_t_vs_action_tp1"]) + 0.2)
    sg = buf["state_goals"]; g = buf["goals"]
    C["goal_rows"] = dict(goals_constant=bool(np.abs(g - g[:, :1]).max() == 0), state_goals_constant=bool(np.abs(sg - sg[:, :1]).max() == 0),
                          goal_T_row_vs_goal_pose_xy=float(np.abs(sg[:, 0, 1, :2] - sc["goal_pose"][:, 0, :2]).max()),
                          goal_T_row_aa_vs_goal_yaw=float(np.abs(wrap_angle(sg[:, 0, 1, 2] - sc["goal_pose"][:, 0, 2])).max()),
                          goal_EE_row_mean=sg[:, 0, 0, :2].mean(0).round(4).tolist(), goal_EE_row_std=sg[:, 0, 0, :2].std(0).round(5).tolist())
    C["terminals_all_zero"] = bool((buf["terminals"] == 0).all())
    C["a_z_range"] = [float(A[..., 2].min()), float(A[..., 2].max())]
    # ---- through the real training dataset class
    from diffuser.datasets.sequence import GoalDataset
    ds = GoalDataset(dataset_path=pkl, horizon=a.horizon, max_path_length=T, max_n_episodes=max(N, 5000), use_padding=True,
                     normalizer="SafeLimitsNormalizer", particle_normalizer="ParticleLimitsNormalizer")
    n_succ = len(ds.successful_episode_idxes)
    C["goaldataset"] = dict(n_episodes=int(ds.n_episodes), n_windows=int(len(ds)), path_lengths_all_T=bool((ds.path_lengths[:N] == T).all()),
                            successful_episode_idxes=int(n_succ), equals_info_goals_reached=bool(n_succ == k),
                            observation_dim=int(ds.observation_dim), action_dim=int(ds.action_dim), particle_dim=int(ds.particle_dim))
    # window semantics: rows 0..h-2 = obs[start:start+h-1], last row = goal (true goal if successful, else final obs), actions shifted
    rng = np.random.RandomState(0); bad = 0; pad = 0
    for idx in rng.choice(len(ds), 400, replace=False).tolist() + [len(ds) - 1]:
        p, st, en = ds.indices[idx]; b = ds[idx]; tr = b.trajectories; ad = ds.action_dim
        L = ds.path_lengths[p]; ae = min(en, L); padn = en - ae; pad += int(padn > 0)
        obs = ds.fields.normed_observations[p, st:ae - 1]
        goal = ds.fields.normed_goals[p, L - 1] if p in ds.successful_episode_idxes else ds.fields.normed_observations[p, L - 1]
        ok_w = np.allclose(tr[:len(obs), ad:], obs) and np.allclose(tr[len(obs), ad:], goal) \
            and np.allclose(tr[:len(obs), :ad], ds.fields.normed_actions[p, st:ae - 1]) and tr.shape[0] == a.horizon
        bad += int(not ok_w)
    C["goaldataset"]["window_checks"] = dict(n_checked=401, n_bad=bad, n_padded=pad,
                                             note="GoalDataset: last row = goal (hindsight final obs for unsuccessful episodes) with the normalised zero action; windows that run past the episode end repeat the goal row (library behaviour, as for the original data)")
    nz = ds.normalizer
    C["normalizer"] = {k_: dict(mins=np.asarray(v.mins).round(4).tolist()[:12], maxs=np.asarray(v.maxs).round(4).tolist()[:12])
                       for k_, v in nz.normalizers.items() if hasattr(v, "mins")}
    C["normalizer_actions_raw_range"] = dict(min=A.reshape(-1, 3).min(0).round(4).tolist(), max=A.reshape(-1, 3).max(0).round(4).tolist())
    R["all_checks_pass"] = bool(C["physical"]["passed"] and C["action_alignment"]["passed"] and C["goal_rows"]["goals_constant"]
                                and C["goal_rows"]["state_goals_constant"] and C["terminals_all_zero"] and C["goaldataset"]["equals_info_goals_reached"]
                                and C["goaldataset"]["window_checks"]["n_bad"] == 0 and C["state_ee_row_equals_sidecar_ee"] < 1e-5
                                and C["success"]["flags_match_sidecar"])
    json.dump(R, open(OUT, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps({k_: R[k_] for k_ in ("n_episodes", "all_checks_pass")}), json.dumps(C["success"]), json.dumps(C["physical"]))


if __name__ == "__main__":
    main()
