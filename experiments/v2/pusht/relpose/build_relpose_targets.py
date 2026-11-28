"""Training-only auxiliary targets for gates_fp150_relpose.json (CPU).
For every GoalDataset window (episode p, start s in 0..148; row 0 = observations[p, s] = the scene BEFORE action s):
  current pose  c = sidecar poses[p, s]  (unclamped quaternion yaw)
  goal pose     g = captured goal_pose[p]          if info_goals_reached[p] == 1   (the window's goal row = goals[p])
                    sidecar poses[p, 149]           otherwise (hindsight: GoalDataset uses observations[p, path_length-1]
                                                     = observations[p, 149], the scene before the last action)
  raw target    [cos(dyaw), sin(dyaw), gx - cx, gy - cy],  dyaw = wrap(g_yaw - c_yaw), world frame (the action frame)
  stored        (raw - mean) / std per component over all windows (equal scale; the aux loss averages the 4 MSEs)
-> data/fp150_r2_2000/relpose_targets.npz (targets [2000, 149, 4] float32, mean, std, raw-stat record)"""
import json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.dirname(HERE); sys.path.insert(0, PT)
from fullpose_metric import wrap_angle
D = os.path.join(PT, "data/fp150_r2_2000")
d = np.load(os.path.join(D, "fullpose_sidecar.npz")); b = pickle.load(open(os.path.join(D, "panda_push_replay_buffer_dlp.pkl"), "rb"))
ok = b["info_goals_reached"].astype(bool); po = d["poses"][:, :, 0]; N = len(ok); S = 149
assert (ok == d["fp_success_t"][:, -1].astype(bool)).all()
cur = po[:, :S]
goal = np.where(ok[:, None], d["goal_pose"][:, 0], po[:, 149])                       # [N, 3]
dyaw = wrap_angle(goal[:, None, 2] - cur[..., 2])
raw = np.stack([np.cos(dyaw), np.sin(dyaw), goal[:, None, 0] - cur[..., 0], goal[:, None, 1] - cur[..., 1]], -1).astype(np.float64)
mu, sd = raw.reshape(-1, 4).mean(0), raw.reshape(-1, 4).std(0)
T = ((raw - mu) / sd).astype(np.float32)
np.savez_compressed(os.path.join(D, "relpose_targets.npz"), targets=T, mean=mu, std=sd, goal_pose_used=goal, success=ok)
rec = dict(shape=list(T.shape), raw_mean=mu.round(5).tolist(), raw_std=sd.round(5).tolist(), standardized_std=T.reshape(-1, 4).std(0).round(4).tolist(),
           n_success_episodes=int(ok.sum()), n_hindsight_episodes=int((~ok).sum()), components=["cos dyaw", "sin dyaw", "dx (m)", "dy (m)"])
json.dump(rec, open(os.path.join(PT, "results", "fp150_relpose_targets_record.json"), "w"), indent=1); print(json.dumps(rec))
