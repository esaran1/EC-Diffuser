"""Training-time window labels for the rotation-sampling arm (gates_fp150_rot.json). CPU only.
A GoalDataset window (episode p, start s) covers actions s..s+3 (transitions s -> s+4) and is conditioned on the captured goal
(successful episodes) or the hindsight final pose (failed episodes). Label ROT = some transition t in [s, s+3] is
rotation-producing (|dyaw| > 0.02 rad and 0.05 m * |dyaw| > T displacement) AND rotates toward the window's goal yaw.
Labels come from the simulator logs of the demonstrations (sidecar) and only set how often a window is sampled; the
policy's inputs are unchanged. Output: repeats [N, 149] int (treatment: K for ROT windows, 1 otherwise).
Usage: build_rotation_repeats.py --target 0.25 -> data/fp150_r2_2000/rotation_repeats.npz"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.dirname(HERE); sys.path.insert(0, PT)
from fullpose_metric import wrap_angle
ap = argparse.ArgumentParser(); ap.add_argument("--target", type=float, default=0.25); a = ap.parse_args()
d = np.load(os.path.join(PT, "data/fp150_r2_2000/fullpose_sidecar.npz")); po = d["poses"][:, :, 0]; ok = d["fp_success_t"][:, -1].astype(bool)
N, T1 = po.shape[:2]; T = T1 - 1
dyaw = wrap_angle(np.diff(po[..., 2], axis=1)); dxy = np.linalg.norm(np.diff(po[..., :2], axis=1), axis=-1)
gyaw = np.where(ok, d["goal_pose"][:, 0, 2], po[:, T, 2])               # window goal: captured (success) / hindsight (fail)
need = wrap_angle(gyaw[:, None] - po[:, :T, 2])
rot = (np.abs(dyaw) > 0.02) & (0.05 * np.abs(dyaw) > dxy) & (np.sign(dyaw) == np.sign(need))
S = T - 1                                                               # GoalDataset starts 0..path_length-2
win = np.stack([rot[:, s:min(s + 4, T)].any(1) for s in range(S)], 1)
f = float(win.mean()); K = max(1, int(round(a.target * (1 - f) / ((1 - a.target) * f))))
rep = np.where(win, K, 1).astype(np.int32)
eff = float((rep * win).sum() / rep.sum())
np.savez_compressed(os.path.join(PT, "data/fp150_r2_2000/rotation_repeats.npz"), repeats=rep, rot_window=win)
R = dict(n_windows=int(win.size), rot_windows=int(win.sum()), rot_fraction=f, K=K, effective_rot_fraction=eff,
         rot_windows_in_failed_episodes=int(win[~ok].sum()), episodes_with_any_rot_window=int(win.any(1).sum()))
print(json.dumps(R)); json.dump(R, open(os.path.join(PT, "results", "fp150_rotation_repeats_record.json"), "w"), indent=1)
