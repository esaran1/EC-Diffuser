"""Augmented training buffer for the SHORTENED corrective intervention.
Each kept segment (teacher steps t0..t1-1) is stored as an episode holding the REAL executed trajectory
obs[t0 .. t1+4] / actions[t0 .. t1+3] (teacher actions, then the policy's own real continuation for the last
rows), with max_start = t1-t0-1 so the unchanged GoalDataset only STARTS windows at teacher steps: every
window's executed (first) action is a teacher label and all 4 observation rows are real future observations
(no padding unless the episode ends). Goal row = the episode's goal DLP (info_goals_reached=1, no hindsight).
Filter (fixed before collection): status in {pushed, solved} with contact reached within 12 steps; no target
escape during the segment; no harm to cubes solved at trigger time; target cube closer to its goal at segment end.
Duplication r <= 4 targets ~5% of training windows.
Usage: build_buffer_short.py TAG SETS OUTNAME"""
import hashlib, json, os, pickle, sys
import numpy as np
ROOT = "/home/jren313/EC-Diffuser-1"; OUT = os.path.join(ROOT, "experiments/v2/results/corrective")
ORIG = os.path.join(ROOT, "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl")
edge = lambda p: np.minimum(0.25 - np.abs(p[..., 0]), 0.30 - np.abs(p[..., 1]))
TARGET_FRAC, T, EXT = float(os.environ.get("TARGET_FRAC", "0.05")), 100, 4
MAX_DUP = int(os.environ.get("MAX_DUP", "4"))


def select(tag, sets, verify_fn=None):
    """filtered segments of one collection (optionally also physically verified) -> keep, stats"""
    keep, stats = [], dict(n=0, not_reached=0, escape=0, harm=0, no_progress=0, too_short=0, unverified=0, kept=0)
    for s in sets:
        J = json.load(open(os.path.join(OUT, "%s_%s_teacheron_R1.json" % (tag, s))))
        Z = np.load(os.path.join(OUT, "%s_%s_teacheron_R1.npz" % (tag, s)))
        st, gr = Z["states"].astype(np.float64), Z["goal_rendered"].astype(np.float64)
        for sg in J["segments"]:
            stats["n"] += 1; e, j, t0, t1 = sg["set_ep"], sg["cube"], sg["t0"], sg["t1"]
            if not (sg.get("status") in ("pushed", "solved") and (sg.get("status") == "solved" or sg["t_reach"] <= 12)):
                stats["not_reached"] += 1; continue
            if (edge(st[e, t0:t1 + 1, 1 + j]) < 0).any():
                stats["escape"] += 1; continue
            solved0 = [q for q in range(3) if q != j and np.linalg.norm(st[e, t0, 1 + q] - gr[e, q]) <= 0.04]
            if any(np.linalg.norm(st[e, t1, 1 + q] - gr[e, q]) > 0.04 for q in solved0):
                stats["harm"] += 1; continue
            if np.linalg.norm(st[e, t1, 1 + j] - gr[e, j]) >= np.linalg.norm(st[e, t0, 1 + j] - gr[e, j]):
                stats["no_progress"] += 1; continue
            if t1 - t0 < 2 or not (Z["mode"][e, t0:t1] == 1).all():
                stats["too_short"] += 1; continue
            if verify_fn is not None:
                vr = verify_fn(st[e], gr[e], j, t0, t1)
                if not vr["verified"]:
                    stats["unverified"] += 1; continue
            tend = min(t1 + EXT, T)                               # last observation index kept
            keep.append(dict(set=s, ep=e, t0=t0, t1=t1, cube=j, obs=Z["obs"][e, t0:tend + 1].astype(np.float32),
                             act=Z["actions"][e, t0:tend].astype(np.float32), goal=Z["goal_obs"][e].astype(np.float32),
                             state=st[e, t0:tend + 1].astype(np.float32), n_teacher=t1 - t0, src=tag))
            stats["kept"] += 1
    return keep, stats


def main(tag, sets, name):
    keep, stats = select(tag, sets)
    mw = int(os.environ.get("MATCH_WINDOWS", "0"))           # window-matched baseline: keep segments in collection order
    if mw:                                                    # until teacher_windows * MAX_DUP >= MATCH_WINDOWS
        acc, cut = 0, len(keep)
        for i, k in enumerate(keep):
            acc += k["n_teacher"]
            if acc * MAX_DUP >= mw:
                cut = i + 1; break
        stats["match_windows_target"] = mw; stats["match_windows_cut"] = cut; keep = keep[:cut]
    write(keep, stats, name, dict(tag=tag, sets=sets))


def write(keep, stats, name, meta, dup=None):
    orig = pickle.load(open(ORIG, "rb")); N0 = orig["observations"].shape[0]
    n_orig_windows = N0 * (T - 1); w1 = int(sum(k.get("n_start", k["n_teacher"]) for k in keep))
    if dup is None:
        dup = int(np.clip(np.ceil(TARGET_FRAC * n_orig_windows / max(w1, 1) / (1 - TARGET_FRAC)), 1, MAX_DUP))
    n_new = len(keep) * dup; out = {}
    for key, v in orig.items():
        if key in ("observations", "goals", "actions", "state_observations", "state_goals", "rewards", "terminals"):
            out[key] = np.concatenate([v.astype(np.float32), np.zeros((n_new,) + v.shape[1:], np.float32)], 0)
        elif key in ("info_goal_success_frac", "info_goals_reached"):
            out[key] = np.concatenate([v.astype(np.float32), np.ones(n_new, np.float32)], 0)
    out["path_lengths"] = np.concatenate([np.full(N0, T, np.int32), np.zeros(n_new, np.int32)])
    out["max_start"] = np.concatenate([np.full(N0, -1, np.float32), np.zeros(n_new, np.float32)])
    for r in range(dup):
        for i, k in enumerate(keep):
            n = N0 + r * len(keep) + i; P = len(k["obs"])
            out["observations"][n, :P] = k["obs"]; out["observations"][n, P:] = k["obs"][-1]
            out["goals"][n, :] = k["goal"][None]
            out["actions"][n, :P - 1] = k["act"]
            so = np.zeros((P, 4, 6), np.float32); so[:, :, :2] = k["state"]; so[:, np.arange(4), 2 + np.arange(4)] = 1
            out["state_observations"][n, :P] = so; out["state_observations"][n, P:] = so[-1]
            out["path_lengths"][n] = P; out["max_start"][n] = k.get("n_start", k["n_teacher"]) - 1
    d = os.path.join(ROOT, "ecdiffuser-data/push_cubes/3C_randcolor_corrective"); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name + ".pkl"); pickle.dump(out, open(path, "wb"), protocol=4)
    man = dict(name=name, path=path, original=ORIG, **meta, filter_stats=stats, n_segments_kept=len(keep),
               teacher_windows=w1, dup=dup, n_corrective_episodes=n_new, n_original_windows=n_orig_windows,
               corrective_window_fraction=w1 * dup / (n_orig_windows + w1 * dup),
               teacher_steps_quantiles=np.quantile([k["n_teacher"] for k in keep], [.1, .5, .9]).tolist() if keep else None,
               segments=[dict(set=k["set"], ep=k["ep"], t0=k["t0"], t1=k["t1"], cube=k["cube"], src=k["src"], n_start=k.get("n_start", k["n_teacher"])) for k in keep],
               sha256=hashlib.sha256(open(path, "rb").read()).hexdigest())
    json.dump(man, open(os.path.join(OUT, name + "_manifest.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in man.items() if k != "segments"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(","), sys.argv[3])
