"""Build the augmented training buffer: original 2000 demonstrations + filtered corrective SEGMENTS.
A corrective segment = the teacher-controlled steps t0..t1-1 of a collected episode (teacher actions) with the
REAL recorded observations obs[t0..t1] (DLP, exactly as the policy saw them) and the episode's goal DLP.
Stored as a short episode (path_length = t1 - t0 + 1, arrays padded to 100) so the unchanged GoalDataset builds
windows with its own rules: windows start at 0..L-1, observations[start:end-1] + goal row, actions +
terminal zero-action row, end-of-episode padding (last row repeated) -- the same as for demonstrations.
info_goals_reached = 1 -> the true task goal is the conditioning goal (no hindsight relabel).
Filter (fixed before collection): teacher-on, feasible (not INFEASIBLE), no target-cube escape in the segment,
target cube within 4 cm of its rendered goal at segment end (local correction), no harm to cubes solved at
trigger time, >= 4 teacher actions.  Duplication factor r (<= 4) brings corrective windows to ~5% of windows.
Usage: build_buffer.py TAG SETS OUTNAME   e.g.  col C0,...,C9 corr_v1
-> ecdiffuser-data/push_cubes/3C_randcolor_corrective/<OUTNAME>.pkl + results/corrective/<OUTNAME>_manifest.json"""
import hashlib, json, os, pickle, sys
import numpy as np
ROOT = "/home/jren313/EC-Diffuser-1"; HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "experiments/v2/results/corrective")
ORIG = os.path.join(ROOT, "ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl")
edge = lambda p: np.minimum(0.25 - np.abs(p[..., 0]), 0.30 - np.abs(p[..., 1]))
TARGET_FRAC, MAX_DUP, T = 0.05, 4, 100


def segments(tag, sets):
    keep, stats = [], dict(n=0, infeasible=0, escape=0, not_corrected=0, harm=0, too_short=0, kept=0)
    for s in sets:
        J = json.load(open(os.path.join(OUT, "%s_%s_teacheron_R1.json" % (tag, s))))
        Z = np.load(os.path.join(OUT, "%s_%s_teacheron_R1.npz" % (tag, s)))
        st, gr = Z["states"].astype(np.float64), Z["goal_rendered"].astype(np.float64)
        for k, sg in enumerate(J["segments"]):
            stats["n"] += 1; e, j, t0, t1 = sg["set_ep"], sg["cube"], sg["t0"], sg["t1"]
            mode = Z["mode"][e, t0:t1]
            if sg.get("end_phase") == "INFEASIBLE":
                stats["infeasible"] += 1; continue
            if (edge(st[e, t0:t1 + 1, 1 + j]) < 0).any():
                stats["escape"] += 1; continue
            if np.linalg.norm(st[e, t1, 1 + j] - gr[e, j]) > 0.04:
                stats["not_corrected"] += 1; continue
            solved0 = [q for q in range(3) if q != j and np.linalg.norm(st[e, t0, 1 + q] - gr[e, q]) <= 0.04]
            if any(np.linalg.norm(st[e, t1, 1 + q] - gr[e, q]) > 0.04 for q in solved0):
                stats["harm"] += 1; continue
            if t1 - t0 < 4 or not (mode == 1).all():
                stats["too_short"] += 1; continue
            keep.append(dict(set=s, ep=e, t0=t0, t1=t1, cube=j, edge0=float(edge(st[e, t0, 1 + j])),
                             obs=Z["obs"][e, t0:t1 + 1].astype(np.float32), act=Z["actions"][e, t0:t1].astype(np.float32),
                             goal=Z["goal_obs"][e].astype(np.float32), state=st[e, t0:t1 + 1].astype(np.float32)))
            stats["kept"] += 1
    return keep, stats


def main(tag, sets, name):
    keep, stats = segments(tag, sets)
    orig = pickle.load(open(ORIG, "rb"))
    n_orig_windows = orig["observations"].shape[0] * (T - 1)
    L = np.array([k["t1"] - k["t0"] for k in keep])             # teacher actions = windows per segment
    w1 = int(L.sum())
    dup = int(np.clip(np.ceil(TARGET_FRAC * n_orig_windows / max(w1, 1) / (1 - TARGET_FRAC)), 1, MAX_DUP))
    n_new = len(keep) * dup
    out = {}
    for key, v in orig.items():
        if key in ("observations", "goals", "actions", "state_observations", "state_goals", "rewards", "terminals"):
            pad = np.zeros((n_new,) + v.shape[1:], np.float32)
            out[key] = np.concatenate([v.astype(np.float32), pad], 0)
        elif key in ("info_goal_success_frac", "info_goals_reached"):
            out[key] = np.concatenate([v.astype(np.float32), np.ones(n_new, np.float32)], 0)
    out["path_lengths"] = np.concatenate([np.full(orig["observations"].shape[0], T, np.int32), np.zeros(n_new, np.int32)])
    N0 = orig["observations"].shape[0]
    for r in range(dup):
        for i, k in enumerate(keep):
            n = N0 + r * len(keep) + i; P = k["t1"] - k["t0"] + 1
            out["observations"][n, :P] = k["obs"]; out["observations"][n, P:] = k["obs"][-1]
            out["goals"][n, :] = k["goal"][None]
            out["actions"][n, :P - 1] = k["act"]                    # actions[P-1] unused by GoalDataset (zeros)
            so = np.zeros((P, 4, 6), np.float32); so[:, :, :2] = k["state"]; so[:, np.arange(4), 2 + np.arange(4)] = 1
            out["state_observations"][n, :P] = so; out["state_observations"][n, P:] = so[-1]
            out["path_lengths"][n] = P
    d = os.path.join(ROOT, "ecdiffuser-data/push_cubes/3C_randcolor_corrective"); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name + ".pkl"); pickle.dump(out, open(path, "wb"), protocol=4)
    man = dict(name=name, path=path, original=ORIG, tag=tag, sets=sets, filter_stats=stats, n_segments_kept=len(keep),
               teacher_actions_total=w1, dup=dup, n_corrective_episodes=n_new, n_original_windows=n_orig_windows,
               corrective_windows=w1 * dup, corrective_window_fraction=w1 * dup / (n_orig_windows + w1 * dup),
               segment_len_quantiles=np.quantile(L, [.1, .5, .9]).tolist() if len(L) else None,
               edge0_quantiles=np.quantile([k["edge0"] for k in keep], [.1, .5, .9]).tolist() if keep else None,
               segments=[dict(set=k["set"], ep=k["ep"], t0=k["t0"], t1=k["t1"], cube=k["cube"]) for k in keep],
               sha256=hashlib.sha256(open(path, "rb").read()).hexdigest())
    json.dump(man, open(os.path.join(OUT, name + "_manifest.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in man.items() if k != "segments"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(","), sys.argv[3])
