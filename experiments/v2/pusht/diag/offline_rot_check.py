"""Offline validation of gates_fp150_rot.json (CPU). For each checkpoint: first-action prediction on HELD-OUT expert states
(expert_r2_val128, seed 9870, never trained on), every step t of every episode, conditioned on the episode's captured goal,
with the SAME fixed initial noise per state for every checkpoint (seeded by (episode, t)). Error = |a_xy(policy) - a_xy(expert)|
in action units (x 0.125 m). Step classes from the simulator log (labels only):
  ROT   : the expert transition t is rotation-producing (|dyaw| > 0.02, 0.05|dyaw| > dxy) toward the goal yaw
  MOVE  : other steps where the expert command is >= 2 mm and the episode is not yet solved
  DONE  : steps after full-pose success where the expert commands < 1 mm (retention behaviour)
Also: cosine(policy, expert) on ROT steps, and the torque-sign agreement (lever arm x command) with the expert on ROT steps.
Usage: offline_rot_check.py --runs base=pusht_fp150/...:final ctl=pusht_fp150_ctl/...:final rot=pusht_fp150_rot/...:final
-> results/fp150_rot_offline.json"""
import argparse, json, os, pickle, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.dirname(HERE); ROOT = os.path.abspath(os.path.join(PT, "..", "..", ".."))
sys.path[:0] = [HERE, PT, os.path.join(ROOT, "diffuser"), ROOT]
os.environ["EC_LOAD_WEIGHTS_ONLY"] = "1"; torch.set_num_threads(16)
from fullpose_metric import wrap_angle  # noqa: E402

OUT = os.path.join(PT, "results", "fp150_rot_offline.json")


def loader():
    import diffuser.utils as utils
    from diffuser.utils import config as _cfg
    _call = _cfg.Config.__call__

    def _cpu_call(self, *a, **k):
        self._device = "cpu" if self._device else self._device
        return _call(self, *a, **k)
    _cfg.Config.__call__ = _cpu_call
    _tl = torch.load; torch.load = lambda *a, **k: _tl(*a, **{**k, "map_location": "cpu"})
    utils.set_global_device("cpu"); os.chdir(ROOT)

    def load(run, epoch):
        exp = utils.load_diffusion("data", "panda_push", run, epoch=epoch, device="cpu", seed=0, is_diffusion=True)
        return exp.ema.to("cpu").eval(), exp.dataset.normalizer
    return load


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=OUT, help="default = the fp150_rot record; other experiments MUST pass their own"); a = ap.parse_args()
    a.out = os.path.abspath(a.out)   # resolved BEFORE loader() changes into the repository root (relative --out crashed, 2026-11-27)
    t0 = time.time(); load = loader()
    b = pickle.load(open(os.path.join(PT, "data/expert_r2_val128/panda_push_replay_buffer_dlp.pkl"), "rb"))
    d = np.load(os.path.join(PT, "data/expert_r2_val128/fullpose_sidecar.npz"))
    O, G, A = b["observations"], b["goals"][:, 0], b["actions"]; N, T = A.shape[:2]
    po, gp, fs, ee = d["poses"][:, :, 0], d["goal_pose"][:, 0], d["fp_success_t"].astype(bool), d["ee"]
    dyaw = wrap_angle(np.diff(po[..., 2], axis=1)); dxy = np.linalg.norm(np.diff(po[..., :2], axis=1), axis=-1)
    need = wrap_angle(gp[:, None, 2] - po[:, :T, 2]); cn = np.linalg.norm(A[..., :2] * 0.125, axis=-1)
    ROT = (np.abs(dyaw) > 0.02) & (0.05 * np.abs(dyaw) > dxy) & (np.sign(dyaw) == np.sign(need))
    DONE = fs[:, :T] & (cn < 0.001); MOVE = ~ROT & ~fs[:, :T] & (cn >= 0.002)
    lev = ee[:, :T] - po[:, :T, :2]
    R = dict(note=__doc__.split("\n")[0], n_states=int(N * T), n_rot=int(ROT.sum()), n_move=int(MOVE.sum()), n_done=int(DONE.sum()), runs={})
    for spec in a.runs:
        name, rest = spec.split("=", 1); run, epoch = rest.rsplit(":", 1)
        diff, nz = load(run, epoch); H = diff.horizon; ad = diff.action_dim; D = diff.transition_dim
        P = np.zeros((N, T, 2), np.float32)
        for i in range(N):
            o = nz.normalize(O[i].reshape(T, -1), "observations").astype(np.float32)
            g = np.repeat(nz.normalize(G[i].reshape(1, -1), "observations").astype(np.float32), T, 0)
            noise = np.stack([np.random.RandomState(100003 * i + t).randn(H, D) for t in range(T)]).astype(np.float32)
            with torch.no_grad():
                s = diff.conditional_sample({0: torch.from_numpy(o), H - 1: torch.from_numpy(g)}, noise=torch.from_numpy(noise),
                                            n_steps=4, sort_by_value=False, verbose=False)
            P[i] = nz.unnormalize(s.trajectories.numpy()[:, 0, :ad], "actions")[:, :2]
        err = np.linalg.norm(P - A[..., :2], axis=-1)
        cos = (P * A[..., :2]).sum(-1) / (np.linalg.norm(P, axis=-1) * np.linalg.norm(A[..., :2], axis=-1) + 1e-9)
        tp = np.sign(lev[..., 0] * P[..., 1] - lev[..., 1] * P[..., 0]); te = np.sign(lev[..., 0] * A[..., 1] - lev[..., 1] * A[..., 0])
        R["runs"][name] = dict(run=run, epoch=epoch,
                               err_rot=float(err[ROT].mean()), err_move=float(err[MOVE].mean()), err_done=float(err[DONE].mean()),
                               cos_rot=float(cos[ROT].mean()), cos_move=float(cos[MOVE].mean()),
                               torque_sign_agree_rot=float((tp[ROT] == te[ROT]).mean()),
                               cmd_norm_done_mean=float(np.linalg.norm(P[DONE], axis=-1).mean()))
        print(name, json.dumps(R["runs"][name]), "%.0fs" % (time.time() - t0), flush=True)
    if "ctl" in R["runs"] and "rot" in R["runs"]:
        c, r = R["runs"]["ctl"], R["runs"]["rot"]
        R["criteria"] = dict(O1_rot_err_ratio=r["err_rot"] / c["err_rot"], O1_pass=bool(r["err_rot"] <= 0.95 * c["err_rot"]),
                             O2_move_err_ratio=r["err_move"] / c["err_move"], O2_pass=bool(r["err_move"] <= 1.05 * c["err_move"]),
                             O3_done_err_ratio=r["err_done"] / c["err_done"], O3_pass=bool(r["err_done"] <= 1.10 * c["err_done"]))
        R["criteria"]["all_pass"] = bool(R["criteria"]["O1_pass"] and R["criteria"]["O2_pass"] and R["criteria"]["O3_pass"])
        print("CRITERIA", json.dumps(R["criteria"]))
    json.dump(R, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
