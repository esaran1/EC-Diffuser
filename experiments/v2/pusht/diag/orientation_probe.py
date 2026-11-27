"""Diagnostic 2 (PI 2026-11-27): is T yaw recoverable from the DLP particles the policy sees? CPU only.

Targets (diagnostic only, never policy inputs): current T yaw (unclamped quaternion yaw, sidecar poses), goal yaw (captured
goal pose), relative rotation wrap(goal - current). Probes predict (cos, sin) with sklearn HistGradientBoostingRegressor;
angle = atan2; error = |wrap(pred - true)| in [0, pi] (circular, no symmetry folding: the T has none).
Feature sets (all from DLP obs only):
  grid   : action_feasibility.enc (per view 8x8 transparency-weighted occupancy + 4x4 depth / 4 visual features)
  moment : per view, particles weighted by transparency: weighted mean / covariance / 3rd moments of xy, mean scale,
           depth, features, n_active; plus the same over the 5 most transparent particles
  raw    : the 400 raw numbers in stored particle order
  all    : grid + moment + raw
Splits: train on fp150_r2_2000 (episode-grouped 5-fold for in-distribution); held-out = expert_r2_val128 (seed 9870, expert
states) and fp150_eval_final_9990 (seed 9990, the policy's own closed-loop states). Breakdowns: near base (T x < -0.10),
near contact (EE within 3 cm of the T footprint), arm near / over the T (EE within 6 cm of the T centre), by goal region.
Usage: ~/miniconda3/envs/adp/bin/python orientation_probe.py -> results/diag_orientation_probe.json"""
import json, os, pickle, sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.dirname(HERE)
sys.path[:0] = [PT, os.path.join(os.path.dirname(PT), "feasibility")]
from action_feasibility import enc  # noqa: E402
from goalfix_check import ee_to_T  # noqa: E402
from fullpose_metric import wrap_angle  # noqa: E402

OUT = os.path.join(PT, "results", "diag_orientation_probe.json")
STRIDE = 3
HGB = dict(max_iter=400, learning_rate=0.08, max_leaf_nodes=31, early_stopping=True, validation_fraction=0.1, random_state=0)


def moments(obs):
    sh = obs.shape[:-2]; o = obs.reshape(-1, 40, 10); out = []
    for v in range(2):
        q = o[:, v * 20:(v + 1) * 20]; w = q[..., 9]
        for sel in ("all", "top5"):
            if sel == "top5":
                idx = np.argsort(-w, 1)[:, :5]; qq = np.take_along_axis(q, idx[..., None], 1); ww = np.take_along_axis(w, idx, 1)
            else:
                qq, ww = q, w
            W = ww / np.maximum(ww.sum(1, keepdims=True), 1e-6); xy = qq[..., :2]
            m = (W[..., None] * xy).sum(1); d = xy - m[:, None]
            cov = np.stack([(W * d[..., 0] ** 2).sum(1), (W * d[..., 1] ** 2).sum(1), (W * d[..., 0] * d[..., 1]).sum(1)], 1)
            m3 = np.stack([(W * d[..., 0] ** 3).sum(1), (W * d[..., 1] ** 3).sum(1), (W * d[..., 0] ** 2 * d[..., 1]).sum(1),
                           (W * d[..., 0] * d[..., 1] ** 2).sum(1)], 1)
            rest = (W[..., None] * qq[..., 2:9]).sum(1)
            out += [m, cov, m3, rest, (ww > 0.8).sum(1, keepdims=True).astype(np.float32)]
    return np.concatenate(out, 1).reshape(*sh, -1).astype(np.float32)


def feats(obs):
    g = enc(obs, 2); mo = moments(obs); raw = obs.reshape(*obs.shape[:-2], -1)
    return dict(grid=g, moment=mo, raw=raw, all=np.concatenate([g, mo, raw], -1))


def load(D, stride):
    b = pickle.load(open(os.path.join(D, "panda_push_replay_buffer_dlp.pkl"), "rb")); d = np.load(os.path.join(D, "fullpose_sidecar.npz"))
    T = b["observations"].shape[1]; ts = np.arange(0, T, stride)
    obs = b["observations"][:, ts]; N = len(obs)
    po = d["poses"][:, ts, 0]; ee = d["ee"][:, ts]; gp = d["goal_pose"][:, 0]
    dist = np.array([[ee_to_T(ee[i, k], po[i, k, 0], po[i, k, 1], po[i, k, 2]) for k in range(len(ts))] for i in range(N)])
    return dict(obs=obs, goal=b["goals"][:, 0], yaw=po[..., 2], xy=po[..., :2], gyaw=gp[:, 2], gxy=gp[:, :2], ee=ee, dist=dist,
                ep=np.repeat(np.arange(N), len(ts)).reshape(N, len(ts)), t=np.broadcast_to(ts, (N, len(ts))))


def cs(a):
    return np.stack([np.cos(a), np.sin(a)], -1)


def fit(X, Y):
    return [HistGradientBoostingRegressor(**HGB).fit(X, Y[:, j]) for j in range(2)]


def pred(ms, X):
    return np.arctan2(ms[1].predict(X), ms[0].predict(X))


def stats(err, mask=None):
    e = err if mask is None else err[mask]
    if e.size == 0:
        return None
    return dict(n=int(e.size), median_rad=round(float(np.median(e)), 4), p90_rad=round(float(np.percentile(e, 90)), 4),
                frac_lt_0p1=round(float((e < 0.1).mean()), 4), frac_lt_0p3=round(float((e < 0.3).mean()), 4),
                frac_gt_2p6=round(float((e > 2.6).mean()), 4), frac_1p2_1p9=round(float(((e > 1.2) & (e < 1.9)).mean()), 4))


def breakdown(err, S):
    flat = lambda k: S[k].reshape(-1)  # noqa: E731
    base = flat("xy_x") < -0.10; cont = flat("dist") < 0.03; over = flat("cdist") < 0.06
    return dict(all=stats(err), near_base_Tx_lt_m0p10=stats(err, base), away_from_base=stats(err, ~base), near_contact_3cm=stats(err, cont),
                free=stats(err, ~cont), arm_near_or_over_T_6cm=stats(err, over), arm_away=stats(err, ~over))


def main():
    t0 = time.time()
    S = {"train": load(os.path.join(PT, "data/fp150_r2_2000"), STRIDE), "val_expert_9870": load(os.path.join(PT, "data/expert_r2_val128"), 1),
         "eval_policy_9990": load(os.path.join(PT, "data/fp150_eval_final_9990"), 1)}
    for s in S.values():
        s["xy_x"] = s["xy"][..., 0]; s["cdist"] = np.linalg.norm(s["ee"] - s["xy"], axis=-1)
    print("loaded", {k: v["obs"].shape for k, v in S.items()}, "%.0fs" % (time.time() - t0), flush=True)
    F = {k: feats(v["obs"]) for k, v in S.items()}
    G = {k: feats(v["goal"][:, None])  for k, v in S.items()}
    R = dict(note=__doc__.split("\n")[0], stride_train=STRIDE, current_yaw={}, goal_yaw={}, relative_rotation={})
    tr = S["train"]; N, K = tr["yaw"].shape
    # ---------------- current yaw
    for fs in ("grid", "moment", "raw", "all"):
        X = F["train"][fs].reshape(N * K, -1); Y = cs(tr["yaw"].reshape(-1)); grp = tr["ep"].reshape(-1)
        oof = np.zeros(N * K)
        for a, b_ in GroupKFold(5).split(X, groups=grp):
            oof[b_] = pred(fit(X[a], Y[a]), X[b_])
        res = dict(cv5_train_episodes=breakdown(np.abs(wrap_angle(oof - tr["yaw"].reshape(-1))), {k: tr[k] for k in ("xy_x", "dist", "cdist")}))
        ms = fit(X, Y)
        for h in ("val_expert_9870", "eval_policy_9990"):
            s = S[h]; p = pred(ms, F[h][fs].reshape(-1, X.shape[1]))
            res[h] = breakdown(np.abs(wrap_angle(p - s["yaw"].reshape(-1))), {k: s[k] for k in ("xy_x", "dist", "cdist")})
            if fs == "all":
                s["pyaw"] = p.reshape(s["yaw"].shape)
        R["current_yaw"][fs] = res
        print("current", fs, res["cv5_train_episodes"]["all"], res["val_expert_9870"]["all"], res["eval_policy_9990"]["all"], "%.0fs" % (time.time() - t0), flush=True)
    # ---------------- goal yaw (one goal image per episode)
    for fs in ("grid", "moment", "raw", "all"):
        X = G["train"][fs].reshape(N, -1); Y = cs(tr["gyaw"])
        oof = np.zeros(N)
        for a, b_ in GroupKFold(5).split(X, groups=np.arange(N)):
            oof[b_] = pred(fit(X[a], Y[a]), X[b_])
        gbase = tr["gxy"][:, 0] < -0.10
        res = dict(cv5_train_goals=dict(all=stats(np.abs(wrap_angle(oof - tr["gyaw"]))), goal_near_base=stats(np.abs(wrap_angle(oof - tr["gyaw"])), gbase)))
        ms = fit(X, Y)
        for h in ("val_expert_9870", "eval_policy_9990"):
            s = S[h]; p = pred(ms, G[h][fs].reshape(len(s["gyaw"]), -1)); res[h] = stats(np.abs(wrap_angle(p - s["gyaw"])))
            if fs == "all":
                s["pgyaw"] = p
        R["goal_yaw"][fs] = res
        print("goal", fs, res, flush=True)
    # ---------------- relative rotation: (a) direct probe on [obs, goal] features; (b) difference of the two probes
    rel = lambda s: wrap_angle(s["gyaw"][:, None] - s["yaw"])  # noqa: E731
    fs = "all"
    Xtr = np.concatenate([F["train"][fs], np.broadcast_to(G["train"][fs], F["train"][fs].shape[:2] + G["train"][fs].shape[-1:])], -1).reshape(N * K, -1)
    ms = fit(Xtr, cs(rel(tr).reshape(-1)))
    for h in ("val_expert_9870", "eval_policy_9990"):
        s = S[h]; n_, k_ = s["yaw"].shape
        Xh = np.concatenate([F[h][fs], np.broadcast_to(G[h][fs], F[h][fs].shape[:2] + G[h][fs].shape[-1:])], -1).reshape(n_ * k_, -1)
        e_direct = np.abs(wrap_angle(pred(ms, Xh) - rel(s).reshape(-1)))
        e_diff = np.abs(wrap_angle(wrap_angle(s["pgyaw"][:, None] - s["pyaw"]) - rel(s)).reshape(-1))
        big = np.abs(rel(s)).reshape(-1) > 0.3
        R["relative_rotation"][h] = dict(direct_probe=breakdown(e_direct, {k: s[k] for k in ("xy_x", "dist", "cdist")}),
                                         difference_of_probes=breakdown(e_diff, {k: s[k] for k in ("xy_x", "dist", "cdist")}),
                                         sign_correct_when_rel_gt_0p3=round(float((np.sign(wrap_angle(s["pgyaw"][:, None] - s["pyaw"])).reshape(-1)[big]
                                                                                    == np.sign(rel(s)).reshape(-1)[big]).mean()), 4))
        print("relative", h, R["relative_rotation"][h]["direct_probe"]["all"], R["relative_rotation"][h]["difference_of_probes"]["all"],
              R["relative_rotation"][h]["sign_correct_when_rel_gt_0p3"], flush=True)
    # save per-state probe predictions for the other diagnostics
    np.savez_compressed(os.path.join(HERE, "orientation_probe_preds.npz"), **{f"{h}_{k}": S[h][k] for h in ("val_expert_9870", "eval_policy_9990")
                                                                             for k in ("pyaw", "pgyaw", "yaw", "gyaw")})
    pickle.dump(dict(current=fit(F["train"]["all"].reshape(N * K, -1), cs(tr["yaw"].reshape(-1)))), open(os.path.join(HERE, "orientation_probe_models.pkl"), "wb"))
    R["wall_s"] = round(time.time() - t0)
    json.dump(R, open(OUT, "w"), indent=1)
    print("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
