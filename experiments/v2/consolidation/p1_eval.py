"""P1 feasibility, stage B (CPU, sklearn; plan_p1_feasibility.json). Outcome models on EXECUTED transitions, validation on held-out
executed transitions, candidate coverage / diversity / oracle headroom / deployable-selector recovery.
Oracle headroom is CROSS-FITTED: candidates are chosen with M_priv trained on half A of the training runs and scored with M_priv
trained on half B (and vice versa), so the oracle is not scored by the model that picked it (winner's curse).
-> results/p1_feasibility.json"""
import json, os, pickle, sys
import numpy as np
from scipy.stats import spearmanr, rankdata
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE); PT = os.path.join(V2, "pusht")
sys.path[:0] = [PT, os.path.join(V2, "feasibility")]
from fullpose_metric import wrap_angle  # noqa: E402
from goalfix_check import ee_to_T  # noqa: E402
HGB = dict(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, early_stopping=True, validation_fraction=0.1, random_state=0)


def auroc(y, s):
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return None
    r = rankdata(s); n1 = y.sum(); return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (~y).sum()))


def fit(X, y):
    return HistGradientBoostingRegressor(**HGB).fit(X, y)


# ============================== PushT ==============================
def pt_feats(Tp, EE, G, cmd3):
    """Tp [...,3] T pose, EE [...,2], G [...,3] goal pose (broadcastable), cmd3 [...,3] action units -> features"""
    c, s = np.cos(-Tp[..., 2]), np.sin(-Tp[..., 2]); lev = EE - Tp[..., :2]
    ex, ey = c * lev[..., 0] - s * lev[..., 1], s * lev[..., 0] + c * lev[..., 1]
    cm = cmd3[..., :2] * 0.125; cx, cy = c * cm[..., 0] - s * cm[..., 1], s * cm[..., 0] + c * cm[..., 1]
    need = wrap_angle(G[..., 2] - Tp[..., 2]); go = G[..., :2] - Tp[..., :2]; gx, gy = c * go[..., 0] - s * go[..., 1], s * go[..., 0] + c * go[..., 1]
    ln, cnn = np.hypot(ex, ey), np.hypot(cx, cy); tau = (ex * cy - ey * cx) / np.maximum(ln * cnn, 1e-9)
    return np.stack(np.broadcast_arrays(ex, ey, cx, cy, cmd3[..., 2], cnn, np.cos(need), np.sin(need), gx, gy, tau, tau * np.sign(need), Tp[..., 0], Tp[..., 1], EE[..., 0], ln), -1)


def pt_load(name, D, A_):
    b = pickle.load(open(os.path.join(PT, D, "panda_push_replay_buffer_dlp.pkl"), "rb")); d = np.load(os.path.join(PT, D, "fullpose_sidecar.npz"))
    A = b["actions"]; N, T = A.shape[:2]; po, ee, gp = d["poses"][:, :, 0], d["ee"], d["goal_pose"][:, 0]
    pe = np.linalg.norm(po[..., :2] - gp[:, None, :2], axis=-1); ye = np.abs(wrap_angle(po[..., 2] - gp[:, None, 2]))
    g = (pe[:, :T] - pe[:, 1:]) / 0.02 + (ye[:, :T] - ye[:, 1:]) / 0.3
    Fp = pt_feats(po[:, :T], ee[:, :T], gp[:, None], A)
    Fd = pt_feats(A_[f"{name}__estT"], A_[f"{name}__estEE"], A_[f"{name}__estG"][:, None], A)
    return dict(N=N, T=T, A=A, po=po, ee=ee, gp=gp, pe=pe, ye=ye, g=g, Fp=Fp, Fd=Fd)


def pusht(R):
    A_ = np.load(os.path.join(HERE, "p1_pusht_stageA.npz"))
    half = {"A": ["expert_9900", "curve100k_9980", "curve300k_9980", "explore_ctl_9975"], "B": ["curve200k_9980", "curve400k_9980", "explore_rot_9975"]}
    srcs = {"expert_9900": "data/fp150_r2_2000", "curve100k_9980": "data/fp150_curve_100000_9980", "curve200k_9980": "data/fp150_curve_200000_9980",
            "curve300k_9980": "data/fp150_curve_300000_9980", "curve400k_9980": "data/fp150_curve_400000_9980",
            "explore_ctl_9975": "data/fp150_rot_explore_ctl_9975", "explore_rot_9975": "data/fp150_rot_explore_rot_9975"}
    L = {k: pt_load(k, D, A_) for k, D in srcs.items()}; V = pt_load("eval_9990", "data/fp150_eval_final_9990", A_)
    def stack(keys, feat, stride_expert=2):
        X, y = [], []
        for k in keys:
            s = stride_expert if k == "expert_9900" else 1
            X.append(L[k][feat][:, ::s].reshape(-1, L[k][feat].shape[-1])); y.append(L[k]["g"][:, ::s].reshape(-1))
        return np.concatenate(X), np.concatenate(y)
    M = {}
    for h, keys in half.items():
        M[f"priv_{h}"] = fit(*stack(keys, "Fp")); M[f"dlp_{h}"] = fit(*stack(keys, "Fd"))
    M["priv_all"] = fit(*stack(srcs, "Fp")); M["dlp_all"] = fit(*stack(srcs, "Fd"))
    # validation on held-out executed transitions (seed 9990)
    near = np.array([[ee_to_T(V["ee"][i, t], *V["po"][i, t]) < 0.03 for t in range(V["T"])] for i in range(V["N"])])
    yv = V["g"].reshape(-1); nv = near.reshape(-1); val = {}
    for k in ("priv_all", "dlp_all"):
        p = M[k].predict((V["Fp"] if k.startswith("priv") else V["Fd"]).reshape(-1, 16))
        val[k] = dict(spearman_all=float(spearmanr(p, yv)[0]), spearman_near=float(spearmanr(p[nv], yv[nv])[0]),
                      auroc_productive_all=auroc(yv > 0.25, p), auroc_productive_near=auroc(yv[nv] > 0.25, p[nv]), base_rate_productive_near=float((yv[nv] > 0.25).mean()))
    R["pusht"] = dict(validation_heldout_executed_9990=val, ee_probe_heldout_median_cm=float(A_["ee_probe_heldout_median_cm"]))
    # candidates
    cls, ep, tt, cand, exe = A_["pick_class"], A_["pick_ep"], A_["pick_t"], A_["cand"], A_["executed"]; n, K = cand.shape[:2]
    Tp = V["po"][ep, tt]; EE = V["ee"][ep, tt]; G = V["gp"][ep]
    Fp = pt_feats(Tp[:, None], EE[:, None], G[:, None], cand)                                      # [n, K, 16]
    Fd = pt_feats(A_["eval_9990__estT"][ep, tt][:, None], A_["eval_9990__estEE"][ep, tt][:, None], A_["eval_9990__estG"][ep][:, None], cand)
    pr = {k: M[k].predict((Fp if k.startswith("priv") else Fd).reshape(-1, 16)).reshape(n, K) for k in M}
    need = wrap_angle(G[:, 2] - Tp[:, 2]); dist = np.array([ee_to_T(EE[j], *Tp[j]) for j in range(n)])
    tau_ok = (np.sign(Fp[..., 10]) == np.sign(need)[:, None]) & (np.linalg.norm(cand[..., :2], axis=-1) >= 0.04)   # >= 5 mm command
    exe_actual = V["g"][ep, tt]
    def cross_oracle(Kk):
        """pick with half A, score with half B and vice versa; random = mean over candidates scored by the other half"""
        o, r, dl = [], [], []
        for a, b in (("A", "B"), ("B", "A")):
            pick = pr[f"priv_{a}"][:, :Kk].argmax(1); o.append(pr[f"priv_{b}"][np.arange(n), pick])
            r.append(pr[f"priv_{b}"][:, :Kk].mean(1))
            dpick = pr[f"dlp_{a}"][:, :Kk].argmax(1); dl.append(pr[f"priv_{b}"][np.arange(n), dpick])
        return np.mean(o, 0), np.mean(r, 0), np.mean(dl, 0)
    out = {}
    for cname in ["all"] + sorted(set(cls.tolist())):
        m = np.ones(n, bool) if cname == "all" else cls == cname
        nc = m & (dist < 0.03) & (np.abs(need) > 0.4); row = dict(n_states=int(m.sum()), n_near_contact_need=int(nc.sum()))
        for Kk in (8, 16):
            orc, rnd, dlp = cross_oracle(Kk)
            useful = pr["priv_all"][:, :Kk] > 0.25
            a0 = cand[:, :Kk, :2]; pd = np.linalg.norm(a0[:, :, None] - a0[:, None], axis=-1).sum((1, 2)) / (Kk * (Kk - 1))
            sect = np.array([len(np.unique(np.floor((np.arctan2(a0[j, :, 1], a0[j, :, 0]) + np.pi) / (np.pi / 4)))) for j in range(n)])
            row[f"K{Kk}"] = dict(
                torque_correct_coverage_near=float(tau_ok[nc, :Kk].any(1).mean()) if nc.any() else None,
                torque_correct_mean_frac_near=float(tau_ok[nc, :Kk].mean()) if nc.any() else None,
                both_torque_signs_near=float(((np.sign(Fp[nc, :Kk, 10]) > 0).any(1) & (np.sign(Fp[nc, :Kk, 10]) < 0).any(1)).mean()) if nc.any() else None,
                useful_coverage_priv=float(useful[m].any(1).mean()), useful_mean_frac_priv=float(useful[m].mean()),
                mean_pairwise_dist_units=float(pd[m].mean()), mean_cmd_norm_units=float(np.linalg.norm(a0[m], axis=-1).mean()),
                direction_sectors_of_8=float(sect[m].mean()),
                oracle_pred_g_crossfit=float(orc[m].mean()), random_pred_g_crossfit=float(rnd[m].mean()), headroom=float((orc - rnd)[m].mean()),
                oracle_useful_frac=float((orc[m] > 0.25).mean()), dlp_pick_pred_g=float(dlp[m].mean()),
                dlp_recovery_of_headroom=float((dlp - rnd)[m].mean() / max((orc - rnd)[m].mean(), 1e-9)))
        row["executed_action_actual_g_mean"] = float(exe_actual[m].mean()); row["executed_action_pred_g_mean"] = float(M["priv_all"].predict(pt_feats(Tp[m], EE[m], G[m], exe[m]))[...].mean())
        row["executed_torque_correct_near"] = float((np.sign(pt_feats(Tp[nc], EE[nc], G[nc], exe[nc])[..., 10]) == np.sign(need[nc])).mean()) if nc.any() else None
        out[cname] = row
    R["pusht"]["candidates"] = out
    R["pusht"]["cpu_sampling_s_per_256_candidates"] = float(np.median(A_["cpu_sample_s_per_256"]))


# ============================== PandaPush ==============================
CR = os.path.join(V2, "results/corrective"); SOLVED = 0.04


def pp_unsolved(c, g):
    return (np.linalg.norm(c - g, axis=-1) > SOLVED) & (np.abs(c[..., 0]) <= 0.25) & (np.abs(c[..., 1]) <= 0.30)


def pp_feats(ee, cub, g, cmd3):
    """ee [...,2], cub [...,3,2], g [...,3,2], cmd3 [...,3]"""
    un = pp_unsolved(cub, g); de = np.linalg.norm(cub - ee[..., None, :], axis=-1); de_m = np.where(un, de, 9.0)
    k = de_m.argmin(-1)[..., None, None]; c = np.take_along_axis(cub, np.broadcast_to(k, cub.shape[:-2] + (1, 2)), -2)[..., 0, :]
    gg = np.take_along_axis(g, np.broadcast_to(k, g.shape[:-2] + (1, 2)), -2)[..., 0, :]
    rel, tog = c - ee, gg - c; cm = cmd3[..., :2] * 0.125; cn = np.linalg.norm(cm, axis=-1)
    cg = (cm * tog).sum(-1) / np.maximum(cn * np.linalg.norm(tog, axis=-1), 1e-9); cr = (cm * rel).sum(-1) / np.maximum(cn * np.linalg.norm(rel, axis=-1), 1e-9)
    second = np.sort(de_m, -1)[..., 1]; behind = ((rel * tog).sum(-1) > 0).astype(float)
    return np.stack(np.broadcast_arrays(ee[..., 0], ee[..., 1], cm[..., 0], cm[..., 1], cmd3[..., 2], cn, rel[..., 0], rel[..., 1], tog[..., 0], tog[..., 1], c[..., 0], c[..., 1], cg, cr, np.minimum(second, 1.0), behind, ee[..., 0] + cm[..., 0]), -1)


def pp_load(path):
    z = np.load(path); st, g, A = z["states"], z["goal_rendered"], z["actions"]; N, T = A.shape[:2]
    ee, cub = st[:, :, 0], st[:, :, 1:]; gg = np.broadcast_to(g[:, None], cub.shape)
    d = np.linalg.norm(cub - gg, axis=-1); un = pp_unsolved(cub, gg)
    on = (np.abs(cub[..., 0]) <= 0.25) & (np.abs(cub[..., 1]) <= 0.30); exit_ = on[:, :T] & ~on[:, 1:]
    prog = (((d[:, :T] - d[:, 1:]) * un[:, :T]).sum(-1) / 0.01) - 10.0 * exit_.any(-1)
    F = pp_feats(ee[:, :T], cub[:, :T], gg[:, :T], A)
    from action_feasibility import enc
    E = np.concatenate([enc(z["obs"][:, :T].astype(np.float32), 2), np.broadcast_to(enc(z["goal_obs"][:, None].astype(np.float32), 2), (N, T, 288)), A], -1)
    return dict(N=N, T=T, A=A, ee=ee, cub=cub, g=gg, prog=prog, F=F, E=E, obs=z["obs"], goal_obs=z["goal_obs"])


def panda(R):
    S = np.load(os.path.join(HERE, "p1_panda_stageA.npz"))
    tr = {"A": [f"hvo_H0{i}" for i in range(4)] + [f"cw47off_W{i}" for i in range(4, 6)] + ["sval_V4", "val_V0"] + [f"pvo_P0{i}" for i in range(0, 4)],
          "B": [f"cw47off_W{i}" for i in range(6, 8)] + ["sval_V5", "val_V1"] + [f"pvo_P0{i}" for i in range(4, 8)]}
    L = {k: pp_load(os.path.join(CR, f"{k}_teacheroff_R1.npz")) for k in tr["A"] + tr["B"]}
    D = {s: pp_load(os.path.join(CR, f"dxk_D{s}_teacheroff_R1.npz")) for s in range(8)}
    st = lambda keys, f: (np.concatenate([L[k][f].reshape(-1, L[k][f].shape[-1]) for k in keys]), np.concatenate([L[k]["prog"].reshape(-1) for k in keys]))  # noqa: E731
    M = {}
    for h, keys in tr.items():
        M[f"priv_{h}"] = fit(*st(keys, "F")); M[f"dlp_{h}"] = fit(*st(keys, "E"))
    M["priv_all"] = fit(*st(tr["A"] + tr["B"], "F")); M["dlp_all"] = fit(*st(tr["A"] + tr["B"], "E"))
    yv = np.concatenate([D[s]["prog"].reshape(-1) for s in D]); val = {}
    near = np.concatenate([((np.linalg.norm(D[s]["cub"][:, :D[s]["T"]] - D[s]["ee"][:, :D[s]["T"], None], axis=-1) < 0.06) & pp_unsolved(D[s]["cub"][:, :D[s]["T"]], D[s]["g"][:, :D[s]["T"]])).any(-1).reshape(-1) for s in D])
    for k, f in (("priv_all", "F"), ("dlp_all", "E")):
        p = M[k].predict(np.concatenate([D[s][f].reshape(-1, D[s][f].shape[-1]) for s in D]))
        val[k] = dict(spearman_all=float(spearmanr(p, yv)[0]), spearman_near=float(spearmanr(p[near], yv[near])[0]),
                      auroc_productive_near=auroc(yv[near] > 0.5, p[near]), base_rate_productive_near=float((yv[near] > 0.5).mean()))
    R["pandapush"] = dict(validation_heldout_executed_dxk_D0_7=val)
    cand, n, K = S["cand"], len(S["t"]), S["cand"].shape[1]
    ee = np.stack([D[s]["ee"][i, t] for s, i, t in zip(S["set"], S["ep"], S["t"])]); cub = np.stack([D[s]["cub"][i, t] for s, i, t in zip(S["set"], S["ep"], S["t"])])
    g = np.stack([D[s]["g"][i, t] for s, i, t in zip(S["set"], S["ep"], S["t"])])
    F = pp_feats(ee[:, None], cub[:, None], g[:, None], cand)
    from action_feasibility import enc
    Eo = np.stack([enc(D[s]["obs"][i, t][None].astype(np.float32), 2)[0] for s, i, t in zip(S["set"], S["ep"], S["t"])])
    Eg = np.stack([enc(D[s]["goal_obs"][i][None].astype(np.float32), 2)[0] for s, i, t in zip(S["set"], S["ep"], S["t"])])
    E = np.concatenate([np.repeat(Eo[:, None], K, 1), np.repeat(Eg[:, None], K, 1), cand], -1)
    pr = {k: M[k].predict((F if k.startswith("priv") else E).reshape(n * K, -1)).reshape(n, K) for k in M}
    goal_dir = (F[..., 12] > 0.5) & (F[..., 15] > 0) & (F[..., 16] >= -0.17) & (F[..., 5] >= 0.005)
    exe_actual = np.array([D[s]["prog"][i, t] for s, i, t in zip(S["set"], S["ep"], S["t"])])
    exe_F = pp_feats(ee, cub, g, S["executed"])
    out = {}
    for cname, m in (("all", np.ones(n, bool)), ("nonexecuting", S["nonexec"]), ("stalled_no_progress", ~S["nonexec"])):
        row = dict(n_states=int(m.sum()))
        for Kk in (8, 16):
            o, r, dl = [], [], []
            for a, b in (("A", "B"), ("B", "A")):
                pk = pr[f"priv_{a}"][:, :Kk].argmax(1); o.append(pr[f"priv_{b}"][np.arange(n), pk]); r.append(pr[f"priv_{b}"][:, :Kk].mean(1))
                dk = pr[f"dlp_{a}"][:, :Kk].argmax(1); dl.append(pr[f"priv_{b}"][np.arange(n), dk])
            orc, rnd, dlp = np.mean(o, 0), np.mean(r, 0), np.mean(dl, 0)
            a0 = cand[:, :Kk, :2]; pd = np.linalg.norm(a0[:, :, None] - a0[:, None], axis=-1).sum((1, 2)) / (Kk * (Kk - 1))
            row[f"K{Kk}"] = dict(goal_directed_push_coverage=float(goal_dir[m, :Kk].any(1).mean()), goal_directed_mean_frac=float(goal_dir[m, :Kk].mean()),
                                 useful_coverage_priv=float((pr["priv_all"][m, :Kk] > 0.5).any(1).mean()), useful_mean_frac_priv=float((pr["priv_all"][m, :Kk] > 0.5).mean()),
                                 mean_pairwise_dist_units=float(pd[m].mean()), mean_cmd_norm_units=float(np.linalg.norm(a0[m], axis=-1).mean()),
                                 oracle_pred_prog_crossfit=float(orc[m].mean()), random_pred_prog_crossfit=float(rnd[m].mean()), headroom=float((orc - rnd)[m].mean()),
                                 oracle_useful_frac=float((orc[m] > 0.5).mean()), dlp_pick_pred_prog=float(dlp[m].mean()),
                                 dlp_recovery_of_headroom=float((dlp - rnd)[m].mean() / max((orc - rnd)[m].mean(), 1e-9)))
        row["executed_actual_prog_mean"] = float(exe_actual[m].mean()); row["executed_goal_directed"] = float(((exe_F[m, 12] > 0.5) & (exe_F[m, 15] > 0) & (exe_F[m, 16] >= -0.17)).mean())
        out[cname] = row
    R["pandapush"]["candidates"] = out; R["pandapush"]["cpu_sampling_s_per_256_candidates"] = float(np.median(S["cpu_sample_s_per_256"]))


def main():
    R = dict(note=__doc__.split("\n")[0], plan="experiments/v2/consolidation/plan_p1_feasibility.json")
    which = sys.argv[1:] or ["pusht", "panda"]
    p = os.path.join(V2, "results", "p1_feasibility.json")
    if os.path.exists(p):
        R.update({k: v for k, v in json.load(open(p)).items() if k in ("pusht", "pandapush")})
    if "pusht" in which:
        pusht(R)
    if "panda" in which:
        panda(R)
    json.dump(R, open(p, "w"), indent=1); print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
