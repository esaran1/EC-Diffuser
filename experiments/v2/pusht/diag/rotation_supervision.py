"""Competing explanations for wrong-direction rotation (PI 2026-11-27, CPU, logged states only; privileged geometry used
ONLY as diagnostic features, never as policy input).
Features at a step (T frame = rotate by -yaw_T about the T centre):
  STATE      : EE position in the T frame (ex, ey), cos/sin T yaw, T xy           (goal-agnostic contact geometry)
  STATE+GOAL : STATE + cos/sin(need) (required rotation) + goal xy relative to the T, in the T frame
(a) Is the expert's rotation direction determined by contact geometry alone (ambiguous w.r.t. the goal) or by the goal?
    Expert rotation steps toward the goal (fp150_r2_2000): predict sign(dyaw) from STATE vs STATE+GOAL (HGB classifier,
    5-fold GroupKFold by episode) -> AUROC. Also: contact SELECTION -- at the first near-contact step of each push
    segment, predict the eventual rotation sign of the segment from STATE vs STATE+GOAL.
(b) Does the policy behave like a goal-agnostic contact habit? On policy rotation steps (seed 9990) with |need| > 0.4:
    agreement of sign(dyaw) with sign(need) vs with the STATE-only expert model's prediction.
(c) Diversity / coverage: policy near-contact rotation steps binned by distance to the nearest expert rotation example
    in (ex, ey, cos/sin yaw_T, cos/sin need) space; direction accuracy per distance quartile.
(d) Strata of the policy direction accuracy: |need| bins, near contact (EE within 3 cm of the footprint), base side
    (T x < -0.10), probe-ambiguous (transformer yaw-probe error > 0.3 rad on that state).
-> results/diag_rotation_supervision.json"""
import json, os, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors

HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.dirname(HERE); sys.path[:0] = [HERE, PT]
import rotation_audit as ra  # noqa: E402
from fullpose_metric import wrap_angle  # noqa: E402
from compare_fp150_rot import newcombe  # noqa: E402

HGB = dict(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, early_stopping=True, validation_fraction=0.1, random_state=0)


def auc(y, s):
    from scipy.stats import rankdata
    y = y.astype(bool); r = rankdata(s); n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def feats(X):
    po, ee, gp = X["po"][:, :X["T"]], X["ee"][:, :X["T"]], X["gp"]
    c, s = np.cos(-po[..., 2]), np.sin(-po[..., 2]); d = ee - po[..., :2]
    ex, ey = c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1]
    g = gp[:, None, :2] - po[..., :2]; gx, gy = c * g[..., 0] - s * g[..., 1], s * g[..., 0] + c * g[..., 1]
    st = np.stack([ex, ey, np.cos(po[..., 2]), np.sin(po[..., 2]), po[..., 0], po[..., 1]], -1)
    sg = np.concatenate([st, np.stack([np.cos(X["need"]), np.sin(X["need"]), gx, gy], -1)], -1)
    return st, sg


def oof(F, y, grp):
    p = np.zeros(len(y))
    for a, b in GroupKFold(5).split(F, groups=grp):
        p[b] = HistGradientBoostingClassifier(**HGB).fit(F[a], y[a]).predict_proba(F[b])[:, 1]
    return p


def main():
    E = ra.load("data/fp150_r2_2000"); P = ra.load("data/fp150_eval_final_9990")
    stE, sgE = feats(E); stP, sgP = feats(P); R = dict(note=__doc__.split("\n")[0])
    grpE = np.broadcast_to(np.arange(E["N"])[:, None], E["rot"].shape)
    # (a) expert rotation steps
    m = E["rot"] & (np.abs(E["need"]) > 0.05); y = (E["dyaw"][m] > 0).astype(int)
    pS, pSG = oof(stE[m], y, grpE[m]), oof(sgE[m], y, grpE[m])
    R["a_expert_rotation_sign"] = dict(n_steps=int(m.sum()), auroc_state_only=auc(y, pS), auroc_state_plus_goal=auc(y, pSG),
                                       acc_state_only=float(((pS > 0.5) == y).mean()), acc_state_plus_goal=float(((pSG > 0.5) == y).mean()),
                                       sign_need_alone_acc=float((np.sign(E["need"][m]) == np.sign(E["dyaw"][m])).mean()))
    # contact selection: first near step of each segment that later rotates (within 8 steps)
    sel_i, sel_t, lab = [], [], []
    for i in range(E["N"]):
        t = 0
        while t < E["T"] - 8:
            if E["near"][i, t] and (t == 0 or not E["near"][i, t - 1]):
                w = E["rot"][i, t:t + 8]
                if w.any():
                    k = t + int(np.argmax(w)); sel_i.append(i); sel_t.append(t); lab.append(int(E["dyaw"][i, k] > 0))
            t += 1
    sel_i, sel_t, lab = np.array(sel_i), np.array(sel_t), np.array(lab)
    if len(lab) > 50:
        qS, qSG = oof(stE[sel_i, sel_t], lab, sel_i), oof(sgE[sel_i, sel_t], lab, sel_i)
        R["a_expert_contact_selection"] = dict(n_segments=int(len(lab)), auroc_state_only=auc(lab, qS), auroc_state_plus_goal=auc(lab, qSG))
    # (b) policy habit vs goal
    full = HistGradientBoostingClassifier(**HGB).fit(stE[m], y)
    mp = P["rot"] & (np.abs(P["need"]) > 0.4)
    habit = full.predict_proba(stP[mp])[:, 1] > 0.5; ps = P["dyaw"][mp] > 0; goal = P["need"][mp] > 0
    R["b_policy_rotation_steps"] = dict(n=int(mp.sum()), agree_with_goal=float((ps == goal).mean()), agree_with_state_only_expert_habit=float((ps == habit).mean()),
                                        habit_agrees_with_goal=float((habit == goal).mean()),
                                        when_habit_and_goal_disagree=dict(n=int((habit != goal).sum()), policy_follows_habit=float((ps == habit)[habit != goal].mean()) if (habit != goal).any() else None))
    # same for the expert (val) as a reference
    V = ra.load("data/expert_r2_val128"); stV, _ = feats(V); mv = V["rot"] & (np.abs(V["need"]) > 0.4)
    hv = full.predict_proba(stV[mv])[:, 1] > 0.5; pv = V["dyaw"][mv] > 0; gv = V["need"][mv] > 0
    R["b_expert_val_reference"] = dict(n=int(mv.sum()), agree_with_goal=float((pv == gv).mean()), agree_with_state_only_habit=float((pv == hv).mean()),
                                       when_habit_and_goal_disagree=dict(n=int((hv != gv).sum()), follows_habit=float((pv == hv)[hv != gv].mean()) if (hv != gv).any() else None))
    # (c) coverage
    key = lambda st, X, mm: np.concatenate([st[mm][:, :4], np.stack([np.cos(X["need"][mm]), np.sin(X["need"][mm])], -1)], -1)  # noqa: E731
    KE = key(stE, E, m); KP = key(stP, P, mp & P["near"])
    sc = KE.std(0) + 1e-6; nnm = NearestNeighbors(n_neighbors=1).fit(KE / sc); dist = nnm.kneighbors(KP / sc)[0][:, 0]
    corr = (P["dyaw"][mp & P["near"]] > 0) == (P["need"][mp & P["near"]] > 0); qs = np.percentile(dist, [25, 50, 75])
    R["c_coverage"] = dict(n=int(len(dist)), distance_quartiles=qs.round(3).tolist(),
                           direction_acc_by_quartile=[round(float(corr[np.digitize(dist, qs) == k].mean()), 4) for k in range(4)],
                           n_per_quartile=[int((np.digitize(dist, qs) == k).sum()) for k in range(4)])
    # (d) strata of policy direction accuracy (all rotation steps with |need| > 0.4)
    nd = np.abs(P["need"]); dirc = (P["dyaw"] > 0) == (P["need"] > 0); base = P["po"][:, :P["T"], 0] < -0.10
    pr = np.load(os.path.join(HERE, "orientation_probe_preds.npz"))
    amb = np.abs(wrap_angle(pr["eval_policy_9990_pyaw"] - pr["eval_policy_9990_yaw"])) > 0.3   # HGB-probe ambiguity per state (stride 1)
    st = {}
    for nm, mm in (("all", mp), ("need_0.4-1.0", mp & (nd < 1.0)), ("need_1.0-1.8", mp & (nd >= 1.0) & (nd < 1.8)), ("need_1.8-pi", mp & (nd >= 1.8)),
                   ("near_contact", mp & P["near"]), ("not_near", mp & ~P["near"]), ("base_side_T", mp & base), ("not_base", mp & ~base),
                   ("hgb_probe_ambiguous", mp & amb[:, :P["T"]]), ("hgb_probe_clear", mp & ~amb[:, :P["T"]])):
        st[nm] = dict(n=int(mm.sum()), toward_goal=round(float(dirc[mm].mean()), 4) if mm.any() else None)
    R["d_policy_direction_strata"] = st
    ed = (V["dyaw"] > 0) == (V["need"] > 0); ndv = np.abs(V["need"])
    R["d_expert_val_direction_strata"] = {nm: dict(n=int(mm.sum()), toward_goal=round(float(ed[mm].mean()), 4) if mm.any() else None)
                                          for nm, mm in (("all", mv), ("need_1.8-pi", mv & (ndv >= 1.8)), ("near_contact", mv & V["near"]))}
    json.dump(R, open(os.path.join(PT, "results", "diag_rotation_supervision.json"), "w"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
