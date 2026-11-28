"""Goal-conditioning diagnostics (PI 2026-11-27, CPU only) on the frozen fp150 checkpoints.
(1) Attention: mass that the row-0 action token (the executed action) puts on goal-row (row 4) particle tokens vs
    current-row particles, future rows and action tokens, per layer (recomputed from hooked attention inputs; the
    library's return_attention path is broken for AdaLN blocks).
(2) Internal representation: ridge probes (numpy, standardised, lambda 10) on the row-0 action-token state after every
    block, first ODE call (flow time 0) and last call (t = 0.75), for relative yaw (cos/sin of wrap(goal - current)),
    current yaw, goal yaw, relative xy and current xy; 5-fold split BY EPISODE over held-out scenes (expert seed 9870 +
    policy seed 9990, never trained on). Input-level reference: the same probe on the raw row-0 + row-4 particles.
(3) Controlled goal-yaw sign test: fixed state and noise, real goal images within 2.5 cm of the state's own goal
    position with required rotation |need| in [0.4, 2.6] rad (no +-pi ambiguity); does the predicted rotation (transformer
    yaw probe on predicted rows 1..3) and the first-action torque follow sign(need)? (expert rotates toward the goal on
    97.5% of its rotation steps, so sign(need) is the expert's desired direction). Strata: |need|, near contact, probe-
    ambiguous scenes (current-yaw probe error > 0.3 rad).
Usage: conditioning_probe.py --run pusht_fp150/PushT_1C_dlp_adalnpint_H5_T4_seed42 --tag base -> results/diag_conditioning_<tag>.json"""
import argparse, json, os, pickle, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.dirname(HERE); ROOT = os.path.abspath(os.path.join(PT, "..", "..", ".."))
sys.path[:0] = [HERE, PT, os.path.join(ROOT, "diffuser"), ROOT]
os.environ["EC_LOAD_WEIGHTS_ONLY"] = "1"; torch.set_num_threads(16)
from fullpose_metric import wrap_angle  # noqa: E402
from goalfix_check import ee_to_T  # noqa: E402
from orientation_probe_tf import Probe  # noqa: E402
from offline_rot_check import loader  # noqa: E402


def ridge_cv(X, Y, groups, lam=10.0, k=5):
    """standardised ridge, folds by group; returns out-of-fold predictions"""
    ug = np.unique(groups); rs = np.random.RandomState(0); rs.shuffle(ug); folds = np.array_split(ug, k); P = np.zeros_like(Y)
    for f in folds:
        te = np.isin(groups, f); tr = ~te
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Xt = (X[tr] - mu) / sd; ym = Y[tr].mean(0)
        W = np.linalg.solve(Xt.T @ Xt + lam * np.eye(X.shape[1]), Xt.T @ (Y[tr] - ym))
        P[te] = ((X[te] - mu) / sd) @ W + ym
    return P


def ang_err(P, a):
    return np.abs(wrap_angle(np.arctan2(P[:, 1], P[:, 0]) - a))


def r2(P, Y):
    return float(1 - ((P - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--sources", default="val,eval", help="val = expert_r2_val128 (seed 9870) only for registered gates")
    a = ap.parse_args(); t0 = time.time()
    diff, nz = loader()(a.run, "final"); M = diff.model; H, ad, D = diff.horizon, diff.action_dim, diff.transition_dim
    blocks = list(M.particle_transformer.blocks); L = len(blocks)
    yawp = Probe(); yawp.load_state_dict(torch.load(os.path.join(HERE, "orientation_probe_tf_current.pt"))); yawp.eval()
    cap = dict(call=0, want=(0, 3), h={}, att={})

    def mk_out_hook(l):
        def hook(mod, inp, out):
            if cap["call"] in cap["want"]:
                cap["h"].setdefault((cap["call"], l), []).append(out[:, 0, 0, :].detach().numpy().copy())
        return hook

    def mk_attn_hook(l):
        def hook(mod, inp):
            if cap["call"] != 0:
                return
            x = inp[0]; B, N, T, C = x.shape; nh = mod.n_head; hd = C // nh
            q = mod.query(x).view(B, N * T, nh, hd).transpose(1, 2)[:, :, 0:1]           # query = action token, row 0
            k = mod.key(x).view(B, N * T, nh, hd).transpose(1, 2)
            w = torch.softmax((q @ k.transpose(-2, -1)) / np.sqrt(hd), -1)[:, :, 0].view(B, nh, N, T)   # (B, heads, token, row)
            parts = dict(goal_particles=w[:, :, 1:, H - 1].sum(-1), current_particles=w[:, :, 1:, 0].sum(-1),
                         future_particles=w[:, :, 1:, 1:H - 1].sum((-1, -2)), action_tokens=w[:, :, 0, :].sum(-1))
            cap["att"].setdefault(l, []).append({k_: v.detach().numpy() for k_, v in parts.items()})
        return hook
    for l, b in enumerate(blocks):
        b.register_forward_hook(mk_out_hook(l)); b.attn.register_forward_pre_hook(mk_attn_hook(l))
    M.particle_transformer.register_forward_hook(mk_out_hook("final"))   # final-layer action token (what the action decoder / aux head read)
    _orig = M.forward

    def counted(*args, **kw):
        out = _orig(*args, **kw); cap["call"] += 1; return out
    M.forward = counted

    def run(o, g, noise):
        """o, g (B,40,10) raw; noise (B,H,D) -> actions (B,H,3), pred obs (B,H,40,10); captures hooks"""
        cap["call"] = 0
        on = nz.normalize(o.reshape(len(o), -1), "observations").astype(np.float32); gn = nz.normalize(g.reshape(len(g), -1), "observations").astype(np.float32)
        with torch.no_grad():
            s = diff.conditional_sample({0: torch.from_numpy(on), H - 1: torch.from_numpy(gn)}, noise=torch.from_numpy(noise), n_steps=4, sort_by_value=False, verbose=False)
        tr = s.trajectories.numpy()
        return nz.unnormalize(tr[..., :ad], "actions"), nz.unnormalize(tr[..., ad:], "observations").reshape(len(o), H, 40, 10)

    def probe_pose(O):
        with torch.no_grad():
            P = yawp(torch.from_numpy(O.reshape(-1, 40, 10).astype(np.float32))).numpy()
        return np.stack([P[:, 2] / 5, P[:, 3] / 5, np.arctan2(P[:, 1], P[:, 0])], -1).reshape(*O.shape[:-2], 3)

    # ---------------- held-out states
    S = dict(o=[], g=[], pose=[], gpose=[], ep=[], near=[], src=[])
    srcs = [x for x in (("val_expert_9870", "data/expert_r2_val128"), ("eval_policy_9990", "data/fp150_eval_final_9990")) if x[0].split("_")[0] in a.sources.split(",")]
    for si, (nm, Dd) in enumerate(srcs):
        b = pickle.load(open(os.path.join(PT, Dd, "panda_push_replay_buffer_dlp.pkl"), "rb")); d = np.load(os.path.join(PT, Dd, "fullpose_sidecar.npz"))
        po, ee, gp, fs = d["poses"][:, :, 0], d["ee"], d["goal_pose"][:, 0], d["fp_success_t"].astype(bool)
        for i in range(len(gp)):
            for t in range(0, 150, a.stride):
                if fs[i, t]:
                    continue
                S["o"].append(b["observations"][i, t]); S["g"].append(b["goals"][i, 0]); S["pose"].append(po[i, t]); S["gpose"].append(gp[i])
                S["ep"].append(si * 1000 + i); S["near"].append(ee_to_T(ee[i, t], *po[i, t]) < 0.03); S["src"].append(si)
    S = {k: np.asarray(v) for k, v in S.items()}; n = len(S["ep"])
    print("states", n, "%.0fs" % (time.time() - t0), flush=True)
    NOISE = np.stack([np.random.RandomState(7919 * j + 1).randn(H, D) for j in range(n)]).astype(np.float32)
    for i in range(0, n, 256):
        run(S["o"][i:i + 256].astype(np.float32), S["g"][i:i + 256].astype(np.float32), NOISE[i:i + 256])
    print("forward done %.0fs" % (time.time() - t0), flush=True)
    R = dict(note=__doc__.split("\n")[0], run=a.run, n_states=int(n), attention={}, probes={})
    np.savez_compressed(os.path.join(HERE, f"conditioning_feats_{a.tag}.npz"), ep=S["ep"], pose=S["pose"], gpose=S["gpose"], near=S["near"],
                        **{f"call{c}_layer{l}": np.concatenate(v).astype(np.float32) for (c, l), v in cap["h"].items() if l in (2, 5, "final")})
    if hasattr(M, "aux_relpose_head"):   # the trained aux head's OWN prediction (reported; not G0)
        st = np.load(os.path.join(PT, "data/fp150_r2_2000/relpose_targets.npz"))
        with torch.no_grad():
            hp = M.aux_relpose_head(torch.from_numpy(np.concatenate(cap["h"][(3, "final")]))).numpy() * st["std"] + st["mean"]
        rel_ = wrap_angle(S["gpose"][:, 2] - S["pose"][:, 2]); bb = np.abs(rel_) > 0.4; ha = np.arctan2(hp[:, 1], hp[:, 0])
        R["aux_head_own_prediction_call3"] = dict(rel_yaw_median_rad=float(np.median(np.abs(wrap_angle(ha - rel_)))),
                                                  rel_yaw_sign_acc_abs_gt_0p4=float((np.sign(ha[bb]) == np.sign(rel_[bb])).mean()),
                                                  rel_xy_median_cm=float(100 * np.median(np.linalg.norm(hp[:, 2:] - (S["gpose"][:, :2] - S["pose"][:, :2]), axis=1))))
    for l in range(L):
        A = {k_: np.concatenate([x[k_] for x in cap["att"][l]]) for k_ in cap["att"][l][0]}
        R["attention"][f"layer_{l}"] = {k_: dict(mean=round(float(v.mean()), 4), max_head_mean=round(float(v.mean(0).max()), 4)) for k_, v in A.items()}
    R["attention"]["uniform_reference"] = dict(goal_particles=40 / 205, current_particles=40 / 205, future_particles=120 / 205, action_tokens=5 / 205)
    cur, gyaw = S["pose"][:, 2], S["gpose"][:, 2]; rel = wrap_angle(gyaw - cur)
    rxy = S["gpose"][:, :2] - S["pose"][:, :2]
    targets = dict(rel_yaw=np.stack([np.cos(rel), np.sin(rel)], 1), cur_yaw=np.stack([np.cos(cur), np.sin(cur)], 1),
                   goal_yaw=np.stack([np.cos(gyaw), np.sin(gyaw)], 1), rel_xy=rxy, cur_xy=S["pose"][:, :2])
    feats = {"input_raw_row0_row4": np.concatenate([S["o"].reshape(n, -1), S["g"].reshape(n, -1)], 1)}
    for (c, l), v in cap["h"].items():
        feats[f"call{c}_layer{l}"] = np.concatenate(v)
    big = np.abs(rel) > 0.4
    for fn, X in feats.items():
        row = {}
        for tn, Y in targets.items():
            P = ridge_cv(X.astype(np.float64), Y, S["ep"])
            if "yaw" in tn:
                e = ang_err(P, np.arctan2(Y[:, 1], Y[:, 0]))
                row[tn] = dict(median_rad=round(float(np.median(e)), 4), frac_lt_0p3=round(float((e < 0.3).mean()), 4))
                if tn == "rel_yaw":
                    ps = np.sign(np.arctan2(P[:, 1], P[:, 0])); row[tn]["sign_acc_abs_rel_gt_0p4"] = round(float((ps[big] == np.sign(rel[big])).mean()), 4)
            else:
                row[tn] = dict(r2=round(r2(P, Y), 4), median_err_cm=round(float(100 * np.median(np.linalg.norm(P - Y, axis=1))), 3))
        R["probes"][fn] = row
        print(fn, json.dumps(row), flush=True)
    # ---------------- (3) controlled goal-yaw sign test
    tr = pickle.load(open(os.path.join(PT, "data/fp150_r2_2000/panda_push_replay_buffer_dlp.pkl"), "rb"))
    Gimg = tr["goals"][:, 0].astype(np.float32); Gp = np.load(os.path.join(PT, "data/fp150_r2_2000/fullpose_sidecar.npz"))["goal_pose"][:, 0]; del tr
    rs = np.random.RandomState(1); cand = rs.permutation(n)[:600]; rows = []
    cur_hat = probe_pose(S["o"][cand][:, None].astype(np.float32))[:, 0]
    for j, ci in enumerate(cand):
        p, g = S["pose"][ci], S["gpose"][ci]
        need = wrap_angle(Gp[:, 2] - p[2]); dpos = np.linalg.norm(Gp[:, :2] - g[:2], axis=1)
        idx = np.where((dpos < 0.025) & (np.abs(need) > 0.4) & (np.abs(need) < 2.6))[0]
        if (need[idx] > 0).sum() < 2 or (need[idx] < 0).sum() < 2:
            continue
        idx = idx[:16]; k = len(idx)
        cap["want"] = ()
        A_, O_ = run(np.repeat(S["o"][ci][None], k, 0).astype(np.float32), Gimg[idx], np.repeat(NOISE[ci][None], k, 0))
        Pp = probe_pose(O_[:, 1:4]); prot = wrap_angle(Pp[:, -1, 2] - cur_hat[j, 2])
        # first-action torque about the T centre (EE position from the probe-free sidecar is not stored here; use the
        # predicted first-row hand displacement direction relative to the T: lever = predicted EE? -> use action only)
        rows.append(dict(state=int(ci), near=bool(S["near"][ci]), k=k, need=need[idx].tolist(), pred_rot=prot.tolist(),
                         cur_probe_err=float(abs(wrap_angle(cur_hat[j, 2] - p[2]))), a0=A_[:, 0, :2].tolist()))
    cap["want"] = (0, 3)

    def sign_stats(sel):
        nd = np.concatenate([r["need"] for r in sel]); pr = np.concatenate([r["pred_rot"] for r in sel])
        st = np.concatenate([[r["state"]] * r["k"] for r in sel])
        # within-state flip: mean predicted rotation for need>0 minus need<0 (per state), sign should be positive
        flips = [np.mean(np.array(r["pred_rot"])[np.array(r["need"]) > 0]) - np.mean(np.array(r["pred_rot"])[np.array(r["need"]) < 0]) for r in sel]
        a0 = [np.array(r["a0"]) for r in sel]
        act_sd = [float(np.linalg.norm(x - x.mean(0), axis=1).mean()) for x in a0]
        return dict(n_states=len(sel), n_pairs=int(nd.size), pred_rot_sign_correct=round(float((np.sign(pr) == np.sign(nd)).mean()), 4),
                    corr_pred_rot_need=round(float(np.corrcoef(pr, nd)[0, 1]), 4),
                    within_state_flip_positive_frac=round(float(np.mean(np.array(flips) > 0)), 4), within_state_flip_mean_rad=round(float(np.mean(flips)), 4),
                    first_action_goal_sd_units=round(float(np.mean(act_sd)), 4))
    R["goal_yaw_sign_test"] = dict(all=sign_stats(rows), near_contact=sign_stats([r for r in rows if r["near"]]),
                                   free=sign_stats([r for r in rows if not r["near"]]),
                                   probe_ambiguous_cur_err_gt_0p3=sign_stats([r for r in rows if r["cur_probe_err"] > 0.3]) if any(r["cur_probe_err"] > 0.3 for r in rows) else None)
    for lo, hi in ((0.4, 1.0), (1.0, 1.8), (1.8, 2.6)):
        sub = []
        for r in rows:
            m = (np.abs(r["need"]) >= lo) & (np.abs(r["need"]) < hi)
            if m.sum() >= 2 and (np.array(r["need"])[m] > 0).any() and (np.array(r["need"])[m] < 0).any():
                sub.append(dict(r, need=list(np.array(r["need"])[m]), pred_rot=list(np.array(r["pred_rot"])[m]), a0=list(np.array(r["a0"])[m]), k=int(m.sum())))
        R["goal_yaw_sign_test"][f"abs_need_{lo}-{hi}"] = sign_stats(sub) if sub else None
    print("SIGN TEST", json.dumps(R["goal_yaw_sign_test"]), flush=True)
    R["wall_s"] = round(time.time() - t0)
    json.dump(R, open(os.path.join(PT, "results", f"diag_conditioning_{a.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
