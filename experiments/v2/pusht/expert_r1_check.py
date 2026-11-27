"""CPU analysis of the r1 expert validation run (gates_expert_r1.json) against the original-expert run (seed 9700).
Usage: expert_r1_check.py [--val data/expert_r1_val128] [--ref data/goalfix2_gate128_fp150] -> results/expert_r1_validation.json"""
import argparse, json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from goalfix_check import ee_to_T, wilson  # noqa: E402
from fullpose_metric import wrap_angle  # noqa: E402
import fullpose_expert as fe  # noqa: E402
import fullpose_expert_r1 as r1  # noqa: E402

OUT = os.path.join(HERE, "results", "expert_r1_validation.json")


def analyse(D, phases):
    d = np.load(os.path.join(D, "fullpose_sidecar.npz")); s = json.load(open(os.path.join(D, "summary.json")))
    b = pickle.load(open(os.path.join(D, "panda_push_replay_buffer_dlp.pkl"), "rb"))
    A = b["actions"]; N, T = A.shape[:2]
    fs = d["fp_success_t"]; po, gp = d["poses"][:, :, 0], d["goal_pose"][:, 0]; ee = d["ee"]
    pe = np.linalg.norm(po[..., :2] - gp[:, None, :2], axis=-1); ye = np.abs(wrap_angle(po[..., 2] - gp[:, None, 2]))
    e = np.maximum(pe / 0.02, ye / 0.3)
    k150, k100 = int(fs[:, T].sum()), int(fs[:, 100].sum())
    cmd = A[..., :2] * fe.M_PER_UNIT * fe.GAIN; exe = ee[:, 1:] - ee[:, :-1]
    c = np.linalg.norm(cmd, axis=-1); proj = (exe * cmd).sum(-1) / np.maximum(c, 1e-9); en = np.linalg.norm(exe, axis=-1)
    dist = np.array([[ee_to_T(ee[i, t], po[i, t, 0], po[i, t, 1], po[i, t, 2]) for t in range(T)] for i in range(N)])
    near, free = dist < 0.03, dist > 0.03
    ratio = {}
    for nm, m in (("near_T", near), ("free", free)):
        rows = []
        for lo, hi in ((0.002, 0.006), (0.006, 0.015), (0.015, 0.025), (0.025, 0.05), (0.05, 0.2)):
            sel = m & (c >= lo) & (c < hi)
            if sel.sum():
                rows.append(dict(cmd_mm=[lo * 1e3, hi * 1e3], n=int(sel.sum()), exec_ratio_q10_q50_q90=np.percentile(proj[sel] / c[sel], [10, 50, 90]).round(3).tolist()))
        ratio[nm] = rows
    ineff = (en < 5e-4) & (c >= 0.002)
    out = dict(n=N, T=T, success_150=k150 / N, k150=k150, wilson95_150=wilson(k150, N), success_100=k100 / N, k100=k100, wilson95_100=wilson(k100, N),
               clamp_events=s["clamp_events"], gate_pass=bool(k150 / N >= 0.8 and s["clamp_events"] == 0),
               final_pos_err=dict(median=float(np.median(pe[:, T])), p90=float(np.percentile(pe[:, T], 90))),
               final_yaw_err=dict(median=float(np.median(ye[:, T])), p90=float(np.percentile(ye[:, T], 90))),
               exec_ratio_by_command=ratio,
               ineffective_commands=dict(frac_of_steps=float(ineff.mean()), near_T=int((ineff & near).sum()), free=int((ineff & free).sum()),
                                         steps_with_cmd_ge_2mm=int((c >= 0.002).sum())),
               a_z_range=[float(A[..., 2].min()), float(A[..., 2].max())],
               tilt_events_gt_0p1rad=s["tilt_events_gt_0p1rad"], episodes_with_tilt=int((d["tilt"][..., 0] > 0.1).any(1).sum()),
               off_table_events=s["off_table_events"], goal_settle_yaw_shift_max=s["goal_settle_yaw_shift_max"],
               contended_chunks=s["contended_chunks"], config=s["config"], phase_frac=s["phase_frac"])
    if "ee_z" in d.files:
        z = d["ee_z"][:, :T]; out["ee_z_near_T_q10_q50_q90"] = np.percentile(z[near], [10, 50, 90]).round(4).tolist()
    out["ee_centre_over_T_steps_frac"] = float((dist == 0).mean())
    # overshoot: normalised error rising by > 1 within 5 steps after a PUSH step
    P = {p: i for i, p in enumerate(phases)}; ph = d["phase"]
    over = 0
    for i in range(N):
        for t in np.where(ph[i] == P["PUSH"])[0]:
            if t + 5 <= T and e[i, t + 1:t + 6].max() > e[i, t] + 1:
                over += 1
    out["overshoot_push_steps"] = over
    first = np.where(fs[:, 1:].any(1), fs[:, 1:].argmax(1) + 1, -1)
    out["first_success_step"] = dict(median=float(np.median(first[first > 0])), p90=float(np.percentile(first[first > 0], 90))) if (first > 0).any() else None
    rxy = np.linalg.norm(gp[:, :2] - po[:, 0, :2], axis=1); ryaw = np.abs(wrap_angle(gp[:, 2] - po[:, 0, 2]))
    tert = lambda v: np.digitize(v, np.percentile(v, [100 / 3, 200 / 3]))  # noqa: E731
    ok = fs[:, T]
    out["success_by_tertile"] = {nm: [dict(tertile=k, range=[round(float(v[tert(v) == k].min()), 3), round(float(v[tert(v) == k].max()), 3)],
                                           success=round(float(ok[tert(v) == k].mean()), 3), n=int((tert(v) == k).sum())) for k in range(3)]
                                 for nm, v in (("req_xy", rxy), ("req_yaw", ryaw))}
    # failure mechanisms (pre-registered rules, last 20 steps)
    tilt, zT = d["tilt"][..., 0], d["z"][..., 0]; cls = {}; rows = []
    for i in np.where(~ok)[0]:
        a0 = T - 20
        if (tilt[i] > 0.1).any() or (zT[i] < 1.015).any():
            m = "tilt_or_offtable"
        elif ("UNREACHABLE" in P and (ph[i, a0:T] == P["UNREACHABLE"]).any()) or (ee[i, a0:T, 0] < -0.18).mean() >= 0.5:
            m = "reachability"
        elif ((ph[i, a0:T] == P["PUSH"]) & (proj[i, a0:T] < 0.3 * np.maximum(c[i, a0:T], 1e-9))).mean() >= 0.5:
            m = "control"
        elif abs(e[i, T] - e[i, T - 20]) < 0.2 * e[i, T - 20]:
            m = "contact_strategy"
        else:
            m = "other"
        cls[m] = cls.get(m, 0) + 1
        row = dict(ep=int(i), mech=m, pos_err=round(float(pe[i, T]), 4), yaw_err=round(float(ye[i, T]), 3),
                   e={t: round(float(e[i, t]), 2) for t in (0, 50, 100, 150) if t <= T}, goal_xy=gp[i, :2].round(3).tolist(),
                   last20_phases={p: int((ph[i, a0:T] == k).sum()) for p, k in P.items() if (ph[i, a0:T] == k).any()})
        if "expert_stats" in d.files:
            row["stats"] = dict(zip([str(x) for x in d["expert_stats_keys"][i]], d["expert_stats"][i].tolist()))
        rows.append(row)
    out["failure_mechanisms"] = cls; out["failures"] = rows
    if "expert_stats" in d.files:
        st = d["expert_stats"]; keys = [str(x) for x in d["expert_stats_keys"][0]]
        out["r1_counters_total"] = dict(zip(keys, st.sum(0).tolist()))
        out["r1_counters_episodes_nonzero"] = dict(zip(keys, (st > 0).sum(0).tolist()))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--val", default=os.path.join(HERE, "data/expert_r1_val128"))
    ap.add_argument("--ref", default=os.path.join(HERE, "data/goalfix2_gate128_fp150")); a = ap.parse_args()
    V = dict(preregistration="experiments/v2/pusht/gates_expert_r1.json", r1=analyse(a.val, r1.PHASES), original_9700=analyse(a.ref, fe.PHASES))
    V["gate"] = dict(rule=">= 0.80 full-pose success at step 150 and clamp_events == 0", value=V["r1"]["success_150"],
                     wilson95=V["r1"]["wilson95_150"], clamp_events=V["r1"]["clamp_events"], result="PASS" if V["r1"]["gate_pass"] else "FAIL")
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for k in ("notes", "gpu_h", "diagnosis"):
        if k in old:
            V[k] = old[k]
    json.dump(V, open(OUT, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    for k in ("success_150", "wilson95_150", "success_100", "wilson95_100", "clamp_events", "failure_mechanisms", "ineffective_commands",
              "tilt_events_gt_0p1rad", "episodes_with_tilt", "off_table_events", "overshoot_push_steps", "ee_centre_over_T_steps_frac"):
        print(k, "r1:", V["r1"].get(k), "| orig:", V["original_9700"].get(k))
    print("GATE", V["gate"])


if __name__ == "__main__":
    main()
