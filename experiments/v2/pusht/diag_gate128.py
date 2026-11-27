"""CPU diagnosis of the 100-step expert-gate run (data/goalfix_gate128, goalArmPark round 1, FAILED gate 99/128).

Per episode from fullpose_sidecar.npz: position / yaw error at steps 50, 75, 90, 100; normalised error
e = max(pos / 0.02, yaw / 0.3) (full-pose success <=> e <= 1 with yaw strictly < 0.3); progress over steps 80-100.
Failure classes (rules fixed before looking at the per-episode output; first match wins):
  tilt_or_offtable : T tilt > 0.1 rad or T below the table at any step
  blocked          : expert phase BLOCKED in >= 25% of steps 80-99
  still_converging : e(100) <= 0.8 * e(80) and e decreased in >= 2 of the 4 5-step blocks of 80-100
  oscillating      : not converging, and the range of e over 80-100 >= 0.3 * mean(e over 80-100)
  stalled          : otherwise
Successes: first full-pose step, final errors.
Output: results/diag_gate128.json
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fullpose_expert as fe  # noqa: E402

D = os.path.join(HERE, "data", "goalfix_gate128")
OUT = os.path.join(HERE, "results", "diag_gate128.json")


def main():
    d = np.load(os.path.join(D, "fullpose_sidecar.npz")); s = json.load(open(os.path.join(D, "summary.json")))
    pe, ye = d["pos_err_t"][..., 0].astype(np.float64), d["yaw_err_t"][..., 0].astype(np.float64)   # (N, T+1)
    fs = d["fp_success_t"]; N, T1 = fs.shape; T = T1 - 1
    e = np.maximum(pe / 0.02, ye / 0.3)
    tilt, z = d["tilt"][..., 0], d["z"][..., 0]; ph = d["phase"]; P = {p: i for i, p in enumerate(fe.PHASES)}
    goal = d["goal_pose"][:, 0]; start = d["poses"][:, 0, 0]
    from fullpose_metric import wrap_angle
    req_xy = np.linalg.norm(goal[:, :2] - start[:, :2], axis=1); req_yaw = np.abs(wrap_angle(goal[:, 2] - start[:, 2]))
    rows, classes = [], {}
    for i in np.where(~fs[:, -1])[0]:
        w = e[i, 80:101]; blocks = [w[k * 5] - w[k * 5 + 5] for k in range(4)]
        if (tilt[i] > 0.1).any() or (z[i] < 1.025 - 0.01).any():
            c = "tilt_or_offtable"
        elif (ph[i, 80:100] == P["BLOCKED"]).mean() >= 0.25:
            c = "blocked"
        elif e[i, 100] <= 0.8 * e[i, 80] and sum(b > 0 for b in blocks) >= 2:
            c = "still_converging"
        elif (w.max() - w.min()) >= 0.3 * w.mean():
            c = "oscillating"
        else:
            c = "stalled"
        classes[c] = classes.get(c, 0) + 1
        fr = {p: round(float((ph[i] == P[p]).mean()), 3) for p in fe.PHASES}
        fr_late = {p: round(float((ph[i, 80:100] == P[p]).mean()), 3) for p in fe.PHASES}
        rows.append(dict(ep=int(i), cls=c,
                         pos_err={t: round(float(pe[i, t]), 4) for t in (50, 75, 90, 100)},
                         yaw_err={t: round(float(ye[i, t]), 3) for t in (50, 75, 90, 100)},
                         norm_err={t: round(float(e[i, t]), 2) for t in (0, 50, 80, 100)},
                         progress_80_100_per10=round(float((e[i, 80] - e[i, 100]) / 2), 3),
                         pos_rate_80_100_mm_per10=round(float((pe[i, 80] - pe[i, 100]) * 1e3 / 2), 2),
                         yaw_rate_80_100_rad_per10=round(float((ye[i, 80] - ye[i, 100]) / 2), 3),
                         max_tilt=round(float(tilt[i].max()), 3), phase_frac=fr, phase_frac_80_100=fr_late,
                         req_xy=round(float(req_xy[i]), 3), req_yaw=round(float(req_yaw[i]), 3),
                         goal_xy=goal[i, :2].round(3).tolist()))
    ok = fs[:, -1]
    first = np.where(fs[:, 1:].any(1), fs[:, 1:].argmax(1) + 1, -1)
    succ = dict(n=int(ok.sum()), first_success_step=dict(median=float(np.median(first[ok])), p75=float(np.percentile(first[ok], 75)),
                                                           p90=float(np.percentile(first[ok], 90)), max=int(first[ok].max()),
                                                           frac_after_60=round(float((first[ok] > 60).mean()), 3),
                                                           frac_after_80=round(float((first[ok] > 80).mean()), 3)),
                final_pos_err_median=round(float(np.median(pe[ok, -1])), 4), final_yaw_err_median=round(float(np.median(ye[ok, -1])), 3))
    tert = lambda v: np.digitize(v, np.percentile(v, [100 / 3, 200 / 3]))  # noqa: E731
    by = {}
    for name, v in (("req_xy", req_xy), ("req_yaw", req_yaw)):
        t = tert(v); by[name] = [dict(tertile=k, range=[round(float(v[t == k].min()), 3), round(float(v[t == k].max()), 3)],
                                      success=round(float(ok[t == k].mean()), 3), n=int((t == k).sum())) for k in range(3)]
    fails_e = np.array([r["norm_err"][100] for r in rows])
    out = dict(source="experiments/v2/pusht/data/goalfix_gate128 (goalArmPark round 1, seed 9200, n=128, T=100)",
               rules=__doc__.split("Failure classes")[1].split("Successes")[0].strip(),
               n=N, T=T, success_final=float(ok.mean()), n_fail=len(rows), failure_classes=classes,
               failures_norm_err_at_100=dict(median=float(np.median(fails_e)), frac_below_1p5=float((fails_e < 1.5).mean()),
                                             frac_below_2=float((fails_e < 2).mean())),
               success_by_tertile=by, successes=succ, failures=rows,
               summary_json=dict(steps_to_first_success_median=s["steps_to_first_success_median"], tilt_events=s["tilt_events_gt_0p1rad"]))
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("success_final", "n_fail", "failure_classes", "failures_norm_err_at_100", "success_by_tertile", "successes")}, indent=1))
    for r in rows:
        print(r["ep"], r["cls"], r["norm_err"], "pos", r["pos_err"][100], "yaw", r["yaw_err"][100], "prog/10", r["progress_80_100_per10"],
              "late", {k: v for k, v in r["phase_frac_80_100"].items() if v}, "tilt", r["max_tilt"])


if __name__ == "__main__":
    main()
