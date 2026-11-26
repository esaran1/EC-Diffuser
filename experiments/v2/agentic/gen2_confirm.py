"""Scorer for the pre-registered gen round-1 confirmation (agentic/gates_gen2.json) and the v3 fallback
(corrective/gates_v3.json) on fresh W4-W7. Denominator: ALL triggered segments. Run once.
Usage: gen2_confirm.py   -> results/confirm_gen2_W47.json
Arms (identical scenarios/noise keys): policy-only cw47off, gen r1 cw47r1, gen r0 cw47r0, v3 cw47v3."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(V2, "corrective"), os.path.join(HERE, "tasks/pandapush"), os.path.join(V2, "../submission")]
from v3_validation import score  # noqa: E402
from dev_feedback import classify, edge  # noqa: E402
from verify_segments import verify  # noqa: E402
import analyze as A  # noqa: E402
SETS = ["W4", "W5", "W6", "W7"]; OUT = os.path.join(V2, "results/corrective")


def wilson(k, n, z=1.645):
    if n == 0:
        return [float("nan")] * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((c - h) / d), float((c + h) / d)]


def arm(tag):
    res, rows = score(tag, SETS, "cw47off")
    geo, ver, nbr = [], [], []
    for r in rows:
        Z = np.load(os.path.join(OUT, "%s_%s_teacheron_R1.npz" % (tag, r["set"])))
        st, gr = Z["states"].astype(np.float64), Z["goal_rendered"].astype(np.float64); j = None
        J = json.load(open(os.path.join(OUT, "%s_%s_teacheron_R1.json" % (tag, r["set"]))))
        sg = [s for s in J["segments"] if s["set_ep"] == r["ep"] and s["t0"] == r["t0"]][0]; j = sg["cube"]
        esc = any(edge(st[r["ep"], min(t, 100), 1 + j]) < 0 for t in range(r["t0"], r["t0"] + 3))
        geo.append(classify(st[r["ep"], r["t0"], 1:], gr[r["ep"]], j, esc))
        ver.append(verify(st[r["ep"]], gr[r["ep"]], j, r["t0"], r["t1"]))
        nbr.append(max(float(np.linalg.norm(st[r["ep"], r["t1"], 1 + k] - st[r["ep"], r["t0"], 1 + k])) for k in range(3) if k != j))
    n = len(rows); P1 = [r["goal_gain"] >= 0.02 and not r["escape"] and not r["harm"] for r in rows]
    ib = [r["status"] in ("infeasible", "blocked") for r in rows]
    feas = [g == "geometrically_feasible" for g in geo]
    res.update(P1_productive_correction=float(np.mean(P1)), P1_wilson90=wilson(sum(P1), n),
               infeasible_or_blocked_wilson90=wilson(sum(ib), n),
               reach_within_17=float(np.mean([r["status"] == "solved" or (r["t_reach"] is not None and r["t_reach"] <= 17) for r in rows])),
               reach_within_12_wilson90=wilson(sum(r["reach"] for r in rows), n),
               geometry_counts={k: geo.count(k) for k in set(geo)},
               feasible_only=dict(n=sum(feas), P1=float(np.mean([p for p, f in zip(P1, feas) if f])) if any(feas) else None,
                                  reach12=float(np.mean([r["reach"] for r, f in zip(rows, feas) if f])) if any(feas) else None,
                                  infeasible_or_blocked=float(np.mean([b for b, f in zip(ib, feas) if f])) if any(feas) else None),
               reported_not_gating_added_before_W47=dict(
                   physically_verified_productive_contact=float(np.mean([v["verified"] for v in ver])),
                   productive_contact=float(np.mean([v["productive"] and v["contact"] for v in ver])),
                   from_behind_detour=float(np.mean([v["detour"] for v in ver])),
                   neighbour_displaced_gt_1cm=float(np.mean([d > 0.01 for d in nbr])), neighbour_displaced_gt_3cm=float(np.mean([d > 0.03 for d in nbr])),
                   false_infeasible_on_feasible_geometry=float(np.mean([b for b, f in zip(ib, feas) if f])) if any(feas) else None),
               goal_gain_median_all=float(np.median([r["goal_gain"] for r in rows])), intervention_steps_median=res["steps_median"])
    return res, rows


def main():
    out = {}
    for name, tag in (("gen_r1", "cw47r1"), ("gen_r0", "cw47r0"), ("v3", "cw47v3")):
        res, rows = arm(tag)
        Zs = [np.load(os.path.join(OUT, "%s_%s_teacheron_R1.npz" % (tag, s)))["success"].astype(bool) for s in SETS]
        Zo = [np.load(os.path.join(OUT, "cw47off_%s_teacheroff_R1.npz" % s))["success"].astype(bool) for s in SETS]
        res["hybrid_fail_policy_success_episodes"] = int((~np.concatenate(Zs) & np.concatenate(Zo)).sum())
        gen2 = dict(P1_ge_60=res["P1_productive_correction"] >= 0.60, G1_reach_ge_70=res["reach_within_12"] >= 0.70,
                    G2_escape_le_5=res["escape_in_segment"] <= 0.05, G3_harm_le_10=res["harm"] <= 0.10,
                    G5_safe_disengage_ge_90=res["safe_disengage"] >= 0.90, G4_hybrid_gt_policy=res["hybrid_vs_policy_only"]["d_pp"] > 0)
        gen2["PASS"] = all(gen2.values())
        res["gates_gen2"] = gen2; res["gates_v3_G1_G6"] = res.pop("gates")
        out[name] = dict(res, segments=rows)
    out["decision"] = ("gen_r1" if out["gen_r1"]["gates_gen2"]["PASS"] else
                       "v3" if out["v3"]["gates_v3_G1_G6"]["PASS"] else "none")
    out["decision_rule"] = "corrective/gates_corr4.json teacher_selection"
    json.dump(out, open(os.path.join(V2, "results/confirm_gen2_W47.json"), "w"), indent=1)
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "segments"} if isinstance(v, dict) else v) for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
