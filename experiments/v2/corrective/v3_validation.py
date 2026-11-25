"""Scorer for teacher v3 (gates registered in gates_v3.json before any v3 simulator run).
Usage: v3_validation.py ON_TAG SETS [OFF_TAG] OUTNAME
  ON_TAG/SETS : teacher-on units <ON_TAG>_<set>_teacheron_R1; OFF_TAG: policy-only units <OFF_TAG>_<set>_teacheroff_R1
  (G4 needs OFF_TAG; development runs may omit it). -> results/<OUTNAME>.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE); OUT = os.path.join(V2, "results/corrective")
sys.path.insert(0, os.path.join(V2, "../submission"))
import analyze as A  # noqa: E402
edge = lambda p: np.minimum(0.25 - np.abs(p[..., 0]), 0.30 - np.abs(p[..., 1]))


def score(on_tag, sets, off_tag=None):
    rows, S_on, S_off, off_on, off_off = [], [], [], [], []
    for s in sets:
        J = json.load(open(os.path.join(OUT, "%s_%s_teacheron_R1.json" % (on_tag, s)))); Z = np.load(os.path.join(OUT, "%s_%s_teacheron_R1.npz" % (on_tag, s)))
        PH = J.get("phases"); st, gr = Z["states"].astype(np.float64), Z["goal_rendered"].astype(np.float64)
        for sg in J["segments"]:
            e, j, t0, t1 = sg["set_ep"], sg["cube"], sg["t0"], sg["t1"]
            solved0 = [k for k in range(3) if k != j and np.linalg.norm(st[e, t0, 1 + k] - gr[e, k]) <= 0.04]
            tr = sg.get("t_reach"); reach = sg.get("status") == "solved" or (tr is not None and tr <= 12)
            tp = t0 + tr if tr is not None else t1                         # first PUSH step (or segment end)
            ed = edge(st[e, t0:tp + 1, 1 + j])
            phases = [PH[p] for p in Z["phase"][e, t0:t1] if p >= 0] if PH else []
            rows.append(dict(set=s, ep=e, t0=t0, t1=t1, status=sg.get("status"), reach=bool(reach), t_reach=tr, steps=t1 - t0,
                             escape=bool((edge(st[e, t0:t1 + 1, 1 + j]) < 0).any()), escape_end=bool(edge(st[e, -1, 1 + j]) < 0),
                             harm=any(np.linalg.norm(st[e, t1, 1 + k] - gr[e, k]) > 0.04 for k in solved0),
                             safe_disengage=bool(ed.min() >= ed[0] - 0.01),
                             goal_gain=float(np.linalg.norm(st[e, t0, 1 + j] - gr[e, j]) - np.linalg.norm(st[e, t1, 1 + j] - gr[e, j])),
                             edge0=float(ed[0]), ep_success=bool(Z["success"][e]), phases="".join(p[0] for p in phases)))
        S_on.append(Z["success"].astype(bool)); fx = Z["final_xy"]; off_on.append(((np.abs(fx[..., 0]) > 0.25) | (np.abs(fx[..., 1]) > 0.30)).any(-1))
        if off_tag:
            Zf = np.load(os.path.join(OUT, "%s_%s_teacheroff_R1.npz" % (off_tag, s))); S_off.append(Zf["success"].astype(bool))
            fx = Zf["final_xy"]; off_off.append(((np.abs(fx[..., 0]) > 0.25) | (np.abs(fx[..., 1]) > 0.30)).any(-1))
    f = lambda k, R=rows: float(np.mean([r[k] for r in R])) if R else float("nan")
    stat = {}
    for r in rows:
        stat[str(r["status"])] = stat.get(str(r["status"]), 0) + 1
    reached = [r for r in rows if r["reach"]]
    res = dict(on_tag=on_tag, off_tag=off_tag, sets=list(sets), n_segments=len(rows), episodes_with_trigger=len({(r["set"], r["ep"]) for r in rows}),
               status_counts=stat, infeasible_or_blocked_frac=float(np.mean([r["status"] in ("infeasible", "blocked") for r in rows])),
               reach_within_12=f("reach"), t_reach_median=float(np.median([r["t_reach"] for r in rows if r["t_reach"] is not None])),
               steps_median=float(np.median([r["steps"] for r in rows])),
               escape_in_segment=f("escape"), escape_target_by_episode_end=f("escape_end"), harm=f("harm"), safe_disengage=f("safe_disengage"),
               goal_gain_median_reached_m=float(np.median([r["goal_gain"] for r in reached])) if reached else float("nan"),
               reach_near_edge_lt5cm=f("reach", [r for r in rows if r["edge0"] < 0.05]), n_near_edge_lt5cm=sum(r["edge0"] < 0.05 for r in rows),
               hybrid_episode_success=float(np.concatenate(S_on).mean()), hybrid_off_table=float(np.concatenate(off_on).mean()))
    if off_tag:
        res.update(hybrid_vs_policy_only=A.pair(np.concatenate(S_on), np.concatenate(S_off)), policy_only_off_table=float(np.concatenate(off_off).mean()))
    g = dict(G1_reach_ge_70=res["reach_within_12"] >= 0.70, G2_escape_le_5=res["escape_in_segment"] <= 0.05, G3_harm_le_10=res["harm"] <= 0.10,
             G5_safe_disengage_ge_90=res["safe_disengage"] >= 0.90, G6_progress_gt_0=res["goal_gain_median_reached_m"] > 0)
    if off_tag:
        g["G4_hybrid_gt_policy"] = res["hybrid_vs_policy_only"]["d_pp"] > 0
    g["PASS"] = all(g.values()) and bool(off_tag); res["gates"] = g
    return res, rows


if __name__ == "__main__":
    a = sys.argv[1:]
    on_tag, sets, off_tag, name = a[0], a[1].split(","), (a[2] if len(a) == 4 else None), a[-1]
    res, rows = score(on_tag, sets, off_tag)
    json.dump(dict(res, segments=rows), open(os.path.join(V2, "results", name + ".json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
