"""Teacher validation gate (fixed before results): on FEASIBLE near-edge wrong-side trigger states from fresh
scenario sets (V0,V1), teacher ON must give
   target-cube escape <= 5%   (policy-only continuation on the probe data: 22%),
   local correction >= 70%    (target cube within 4 cm of its rendered goal at segment end, <= 30 steps),
   harm <= 10%                (a cube solved at trigger time ends the segment > 4 cm from its goal).
Teacher OFF on the same scenarios = matched policy-only continuation (same trigger, same 30-step window).
Also reported: infeasible fraction, end phases, steps, episode success, escape by episode end.
-> results/teacher_validation.json"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.dirname(HERE), "results/corrective")
edge = lambda p: np.minimum(0.25 - np.abs(p[..., 0]), 0.30 - np.abs(p[..., 1]))


def seg_metrics(tag, mode, sets=("V0", "V1")):  # noqa: E501
    rows, eps = [], []
    for s in sets:
        J = json.load(open(os.path.join(OUT, "%s_%s_teacher%s_R1.json" % (tag, s, mode))))
        Z = np.load(os.path.join(OUT, "%s_%s_teacher%s_R1.npz" % (tag, s, mode)))
        st, gr, succ = Z["states"].astype(np.float64), Z["goal_rendered"].astype(np.float64), Z["success"].astype(bool)
        eps.append(succ)
        first = {}
        for sg in J["segments"]:
            e, j, t0 = sg["set_ep"], sg["cube"], sg["t0"]
            t1 = min(t0 + 30, 100) if mode == "off" else sg["t1"]
            d = np.linalg.norm(st[e, :, 1 + j] - gr[e, j], axis=-1)
            solved0 = [k for k in range(3) if k != j and np.linalg.norm(st[e, t0, 1 + k] - gr[e, k]) <= 0.04]
            rows.append(dict(set=s, ep=e, t0=t0, steps=t1 - t0, end=sg.get("end_phase"), first=e not in first,
                             infeasible=sg.get("end_phase") == "INFEASIBLE",
                             local_ok=bool(d[t1] <= 0.04), progress=float(d[t0] - d[t1]),
                             escape_seg=bool((edge(st[e, t0:t1 + 1, 1 + j]) < 0).any()), escape_end=bool(edge(st[e, -1, 1 + j]) < 0),
                             harm=any(np.linalg.norm(st[e, t1, 1 + k] - gr[e, k]) > 0.04 for k in solved0), ep_success=bool(succ[e]),
                             edge0=float(edge(st[e, t0, 1 + j]))))
            first.setdefault(e, True)
    return rows, np.concatenate(eps)


def summ(rows, feasible_only):
    R = [r for r in rows if not (feasible_only and r["infeasible"])]
    if not R:
        return None
    f = lambda k: float(np.mean([r[k] for r in R]))
    ends = {}
    for r in R:
        ends[r["end"]] = ends.get(r["end"], 0) + 1
    return dict(n=len(R), local_correction=f("local_ok"), escape_in_segment=f("escape_seg"), escape_by_episode_end=f("escape_end"),
                harm=f("harm"), episode_success=f("ep_success"), progress_median_m=float(np.median([r["progress"] for r in R])),
                steps_median=float(np.median([r["steps"] for r in R])), end_phases=ends)


res = {}
for key, tag, mode, sets in (("teacher_v1_on_V0V1", "val", "on", ("V0", "V1")), ("policy_only_V0V1", "val", "off", ("V0", "V1")),
                             ("teacher_v2_on_V2V3", "val2", "on", ("V2", "V3"))):
    try:
        rows, eps = seg_metrics(tag, mode, sets)
    except FileNotFoundError:
        continue
    res[key] = dict(n_episodes=int(len(eps)), episode_success=float(eps.mean()), n_segments=len(rows),
                    episodes_with_trigger=len({(r["set"], r["ep"]) for r in rows}),
                    infeasible_frac=float(np.mean([r["infeasible"] for r in rows])) if rows else None,
                    all_segments=summ(rows, False), feasible_segments=summ(rows, True),
                    first_segment_per_episode=summ([r for r in rows if r["first"]], True))
for key in ("teacher_v1_on_V0V1", "teacher_v2_on_V2V3"):
    if key in res:
        fs = res[key]["feasible_segments"]
        g = dict(escape_le_5pct=fs["escape_in_segment"] <= 0.05, local_correction_ge_70pct=fs["local_correction"] >= 0.70,
                 harm_le_10pct=fs["harm"] <= 0.10)
        g["PASS"] = all(g.values()); res[key]["gate"] = g
json.dump(res, open(os.path.join(os.path.dirname(HERE), "results/teacher_validation.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
