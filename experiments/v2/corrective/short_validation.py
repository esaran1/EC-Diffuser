"""Gates for the SHORTENED corrective intervention (new hypothesis; fixed before results), fresh sets V4,V5:
  G1 reach   : >= 70% of ALL triggered segments reach correct push contact (first PUSH step) within 12 steps
               (infeasible / no_reach count as failures; infeasible also reported separately)
  G2 escape  : <= 5% of triggered segments: target cube leaves the table during the segment
  G3 harm    : <= 10%: a cube solved at trigger time is > 4 cm from its goal at segment end
  G4 hybrid  : hybrid (teacher on) episode success > policy-only (teacher off) on the same 192 paired episodes
               (point estimate; paired McNemar + bootstrap 90% CI reported -- simulator nondeterminism flips
               ~12-18% of outcomes between reruns, so the CI is the honest uncertainty)
-> results/short_validation.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE); OUT = os.path.join(V2, "results/corrective")
sys.path.insert(0, os.path.join(V2, "../submission"))
import analyze as A  # noqa: E402
edge = lambda p: np.minimum(0.25 - np.abs(p[..., 0]), 0.30 - np.abs(p[..., 1]))
SETS = ("V4", "V5")


def load(mode, s):
    return json.load(open(os.path.join(OUT, "sval_%s_teacher%s_R1.json" % (s, mode)))), np.load(os.path.join(OUT, "sval_%s_teacher%s_R1.npz" % (s, mode)))


rows, succ_on, succ_off, off_on, off_off = [], [], [], [], []
for s in SETS:
    J, Z = load("on", s); Jf, Zf = load("off", s)
    st, gr = Z["states"].astype(np.float64), Z["goal_rendered"].astype(np.float64)
    for sg in J["segments"]:
        e, j, t0, t1 = sg["set_ep"], sg["cube"], sg["t0"], sg["t1"]
        solved0 = [k for k in range(3) if k != j and np.linalg.norm(st[e, t0, 1 + k] - gr[e, k]) <= 0.04]
        reach = sg.get("status") == "solved" or (sg.get("t_reach") is not None and sg["t_reach"] <= 12)
        rows.append(dict(set=s, ep=e, status=sg.get("status"), reach=bool(reach), t_reach=sg.get("t_reach"), steps=t1 - t0,
                         escape=bool((edge(st[e, t0:t1 + 1, 1 + j]) < 0).any()), escape_end=bool(edge(st[e, -1, 1 + j]) < 0),
                         harm=any(np.linalg.norm(st[e, t1, 1 + k] - gr[e, k]) > 0.04 for k in solved0),
                         goal_gain=float(np.linalg.norm(st[e, t0, 1 + j] - gr[e, j]) - np.linalg.norm(st[e, t1, 1 + j] - gr[e, j])),
                         ep_success=bool(Z["success"][e])))
    succ_on.append(Z["success"].astype(bool)); succ_off.append(Zf["success"].astype(bool))
    for z, L in ((Z, off_on), (Zf, off_off)):
        fx = z["final_xy"]; L.append(((np.abs(fx[..., 0]) > 0.25) | (np.abs(fx[..., 1]) > 0.30)).any(-1))
S_on, S_off = np.concatenate(succ_on), np.concatenate(succ_off)
f = lambda k: float(np.mean([r[k] for r in rows]))
stat = {}
for r in rows:
    stat[r["status"]] = stat.get(r["status"], 0) + 1
res = dict(n_segments=len(rows), episodes_with_trigger=len({(r["set"], r["ep"]) for r in rows}), status_counts=stat,
           infeasible_frac=float(np.mean([r["status"] == "infeasible" for r in rows])),
           reach_within_12=f("reach"), t_reach_median=float(np.median([r["t_reach"] for r in rows if r["t_reach"] is not None])),
           escape_in_segment=f("escape"), escape_target_by_episode_end=f("escape_end"), harm=f("harm"),
           goal_gain_median_m=float(np.median([r["goal_gain"] for r in rows])),
           hybrid_vs_policy_only=A.pair(S_on, S_off),
           episode_off_table_rate=dict(hybrid=float(np.concatenate(off_on).mean()), policy_only=float(np.concatenate(off_off).mean())))
g = dict(G1_reach_ge_70=res["reach_within_12"] >= 0.70, G2_escape_le_5=res["escape_in_segment"] <= 0.05,
         G3_harm_le_10=res["harm"] <= 0.10, G4_hybrid_gt_policy=res["hybrid_vs_policy_only"]["d_pp"] > 0)
g["PASS"] = all(g.values()); res["gates"] = g
json.dump(dict(res, segments=rows), open(os.path.join(V2, "results/short_validation.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
