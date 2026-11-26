"""Structured DEVELOPMENT feedback for a generated controller from its simulator rollouts (collect.py --kind gen).
Usage: dev_feedback.py TAG SETS OUT.json      (development sets only, e.g. dg1 V0,V1,V2,V3)
Partitions blocked/infeasible/no_reach segments by geometric cause at the trigger state (privileged xy; diagnosis only):
  unrecoverable        : target centre < 1 cm from the table edge or already moving off (escape within 2 steps)
  no_edge_safe_push    : no push direction within 80 deg of goal-ward whose push point (4.5 cm behind the cube) lies in the
                         reach box with margin 3 mm AND whose push does not move the cube toward a closer edge
  push_point_occluded  : edge-safe push points exist but every one has another cube within 5 cm
  geometrically_feasible : none of the above -> the controller declined a correction that the geometry admits
Push progress (reached segments): push steps, goal gain, gain per push step, cos(cube motion, goal direction).
Also lists up to 12 example trigger states per class (ee, cubes, goals, target, status, steps) for the generator."""
import json, os, sys
import numpy as np
V2 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = os.path.join(V2, "results/corrective")
TABLE, REACH = np.array([0.25, 0.30]), np.array([0.2675, 0.3175])
edge = lambda p: float(np.min(TABLE - np.abs(p)))
_u = lambda v: v / max(np.linalg.norm(v), 1e-9)


def _rot(v, a):
    c, s = np.cos(a), np.sin(a); return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def classify(cubes, goals, j, esc_soon):
    c, g = cubes[j], goals[j]
    if edge(c) < 0.01 or esc_soon:
        return "unrecoverable"
    u0 = _u(g - c); ok = []
    for a in np.deg2rad(np.arange(-80, 81, 5)):
        u = _rot(u0, a); p = c - 0.045 * u
        if np.any(np.abs(p) > REACH - 0.003):
            continue
        if edge(c + 0.03 * u) < min(edge(c), 0.05) - 1e-4:        # push would move it toward a closer edge
            continue
        ok.append(p)
    if not ok:
        return "no_edge_safe_push"
    if all(min(np.linalg.norm(p - cubes[k]) for k in range(len(cubes)) if k != j) < 0.05 for p in ok):
        return "push_point_occluded"
    return "geometrically_feasible"


def main(tag, sets, out):
    rows = []
    for s in sets:
        J = json.load(open(os.path.join(OUT, "%s_%s_teacheron_R1.json" % (tag, s)))); Z = np.load(os.path.join(OUT, "%s_%s_teacheron_R1.npz" % (tag, s)))
        st, gr, PH = Z["states"].astype(np.float64), Z["goal_rendered"].astype(np.float64), J["phases"]
        for sg in J["segments"]:
            e, j, t0, t1 = sg["set_ep"], sg["cube"], sg["t0"], sg["t1"]; cub = st[e, t0, 1:]
            esc_soon = any(edge(st[e, min(t, 100), 1 + j]) < 0 for t in range(t0, t0 + 3))
            cls = classify(cub, gr[e], j, esc_soon)
            tr = sg.get("t_reach"); reach = sg.get("status") == "solved" or (tr is not None and tr <= 12)
            ph = [PH[p] for p in Z["phase"][e, t0:t1] if p >= 0]
            gain = float(np.linalg.norm(st[e, t0, 1 + j] - gr[e, j]) - np.linalg.norm(st[e, t1, 1 + j] - gr[e, j]))
            mvv = st[e, t1, 1 + j] - st[e, t0, 1 + j]
            rows.append(dict(set=s, ep=int(e), t0=int(t0), status=sg.get("status"), geometry=cls, reach=bool(reach), steps=int(t1 - t0),
                             push_steps=sum("PUSH" in str(p).upper() for p in ph), goal_gain=gain, edge0=edge(cub[j]),
                             motion_cos=float(_u(mvv) @ _u(gr[e, j] - st[e, t0, 1 + j])) if np.linalg.norm(mvv) > 0.005 else None,
                             state=dict(ee=np.round(st[e, t0, 0], 4).tolist(), cubes=np.round(cub, 4).tolist(), goals=np.round(gr[e], 4).tolist(), target=int(j))))
    n = len(rows); cnt = lambda f: sum(1 for r in rows if f(r))
    declined = [r for r in rows if r["status"] in ("blocked", "infeasible", "no_reach")]
    part = {}
    for r in declined:
        part.setdefault(r["status"], {}).setdefault(r["geometry"], 0); part[r["status"]][r["geometry"]] += 1
    reached = [r for r in rows if r["reach"]]
    res = dict(tag=tag, sets=sets, n_triggers=n, status_counts={k: cnt(lambda r, k=k: r["status"] == k) for k in {r["status"] for r in rows}},
               reach12=cnt(lambda r: r["reach"]) / max(n, 1), declined_partition=part,
               declined_geometrically_feasible_frac=sum(r["geometry"] == "geometrically_feasible" for r in declined) / max(len(declined), 1),
               geometry_all_triggers={k: cnt(lambda r, k=k: r["geometry"] == k) for k in ("unrecoverable", "no_edge_safe_push", "push_point_occluded", "geometrically_feasible")},
               reached=dict(n=len(reached), push_steps_median=float(np.median([r["push_steps"] for r in reached])) if reached else None,
                            goal_gain_median=float(np.median([r["goal_gain"] for r in reached])) if reached else None,
                            gain_per_push_step_median=float(np.median([r["goal_gain"] / max(r["push_steps"], 1) for r in reached])) if reached else None,
                            motion_cos_median=float(np.median([r["motion_cos"] for r in reached if r["motion_cos"] is not None])) if reached else None),
               goal_gain_all_triggers_median=float(np.median([r["goal_gain"] for r in rows])) if rows else None,
               examples={k: [dict(r["state"], status=r["status"], steps=r["steps"])
                             for r in declined if r["geometry"] == k][:12] for k in ("geometrically_feasible", "push_point_occluded", "no_edge_safe_push")})
    json.dump(dict(res, segments=rows), open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(","), sys.argv[3])
