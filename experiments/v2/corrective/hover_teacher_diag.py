"""Why do the existing teachers fail to reach productive contact at hover states? (development diagnosis on the stage-F
DEV data H00-H03: hvg = gen r1, hvv = v3; CPU, privileged geometry, no rollouts). Teacher-independent geometry per
triggered segment (state at t0):
  * candidate push directions v = goal direction rotated by 0, +-10 .. +-60 deg; contact (pre-push) point P = c - v*D_PRE;
    a direction is FEASIBLE iff P is inside the EE reach box (3 mm margin), P keeps >= OTHER_THR from every other cube,
    and a 3 cm cube sweep along v stays >= 1.5 cm inside the table
  * shortest collision-free EE path to each feasible P on a 5 mm grid (8-connected A*): EE stays inside the reach box,
    >= TARGET_THR from the target centre and >= OTHER_THR / SOLVED_THR from other unsolved / solved cubes (the most
    permissive clearances either teacher uses -> a LOWER bound on the path)
  * steps needed = path / v_max, v_max = 90th percentile executed EE displacement per teacher step (measured)
Per failed segment, category (first that applies):
  infeasible      no feasible direction at all (contact location physically unavailable)
  budget          feasible, but even the shortest path needs > REACH_BUDGET steps (12 = gen r1 reach budget; also vs 17)
  obstructed      feasible within budget only via a path >= 1.5x the straight line because of another cube
  planner         feasible within budget and not obstructed, teacher still failed (declined / blocked / no_reach /
                  disengaged) -> weakness of the planner, not of the physics
Also: teacher steps spent moving AWAY from the best contact point (disengaging), steps to arrival, best-direction angle.
-> results/hover_teacher_diag.json"""
import heapq, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE); OUT = os.path.join(V2, "results/corrective")
sys.path.insert(0, HERE)
from verify_segments import verify  # noqa: E402
SETS = ["H%02d" % i for i in range(4)]
REACH = np.array([0.2675, 0.3175]); TABLE = np.array([0.25, 0.30]); RES = 0.005
D_PRE, TARGET_THR, OTHER_THR, SOLVED_THR, SOLVED = 0.040, 0.039, 0.046, 0.055, 0.04
ANG = [0, 10, -10, 20, -20, 30, -30, 40, -40, 50, -50, 60, -60]; REACH_BUDGET, TOTAL = 12, 17
_u = lambda v: v / max(np.linalg.norm(v), 1e-9)
GX = np.arange(-REACH[0] + 0.003, REACH[0] - 0.003 + 1e-9, RES); GY = np.arange(-REACH[1] + 0.003, REACH[1] - 0.003 + 1e-9, RES)
XX, YY = np.meshgrid(GX, GY, indexing="ij"); PTS = np.stack([XX, YY], -1)


def rot(v, d):
    a = math.radians(d); c, s = math.cos(a), math.sin(a); return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def free_mask(cubes, goals, j):
    m = np.linalg.norm(PTS - cubes[j], axis=-1) >= TARGET_THR
    for k in range(len(cubes)):
        if k != j:
            thr = SOLVED_THR if np.linalg.norm(cubes[k] - goals[k]) <= SOLVED else OTHER_THR
            m &= np.linalg.norm(PTS - cubes[k], axis=-1) >= thr
    return m


def idx(p):
    return int(np.clip(round((p[0] - GX[0]) / RES), 0, len(GX) - 1)), int(np.clip(round((p[1] - GY[0]) / RES), 0, len(GY) - 1))


def astar(free, s, goals_idx):
    """multi-goal A* from s; returns dict goal -> path length (m)"""
    if not goals_idx:
        return {}
    gset = set(goals_idx); gl = np.array(goals_idx)
    h = lambda q: RES * float(np.min(np.hypot(gl[:, 0] - q[0], gl[:, 1] - q[1])))
    dist = {s: 0.0}; pq = [(h(s), 0.0, s)]; found = {}
    nb = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]
    while pq and len(found) < len(gset):
        _, d, q = heapq.heappop(pq)
        if d > dist.get(q, 1e9) + 1e-12:
            continue
        if q in gset and q not in found:
            found[q] = d
        for dx, dy, w in nb:
            r = (q[0] + dx, q[1] + dy)
            if 0 <= r[0] < free.shape[0] and 0 <= r[1] < free.shape[1] and free[r]:
                nd = d + w * RES
                if nd < dist.get(r, 1e9):
                    dist[r] = nd; heapq.heappush(pq, (nd + h(r), nd, r))
    return found


def geometry(ee, cubes, goals, j, vmax):
    c, g = cubes[j], goals[j]; u = _u(g - c); free = free_mask(cubes, goals, j); feas = []
    for a in ANG:
        v = rot(u, a); P = c - v * D_PRE
        if np.any(np.abs(P) > REACH - 0.003):
            continue
        if any(np.linalg.norm(P - cubes[k]) < OTHER_THR for k in range(len(cubes)) if k != j):
            continue
        if np.any(np.abs(c + v * 0.03) > TABLE - 0.015):
            continue
        feas.append((a, P))
    res = dict(n_feasible_dirs=len(feas), edge=float(np.min(TABLE - np.abs(c))))
    if not feas:
        return dict(res, feasible=False)
    s = idx(ee)
    fr = free.copy(); fr[s] = True                     # the hand may start inside a clearance zone (hovering beside the cube)
    gi = [idx(P) for _, P in feas]
    for q in gi:
        fr[q] = True
    L = astar(fr, s, gi)
    best = None
    for (a, P), q in zip(feas, gi):
        if q in L and (best is None or L[q] < best[1]):
            best = (a, L[q], P)
    if best is None:
        return dict(res, feasible=True, reachable=False)
    straight = float(np.linalg.norm(best[2] - ee))
    blocked_by_other = False
    if best[1] > 1.5 * straight + 0.01:      # detour: is it the target or another cube that forces it?
        fr2 = np.linalg.norm(PTS - c, axis=-1) >= TARGET_THR; fr2[s] = True; fr2[idx(best[2])] = True
        L2 = astar(fr2, s, [idx(best[2])]).get(idx(best[2]))
        blocked_by_other = L2 is not None and best[1] > 1.2 * L2 + 0.01
    return dict(res, feasible=True, reachable=True, best_angle=best[0], path_m=round(best[1], 4), straight_m=round(straight, 4),
                steps_needed=int(math.ceil(best[1] / vmax)), obstructed=bool(blocked_by_other), P=best[2].tolist())


def load(tag):
    out = []
    for s in SETS:
        J = json.load(open(os.path.join(OUT, "%s_%s_teacheron_R1.json" % (tag, s)))); Zf = np.load(os.path.join(OUT, "%s_%s_teacheron_R1.npz" % (tag, s)))
        out.append((s, J, {k: Zf[k] for k in ("states", "goal_rendered", "mode", "phase")}))
    return out


def speed(data):
    d = []
    for _, _, Z in data:
        st = Z["states"]; m = Z["mode"]
        for e in range(st.shape[0]):
            for t in np.where(m[e] == 1)[0]:
                d.append(np.linalg.norm(st[e, t + 1, 0] - st[e, t, 0]))
    return float(np.quantile(d, 0.9)), float(np.median(d))


def main():
    res = {}
    for tag, name in (("hvg", "gen_r1"), ("hvv", "v3")):
        data = load(tag); vmax, vmed = speed(data); rows = []
        for s, J, Z in data:
            st, gr = Z["states"].astype(np.float64), Z["goal_rendered"].astype(np.float64)
            for sg in J["segments"]:
                e, j, t0 = sg["set_ep"], sg["cube"], sg["t0"]; t1 = sg.get("t1", t0)
                ee, cubes = st[e, t0, 0], st[e, t0, 1:]
                geo = geometry(ee, cubes, gr[e], j, vmax)
                v = verify(st[e], gr[e], j, t0, t1) if t1 > t0 else dict(verified=False, contact=False, first_contact=None)
                n_t = int((Z["mode"][e, t0:t1] == 1).sum()); away = 0; arrive = None
                if geo.get("reachable"):
                    P = np.array(geo["P"])
                    for t in range(t0, t0 + n_t):
                        if np.linalg.norm(st[e, t + 1, 0] - P) > np.linalg.norm(st[e, t, 0] - P) + 0.002:
                            away += 1
                        if arrive is None and np.linalg.norm(st[e, t + 1, 0] - P) < 0.018:
                            arrive = t + 1 - t0
                r = dict(status=str(sg.get("status")), verified=bool(v["verified"]), contact=bool(v["contact"]), n_teacher=n_t,
                         steps_away_from_best_P=away, arrived_best_P_step=arrive, **{k: geo[k] for k in geo if k != "P"})
                if r["verified"]:
                    r["category"] = "verified"
                elif not geo["feasible"] or not geo.get("reachable", False):
                    r["category"] = "infeasible"
                elif geo["steps_needed"] > REACH_BUDGET:
                    r["category"] = "budget"
                elif geo["obstructed"]:
                    r["category"] = "obstructed"
                else:
                    r["category"] = "planner"
                rows.append(r)
        cat = {}
        for r in rows:
            cat.setdefault(r["category"], {}).setdefault(r["status"], 0); cat[r["category"]][r["status"]] += 1
        fe = [r for r in rows if r.get("reachable")]
        f = lambda xs: round(float(np.median(xs)), 3) if len(xs) else None
        res[name] = dict(n_segments=len(rows), ee_step_m_p90=round(vmax, 4), ee_step_m_median=round(vmed, 4),
                         categories={k: sum(v.values()) for k, v in cat.items()}, categories_by_status=cat,
                         frac_physically_feasible=round(len(fe) / len(rows), 3),
                         frac_feasible_within_12=round(sum(r["steps_needed"] <= REACH_BUDGET for r in fe) / len(rows), 3),
                         frac_feasible_within_17=round(sum(r["steps_needed"] <= TOTAL for r in fe) / len(rows), 3),
                         steps_needed_quantiles=np.quantile([r["steps_needed"] for r in fe], [.1, .5, .9]).tolist() if fe else None,
                         path_m_median=f([r["path_m"] for r in fe]), best_angle_abs_median=f([abs(r["best_angle"]) for r in fe]),
                         frac_best_dir_rotated_ge_30=round(float(np.mean([abs(r["best_angle"]) >= 30 for r in fe])), 3) if fe else None,
                         planner_failures_steps_away_median=f([r["steps_away_from_best_P"] for r in rows if r["category"] == "planner"]),
                         planner_failures_teacher_steps_median=f([r["n_teacher"] for r in rows if r["category"] == "planner"]),
                         edge_m_median=f([r["edge"] for r in rows]))
        res[name + "_rows"] = rows
    json.dump(res, open(os.path.join(V2, "results/hover_teacher_diag.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("_rows")}, indent=1))


if __name__ == "__main__":
    main()
