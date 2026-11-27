"""Prevention feasibility (CPU, existing teacher-off state logs; privileged geometry for analysis only).
Question: can a different action, taken while the cube is still recoverable, prevent the later unrecoverable failure?

Measured workspace (results/hover_teacher_diag.json -> measured_workspace): the EE cannot push from x < X_MIN at table
height (toward-base commands execute ~0% beyond -0.19, 20% at [-0.19,-0.17)). X_MIN = -0.17 (main), -0.19 (optimistic).
RECOVERABLE(cube j at step t): solved, OR some push direction v within +-60 deg of the goal direction has its contact
point P = c - 0.04 v inside the measured workspace (x >= X_MIN, |x|,|y| inside the reach box), >= 4.6 cm from other
cubes, and a 3 cm sweep along v stays >= 1.5 cm inside the table. (Not 'near the edge' -- many near-edge states are
recoverable; a cube whose goal lies toward the base is always recoverable from the +x side.)
For every FAILED episode whose final unsolved on-table cube j is unrecoverable:
  t_star     first step of the final unrecoverable stretch (irreversible entry)
  ever_rec   the cube was recoverable at some earlier step (prevention window exists)
  entry pushes: steps in [t_star-10, t_star] where cube j moved > 3 mm; who pushed (EE within 6 cm), push direction
             relative to the goal direction (goal-directed overshoot vs wrong-way), cube moved toward the base (dx < 0)
  t_pre      last recoverable step before t_star; at t_pre:
             direct_contact_reachable   the straight-behind (0 deg) contact is reachable
             alt_contact_reachable      only a rotated (10-60 deg) contact is reachable (hand target vs configuration)
             completable                the straight goal-directed cube path c(t_pre) -> g stays recoverable at every
                                        1 cm, keeps >= 4.5 cm from other cubes, and needs <= remaining steps
                                        (path / 3 cm per push step + 3 transit steps)
             goal_in_strip              the goal itself is unrecoverable-side (x < X_MIN + 0.04): target must end near the strip
-> results/prevention_feasibility.json"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE); OUT = os.path.join(V2, "results/corrective")
REACH = np.array([0.2675, 0.3175]); TABLE = np.array([0.25, 0.30]); D_PRE, OTHER, SOLVED = 0.04, 0.046, 0.04
ANG = [0, 10, -10, 20, -20, 30, -30, 40, -40, 50, -50, 60, -60]
_u = lambda v: v / max(np.linalg.norm(v), 1e-9)


def rot(v, d):
    a = math.radians(d); c, s = math.cos(a), math.sin(a); return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def contact(c, g, others, xmin):
    """-> (recoverable, direct_ok)"""
    if np.linalg.norm(c - g) <= SOLVED:
        return True, True
    u = _u(g - c); ok = []
    for a in ANG:
        v = rot(u, a); P = c - v * D_PRE
        good = P[0] >= xmin and np.all(np.abs(P) <= REACH - 0.003) and all(np.linalg.norm(P - o) >= OTHER for o in others) \
            and np.all(np.abs(c + v * 0.03) <= TABLE - 0.015)
        ok.append(good)
    return any(ok), ok[0]


def completable(c, g, others, xmin, steps_left):
    d = np.linalg.norm(g - c)
    if d <= SOLVED:
        return True
    for s in np.arange(0.0, d - SOLVED + 1e-9, 0.01):
        p = c + _u(g - c) * s
        if not contact(p, g, others, xmin)[0] or any(np.linalg.norm(p - o) < 0.045 for o in others):
            return False
    return math.ceil((d - SOLVED) / 0.03) + 3 <= steps_left


def analyse(files, xmin):
    n_ep = n_fail = 0; rows = []
    for f in files:
        Z = np.load(f); st = Z["states"].astype(np.float64); gr = Z["goal_rendered"].astype(np.float64); succ = Z["success"]; T = st.shape[1] - 1
        for e in range(st.shape[0]):
            n_ep += 1
            if succ[e]:
                continue
            n_fail += 1
            fin = st[e, -1, 1:]
            for j in range(3):
                if np.linalg.norm(fin[j] - gr[e, j]) <= SOLVED or np.any(np.abs(fin[j]) > TABLE):
                    continue
                others = lambda t: [st[e, t, 1 + k] for k in range(3) if k != j]
                rec = [contact(st[e, t, 1 + j], gr[e, j], others(t), xmin) for t in range(T + 1)]
                if rec[-1][0]:
                    continue                                    # final cube still recoverable: not this failure mode
                t_star = T
                while t_star > 0 and not rec[t_star - 1][0]:
                    t_star -= 1
                ever = any(r[0] for r in rec[:t_star])
                r = dict(file=os.path.basename(f), ep=e, cube=j, t_star=t_star, ever_recoverable=ever,
                         goal_x=round(float(gr[e, j, 0]), 4), goal_in_strip=bool(gr[e, j, 0] < xmin + D_PRE),
                         cube_x_end=round(float(fin[j, 0]), 4))
                if ever:
                    t_pre = t_star - 1; c = st[e, t_pre, 1 + j]
                    r.update(t_pre=t_pre, direct_contact_reachable=bool(rec[t_pre][1]), alt_contact_only=bool(rec[t_pre][0] and not rec[t_pre][1]),
                             completable=bool(completable(c, gr[e, j], others(t_pre), xmin, T - t_pre)),
                             cube_x_pre=round(float(c[0]), 4), ee_minus_cube_pre=np.round(st[e, t_pre, 0] - c, 4).tolist())
                    pushes = []
                    for t in range(max(0, t_star - 10), min(t_star + 1, T)):
                        mv = st[e, t + 1, 1 + j] - st[e, t, 1 + j]
                        if np.linalg.norm(mv) > 0.003:
                            ee_close = np.linalg.norm(st[e, t, 0] - st[e, t, 1 + j]) < 0.06
                            pushes.append(dict(t=t, by_ee=bool(ee_close), toward_base=bool(mv[0] < 0),
                                               cos_goal=round(float(_u(mv) @ _u(gr[e, j] - st[e, t, 1 + j])), 3),
                                               goal_dist_drop=round(float(np.linalg.norm(st[e, t, 1 + j] - gr[e, j]) - np.linalg.norm(st[e, t + 1, 1 + j] - gr[e, j])), 4)))
                    r["entry_pushes"] = pushes
                    r["entry_by_ee_toward_base"] = any(p["by_ee"] and p["toward_base"] for p in pushes)
                    r["entry_goal_directed_overshoot"] = any(p["by_ee"] and p["cos_goal"] > 0.5 for p in pushes)
                    r["entry_wrong_way"] = any(p["by_ee"] and p["cos_goal"] < 0 for p in pushes)
                rows.append(r)
    E = [r for r in rows if r["ever_recoverable"]]; m = lambda k, L=E: round(float(np.mean([x[k] for x in L])), 3) if L else None
    return dict(n_episodes=n_ep, n_failed=n_fail, n_unrecoverable_failure_cubes=len(rows),
                episodes_with_unrecoverable_failure=len({(r["file"], r["ep"]) for r in rows}),
                frac_failed_episodes_with_unrecoverable_cube=round(len({(r["file"], r["ep"]) for r in rows}) / max(n_fail, 1), 3),
                frac_ever_recoverable=round(len(E) / max(len(rows), 1), 3), goal_in_strip_frac=round(float(np.mean([r["goal_in_strip"] for r in rows])), 3) if rows else None,
                among_ever_recoverable=dict(n=len(E), direct_contact_reachable_at_t_pre=m("direct_contact_reachable"), alt_contact_only_at_t_pre=m("alt_contact_only"),
                                            completable_from_t_pre=m("completable"), entry_by_ee_toward_base=m("entry_by_ee_toward_base"),
                                            entry_goal_directed_overshoot=m("entry_goal_directed_overshoot"), entry_wrong_way=m("entry_wrong_way"),
                                            t_star_quantiles=np.quantile([r["t_star"] for r in E], [.1, .5, .9]).tolist() if E else None,
                                            cube_x_pre_median=float(np.median([r["cube_x_pre"] for r in E])) if E else None),
                preventable_frac_of_unrecoverable=round(sum(r["ever_recoverable"] and r.get("completable", False) for r in rows) / max(len(rows), 1), 3),
                rows=rows)


def main():
    import glob
    S = {"corr3_D0-D7": sorted(glob.glob(os.path.join(OUT, "dxc_D*_teacheroff_R1.npz"))),
         "ctl10k_D0-D7": sorted(glob.glob(os.path.join(OUT, "dxk_D*_teacheroff_R1.npz"))),
         "corr3_H00-H03": sorted(glob.glob(os.path.join(OUT, "hvo_H0*_teacheroff_R1.npz")))}
    res = {}
    for xmin in (-0.17, -0.19):
        for k, f in S.items():
            a = analyse(f, xmin); res["%s@%.2f" % (k, xmin)] = a
            print(k, xmin, json.dumps({kk: v for kk, v in a.items() if kk != "rows"}))
    json.dump(res, open(os.path.join(V2, "results/prevention_feasibility.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
