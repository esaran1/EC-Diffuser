"""Per-failure reconstruction from probed baseline units (ground-truth simulator states; CPU).
For every failing cube (final distance to RENDERED goal > 4 cm):
  escape  : cube leaves the table top (|x|>0.25 or |y|>0.30, or z below the table) -- the EE target is clamped
            to the table (+-0.2675, +-0.3175), so the arm cannot follow it.
  escape push = the step in which it crossed the edge, plus the push sequence (last 3 cube-moving steps) before it.
  For each escape push: command / executed EE displacement, EE peak speed, cube displacement & peak speed,
  cube distance to the edge before, push direction vs (cube->goal) and vs outward edge normal, overshoot
  (cube passes its goal along the push), pusher (EE within 6 cm at step start, else cube-cube / indirect).
Comparison set: near-edge outward pushes in SUCCESSFUL episodes (cube within 8 cm of the edge, moving outward
>= 1 cm) that did NOT escape -- same geometry, different outcome.
After the event: steps left, EE at its workspace limit, EE approach to the cube, cube goal-distance progress.
Usage: python failure_events.py [R list] -> results/failure_events_R{..}.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.dirname(HERE)
U = os.path.join(V2, "../submission/results/units_v3")
CK, SETS = "s42_400k", ("E0", "E1s", "E2s")
RS = [int(r) for r in (sys.argv[1] if len(sys.argv) > 1 else "1").split(",")]
HX, HY, ZTAB, TH = 0.25, 0.30, 1.025, 0.04
LIMX, LIMY = 0.2675, 0.3175


def edge_dist(p):                                   # planar distance to the table edge (negative = off)
    return np.minimum(HX - np.abs(p[..., 0]), HY - np.abs(p[..., 1]))


def outward(p):                                     # unit outward normal of the nearest edge
    n = np.zeros(p.shape[:-1] + (2,))
    ex, ey = HX - np.abs(p[..., 0]), HY - np.abs(p[..., 1])
    n[..., 0] = np.where(ex <= ey, np.sign(p[..., 0]), 0); n[..., 1] = np.where(ex > ey, np.sign(p[..., 1]), 0)
    return n


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


esc, near_ok, fails, post = [], [], [], []
for R in RS:
    for s in SETS:
        z = np.load(os.path.join(U, "%s_c3_b16_euler4_fp16_probe_R%d_%s.npz" % (CK, R, s)))
        a = np.clip(z["actions"], -1, 1); ent = z["ent_xyz"].astype(np.float64)
        ee0 = z["probe_ee_pos"][:, :, 0].astype(np.float64); cp0 = z["probe_cube_pos"][:, :, 0].astype(np.float64)
        ev = z["probe_ee_vel"].astype(np.float64); cv = z["probe_cube_vel"].astype(np.float64)
        gr = z["goal_rendered"].astype(np.float64); succ = z["success"].astype(bool)
        E, T, n = a.shape[0], a.shape[1], ent.shape[2] - 1
        cmd = 0.125 * np.linalg.norm(a[..., :2], axis=-1)
        c1 = ent[:, :, 1:]                                                   # cube after step t
        mv = (c1 - cp0)[..., :2]; disp = np.linalg.norm(mv, axis=-1)          # [E,T,n]
        eemv = (ent[:, :, 0] - ee0)[..., :2]; exe = np.linalg.norm(eemv, axis=-1)
        eepk = np.linalg.norm(ev[..., :2], axis=-1).max(2); cpk = np.linalg.norm(cv[..., :2], axis=-1).max(2)
        dee = np.linalg.norm((cp0 - ee0[:, :, None])[..., :2], axis=-1)
        fd = np.linalg.norm(c1[:, -1, :, :2] - gr, axis=-1)
        for e in range(E):
            for t in range(T):                                              # near-edge outward pushes in successes
                for j in range(n):
                    if succ[e] and edge_dist(cp0[e, t, j, :2]) < 0.08 and disp[e, t, j] >= 0.01 and \
                            mv[e, t, j] @ outward(cp0[e, t, j, :2]) > 0.5 * disp[e, t, j] and edge_dist(c1[e, t, j, :2]) > 0:
                        near_ok.append(dict(cmd=cmd[e, t], exe=exe[e, t], ee_peak_v=eepk[e, t], disp=disp[e, t, j], cube_peak_v=cpk[e, t, j],
                                            edge_d0=edge_dist(cp0[e, t, j, :2]), t=t))
            if succ[e]:
                continue
            for j in np.where(fd[e] > TH)[0]:
                ed = edge_dist(c1[e, :, j, :2]); off = (ed < 0) | (c1[e, :, j, 2] < ZTAB - 0.02)
                rec = dict(R=R, set=s, ep=int(e), cube=int(j), final_d=float(fd[e, j]), escaped=bool(off.any()),
                           fell=bool((c1[e, :, j, 2] < ZTAB - 0.05).any()))
                if off.any():
                    t0 = int(np.argmax(off)); rec["t_escape"] = t0
                    g = gr[e, j]; p0 = cp0[e, t0, j, :2]; m = mv[e, t0, j]
                    rec.update(cmd=float(cmd[e, t0]), exe=float(exe[e, t0]), ee_peak_v=float(eepk[e, t0]), disp=float(disp[e, t0, j]),
                               cube_peak_v=float(cpk[e, t0, j]), edge_d0=float(edge_dist(p0)), ee_cube_d0=float(dee[e, t0, j]),
                               pusher="ee" if dee[e, t0, j] < 0.06 else "indirect",
                               cos_push_goal=float(unit(m) @ unit(g - p0)), cos_push_out=float(unit(m) @ outward(p0)),
                               goal_d0=float(np.linalg.norm(p0 - g)), goal_edge_d=float(edge_dist(g)),
                               overshoot=bool((g - p0) @ m > 0 and (g - c1[e, t0, j, :2]) @ m < 0),
                               cmd_prev3=[float(x) for x in cmd[e, max(0, t0 - 3):t0]],
                               cos_prev_push_goal=[float(unit(mv[e, k, j]) @ unit(g - cp0[e, k, j, :2])) for k in range(max(0, t0 - 3), t0) if disp[e, k, j] > 0.005])
                    # after the escape
                    pin = (np.abs(ent[e, t0 + 1:, 0, 0]) > LIMX - 0.01) | (np.abs(ent[e, t0 + 1:, 0, 1]) > LIMY - 0.01)
                    post.append(dict(steps_left=T - t0 - 1, frac_ee_at_limit=float(pin.mean()) if len(pin) else None,
                                     ee_min_dist_to_cube_after=float(np.linalg.norm(ent[e, t0 + 1:, 0, :2] - c1[e, t0 + 1:, j, :2], axis=-1).min()) if t0 + 1 < T else None,
                                     cmd_mean_after=float(cmd[e, t0 + 1:].mean()) if t0 + 1 < T else None,
                                     other_cubes_ok=int((fd[e] <= TH).sum())))
                    esc.append(rec)
                else:
                    d = np.linalg.norm(c1[e, :, j, :2] - gr[e, j], axis=-1)
                    rec.update(min_d=float(d.min()), d_last30_change=float(d[-30] - d[-1]), last_move_t=int(np.where(disp[e, :, j] > 0.005)[0].max()) if (disp[e, :, j] > 0.005).any() else -1,
                               edge_d_end=float(ed[-1]))
                fails.append(rec)


def q(v, p=(.1, .5, .9)):
    v = [x for x in v if x is not None]
    return [round(float(x), 4) for x in np.quantile(v, p)] if v else None


NO = {k: [r[k] for r in near_ok] for k in near_ok[0]} if near_ok else {}
res = dict(Rs=RS, sets=SETS, n_fail_episodes=len({(r["R"], r["set"], r["ep"]) for r in fails}), n_failing_cubes=len(fails),
           frac_failing_cubes_escaped=float(np.mean([r["escaped"] for r in fails])),
           frac_failing_cubes_fell_off=float(np.mean([r["fell"] for r in fails])),
           frac_fail_episodes_with_escape=float(np.mean([any(r["escaped"] for r in fails if (r["R"], r["set"], r["ep"]) == k)
                                                         for k in {(r["R"], r["set"], r["ep"]) for r in fails}])),
           escape=dict(n=len(esc), t_escape=q([r["t_escape"] for r in esc], (.25, .5, .75)),
                       pusher_ee_frac=float(np.mean([r["pusher"] == "ee" for r in esc])),
                       overshoot_frac=float(np.mean([r["overshoot"] for r in esc])),
                       **{k: q([r[k] for r in esc]) for k in ("cmd", "exe", "ee_peak_v", "disp", "cube_peak_v", "edge_d0", "ee_cube_d0",
                                                              "cos_push_goal", "cos_push_out", "goal_d0", "goal_edge_d")},
                       cmd_prev3_mean=q([np.mean(r["cmd_prev3"]) for r in esc if r["cmd_prev3"]]),
                       prev_pushes_toward_goal_frac=float(np.mean([c > 0.7 for r in esc for c in r["cos_prev_push_goal"]])) if any(r["cos_prev_push_goal"] for r in esc) else None),
           near_edge_outward_pushes_in_successes=dict(n=len(near_ok), **{k: q(v) for k, v in NO.items()}),
           after_escape=dict(n=len(post), **{k: q([p[k] for p in post]) for k in post[0]}) if post else None,
           non_escape_failures=[{k: r[k] for k in r} for r in fails if not r["escaped"]],
           escape_events=esc)
out = os.path.join(V2, "results/failure_events_R%s.json" % "".join(map(str, RS)))
json.dump(res, open(out, "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if k not in ("escape_events", "non_escape_failures")}, indent=1, default=float))
print("non-escape failures:", len(res["non_escape_failures"]))
for r in res["non_escape_failures"]:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
