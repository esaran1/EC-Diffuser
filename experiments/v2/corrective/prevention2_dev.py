"""CPU development check for gates_prev2.json (before any rollout with trigger v2 / teacher v3m2). Development data only
(already-seen teacher-off logs: dxc_D0-7, hvo_H00-03, pvo_P00-07 corr3; pvm_P00-07 teacher-on v3m). Reports:
  - trigger v2 frequency (cooldown/segment semantics replayed on logged teacher-off states), expected stage-F events
  - consistency: at every v2 trigger the v3m2 teacher has a push direction and a plan (by construction; asserted) and
    its push point is inside the measured workspace; the old (4 cm) trigger states the old v3m declined -> v3m2 decisions
  - baseline irreversible-entry rate after v2 triggers in teacher-off logs (shared contact model), for PG2 power
  - actual reachability evidence from the earlier v3m teacher-on run: segments whose push point was reachable
    (not declined) -> reached PUSH / executed hand motion of teacher commands
-> results/prevention2_dev_cpu.json"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); V2 = os.path.dirname(HERE); OUT = os.path.join(V2, "results/corrective")
import contact_model as CM, teacher_v3m2  # noqa: E402
from prevention_trigger2 import prevention_trigger2  # noqa: E402
from prevention_trigger import prevention_trigger  # noqa: E402


def rec(st, gr, e, j, t):
    return CM.recoverable(st[e, t, 1 + j], gr[e, j], [st[e, t, 1 + k] for k in range(3) if k != j])


def scan(f):
    Z = np.load(f); st = Z["states"].astype(np.float64); gr = Z["goal_rendered"].astype(np.float64); T = st.shape[1] - 1
    ev = []
    for e in range(st.shape[0]):
        t = 0
        while t < T:
            j = prevention_trigger2(st[e, t, 0], st[e, t, 1:], gr[e])
            if j is None:
                t += 1; continue
            c = st[e, t, 1 + j]; oth = [st[e, t, 1 + k] for k in range(3) if k != j]
            u = teacher_v3m2.push_direction(c, gr[e, j], oth); assert u is not None
            P = c - CM.P_OFF * u
            R = [rec(st, gr, e, j, tt) for tt in range(t, T + 1)]
            fb = next((k for k, r in enumerate(R) if not r), None)
            irr = fb is not None and fb <= 20 and not any(R[fb:]) and np.linalg.norm(st[e, -1, 1 + j] - gr[e, j]) > 0.04
            ev.append(dict(e=e, t=t, j=j, push_x=float(P[0]), irr=bool(irr)))
            t += 17 + 5
    return ev, st.shape[0]


def old_states_v3m2(f):
    """old-trigger events in an old teacher-on (v3m) log: what does v3m2 decide at those states?"""
    J = json.load(open(f.replace(".npz", ".json"))); Z = np.load(f); st = Z["states"].astype(np.float64); gr = Z["goal_rendered"].astype(np.float64)
    out = []
    for sg in J["segments"]:
        e, j, t0 = sg["set_ep"], sg["cube"], sg["t0"]
        _, ph = teacher_v3m2.TeacherV3(j).act(st[e, t0, 0], st[e, t0, 1:], gr[e])
        out.append(dict(old_status=str(sg.get("status")), v3m2_phase=ph, v2_trigger_fires=prevention_trigger2(st[e, t0, 0], st[e, t0, 1:], gr[e]) is not None))
    return out


def main():
    res = {}
    for name, pat in (("corr3_D0-D7", "dxc_D*_teacheroff_R1.npz"), ("corr3_H00-H03", "hvo_H0*_teacheroff_R1.npz"), ("corr3_P00-P07", "pvo_P0*_teacheroff_R1.npz")):
        E = []; n = 0
        for f in sorted(glob.glob(os.path.join(OUT, pat))):
            ev, ne = scan(f); E += ev; n += ne
        px = [x["push_x"] for x in E]
        res[name] = dict(n_episodes=n, n_events=len(E), events_per_episode=round(len(E) / n, 3), expected_events_8_sets=round(len(E) / n * 768, 1),
                         irreversible_rate_teacher_off=round(float(np.mean([x["irr"] for x in E])), 4) if E else None,
                         push_point_x_min=round(min(px), 4) if px else None, push_point_inside_workspace=bool(all(p >= CM.X_MIN + 0.003 - 1e-9 for p in px)))
        print(name, res[name], flush=True)
    O = sum([old_states_v3m2(f) for f in sorted(glob.glob(os.path.join(OUT, "pvm_P0*_teacheron_R1.npz")))], [])
    tab = {}
    for x in O:
        k = "%s -> %s" % (x["old_status"], x["v3m2_phase"]); tab[k] = tab.get(k, 0) + 1
    res["old_trigger_states_pvm_P00-P07"] = dict(n=len(O), old_status_to_v3m2_first_phase=tab,
                                                 v3m2_declines=sum(x["v3m2_phase"] in ("INFEASIBLE", "BLOCKED") for x in O),
                                                 v2_trigger_fires_at_old_states=sum(x["v2_trigger_fires"] for x in O))
    # actual reachability evidence (earlier v3m run): not-declined segments
    st_c, ex = {}, []
    for f in sorted(glob.glob(os.path.join(OUT, "pvm_P0*_teacheron_R1.npz"))):
        J = json.load(open(f.replace(".npz", ".json"))); Z = np.load(f); st = Z["states"].astype(np.float64); A = Z["actions"]; M = Z["mode"]
        for sg in J["segments"]:
            s = str(sg.get("status")); st_c[s] = st_c.get(s, 0) + 1
            e, t0, t1 = sg["set_ep"], sg["t0"], sg.get("t1", sg["t0"])
            for t in range(t0, t1):
                if M[e, t] == 1:
                    cmd = 0.125 * np.clip(A[e, t, :2], -1, 1)
                    if np.linalg.norm(cmd) >= 0.005:
                        ex.append(float((st[e, t + 1, 0] - st[e, t, 0]) @ cmd / (cmd @ cmd)))
    nd = {k: v for k, v in st_c.items() if k not in ("infeasible", "blocked")}
    res["actual_reachability_old_v3m_run"] = dict(status_counts=st_c, not_declined=sum(nd.values()),
                                                  reached_push_frac_of_not_declined=round((st_c.get("pushed", 0) + st_c.get("solved", 0) + st_c.get("timeout", 0)) / max(sum(nd.values()), 1), 3),
                                                  no_reach_frac_of_not_declined=round(st_c.get("no_reach", 0) / max(sum(nd.values()), 1), 3),
                                                  teacher_cmd_exec_ratio_median=round(float(np.median(ex)), 3), teacher_cmd_nonexec_frac=round(float(np.mean(np.array(ex) < 0.3)), 3), n_cmds=len(ex))
    json.dump(res, open(os.path.join(V2, "results/prevention2_dev_cpu.json"), "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
