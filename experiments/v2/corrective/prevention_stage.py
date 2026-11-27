"""Prevention stage F scorer (gates_prev.json). CPU; fresh sets P00-P07:
  pvo  corr3 student, teacher OFF, prevention trigger observed (17-step observe + 5 cooldown)
  pvm  corr3 student + teacher v3m (measured workspace + recoverability guard), prevention trigger
All triggered segments stay in every denominator. Unpaired comparisons (physics not reproducible across runs).
  irreversible   target becomes unrecoverable within 20 steps of the trigger AND stays unrecoverable (and unsolved) to
                 the episode end (prevention_feasibility.contact, measured workspace X_MIN = -0.17)
  progress17     target goal-distance decrease over the 17 steps after the trigger
  kept           build_buffer_short filter + verify_segments + target recoverable at segment end
Usage: prevention_stage.py -> results/prevention_stage.json; exit 0 = teacher passes, 2 = stop"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); V2 = os.path.dirname(HERE)
from prevention_feasibility import contact  # noqa: E402
from verify_segments import verify  # noqa: E402
import build_buffer_short as B  # noqa: E402
OUT = os.path.join(V2, "results/corrective"); SETS = ["P%02d" % i for i in range(8)]; XMIN = -0.17; SPAN = 17
G = json.load(open(os.path.join(HERE, "gates_prev.json")))["stage_F_gates"]


def rec(st, gr, e, j, t):
    return contact(st[e, t, 1 + j], gr[e, j], [st[e, t, 1 + k] for k in range(3) if k != j], XMIN)[0]


def verify_prev(st, gr, j, t0, t1):
    v = verify(st, gr, j, t0, t1)
    ok = v["verified"] and contact(st[t1, 1 + j], gr[j], [st[t1, 1 + k] for k in range(3) if k != j], XMIN)[0]
    return dict(v, verified=bool(ok))


def boot(a, b, n=4000, seed=9):
    rng = np.random.RandomState(seed); a, b = np.asarray(a, float), np.asarray(b, float)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return [round(float(np.quantile(d, .05)), 4), round(float(np.quantile(d, .95)), 4)]


def arm(tag, on):
    rows, eps, st_counts, kept_w, ep_unrec, ep_succ = [], 0, {}, 0, [], []
    for s in SETS:
        J = json.load(open(os.path.join(OUT, "%s_%s_teacher%s_R1.json" % (tag, s, "on" if on else "off"))))
        Zf = np.load(os.path.join(OUT, "%s_%s_teacher%s_R1.npz" % (tag, s, "on" if on else "off")))
        st, gr, mode = Zf["states"].astype(np.float64), Zf["goal_rendered"].astype(np.float64), Zf["mode"]
        assert J["trigger"] == "prevent" and J["status"] == "VALID"
        T = st.shape[1] - 1; eps += st.shape[0]; ep_succ += list(Zf["success"])
        for e in range(st.shape[0]):
            fin = st[e, -1, 1:]
            ep_unrec.append(any(np.linalg.norm(fin[j] - gr[e, j]) > 0.04 and np.all(np.abs(fin[j]) <= [0.25, 0.30]) and not rec(st, gr, e, j, T) for j in range(3)))
        kept = {(k["ep"], k["t0"]): k["n_teacher"] for k in (B.select(tag, [s], verify_prev)[0] if on else [])}
        for sg in J["segments"]:
            e, j, t0 = sg["set_ep"], sg["cube"], sg["t0"]; t1 = sg.get("t1", t0)
            R = [rec(st, gr, e, j, t) for t in range(t0, T + 1)]
            first_bad = next((k for k, r in enumerate(R) if not r), None)
            irr = first_bad is not None and first_bad <= 20 and not any(R[first_bad:]) and np.linalg.norm(st[e, -1, 1 + j] - gr[e, j]) > 0.04
            te = min(t0 + SPAN, T); prog = float(np.linalg.norm(st[e, t0, 1 + j] - gr[e, j]) - np.linalg.norm(st[e, te, 1 + j] - gr[e, j]))
            r = dict(irreversible=bool(irr), progress17=prog, offtable17=bool(np.any(np.abs(st[e, te, 1 + j]) > [0.25, 0.30])))
            if on:
                v = verify(st[e], gr[e], j, t0, t1) if t1 > t0 else dict(escape=False, harm=False, contact=False, productive=False)
                r.update(kept=(e, t0) in kept, escape=bool(v["escape"]), harm=bool(v["harm"]), contact=bool(v["contact"]), productive=bool(v["productive"]),
                         n_teacher=int((mode[e, t0:t1] == 1).sum()), status=str(sg.get("status")))
                st_counts[r["status"]] = st_counts.get(r["status"], 0) + 1
            rows.append(r)
        kept_w += sum(kept.values())
    f = lambda k: round(float(np.mean([x[k] for x in rows])), 4) if rows else None
    out = dict(n_episodes=eps, n_events=len(rows), irreversible_rate=f("irreversible"), progress17_mean_m=f("progress17"), offtable17=f("offtable17"),
               episodes_ending_with_unrecoverable_cube=round(float(np.mean(ep_unrec)), 4), hybrid_or_policy_success_REPORTED_ONLY=round(float(np.mean(ep_succ)), 4))
    if on:
        out.update(status_counts=st_counts, kept_frac=f("kept"), escape_frac=f("escape"), harm_frac=f("harm"), contact_frac=f("contact"),
                   productive_frac=f("productive"), teacher_steps_median=float(np.median([x["n_teacher"] for x in rows])) if rows else None,
                   kept_teacher_windows=int(kept_w), kept_windows_per_set=round(kept_w / len(SETS), 1))
    return out, rows


def main():
    off, ro = arm("pvo", False); on, rn = arm("pvm", True)
    dirr = boot([r["irreversible"] for r in rn], [r["irreversible"] for r in ro]); dprog = boot([r["progress17"] for r in rn], [r["progress17"] for r in ro])
    cmp = dict(irreversible_on_minus_off=round(on["irreversible_rate"] - off["irreversible_rate"], 4), irreversible_ci90=dirr,
               progress17_on_minus_off_m=round(on["progress17_mean_m"] - off["progress17_mean_m"], 4), progress17_ci90=dprog)
    g = dict(PG1_events=off["n_events"] >= G["PG1_min_events"] and on["n_events"] >= G["PG1_min_events"],
             PG2_prevents=on["irreversible_rate"] <= G["PG2_max_ratio"] * off["irreversible_rate"] and dirr[1] < 0,
             PG3_not_freezing=cmp["progress17_on_minus_off_m"] >= G["PG3_progress_diff_min_m"] and dprog[0] > G["PG3_progress_ci_lower_min_m"] and on["kept_frac"] >= G["PG3_kept_frac_min"],
             PG4_safety=on["escape_frac"] <= G["PG4_escape_max"] and on["harm_frac"] <= G["PG4_harm_max"],
             PG5_yield=on["kept_windows_per_set"] >= G["PG5_kept_windows_per_set_min"])
    res = dict(teacher_off=off, teacher_on_v3m=on, comparison=cmp, gates=g, PASS=all(g.values()))
    json.dump(res, open(os.path.join(V2, "results/prevention_stage.json"), "w"), indent=1); print(json.dumps(res, indent=1))
    sys.exit(0 if res["PASS"] else 2)


if __name__ == "__main__":
    main()
