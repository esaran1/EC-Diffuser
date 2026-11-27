"""Prevention v2 scorer (gates_prev2.json). CPU. Shared contact model (contact_model.py) for every recoverability test.
  dev   pdm2 on PD00-PD03 (teacher v3m2 on): DV1 declined <= 0.25, DV2 reached push >= 0.60, DV3 escape/harm <= 0.03
  F     pvo2 (teacher off) vs pvm2 (teacher v3m2) on PF00-PF15: PG1-PG5 unchanged from gates_prev.json
All triggered segments stay in every denominator. Unpaired comparisons (physics not reproducible across runs).
Usage: prevention_stage2.py dev|F -> results/prevention2_<mode>.json; exit 0 = pass, 2 = stop"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); V2 = os.path.dirname(HERE)
import contact_model as CM  # noqa: E402
from verify_segments import verify  # noqa: E402
import build_buffer_short as B  # noqa: E402
OUT = os.path.join(V2, "results/corrective"); SPAN = 17
PR = json.load(open(os.path.join(HERE, "gates_prev2.json"))); G = PR["stage_F_gates_UNCHANGED_from_gates_prev.json"]; DV = PR["dev_rollout_D"]["criteria"]


def rec(st, gr, e, j, t):
    return CM.recoverable(st[e, t, 1 + j], gr[e, j], [st[e, t, 1 + k] for k in range(3) if k != j])


def verify_prev2(st, gr, j, t0, t1):
    v = verify(st, gr, j, t0, t1)
    ok = v["verified"] and CM.recoverable(st[t1, 1 + j], gr[j], [st[t1, 1 + k] for k in range(3) if k != j])
    return dict(v, verified=bool(ok))


def boot(a, b, n=4000, seed=9):
    rng = np.random.RandomState(seed); a, b = np.asarray(a, float), np.asarray(b, float)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return [round(float(np.quantile(d, .05)), 4), round(float(np.quantile(d, .95)), 4)]


def arm(tag, on, sets):
    rows, eps, st_counts, kept_w, ep_unrec, ep_succ, ex = [], 0, {}, 0, [], [], []
    for s in sets:
        J = json.load(open(os.path.join(OUT, "%s_%s_teacher%s_R1.json" % (tag, s, "on" if on else "off"))))
        Zf = np.load(os.path.join(OUT, "%s_%s_teacher%s_R1.npz" % (tag, s, "on" if on else "off")))
        st, gr, mode, A = Zf["states"].astype(np.float64), Zf["goal_rendered"].astype(np.float64), Zf["mode"], Zf["actions"]
        assert J["trigger"] == "prevent2" and J["status"] == "VALID" and J["kind"] == "v3m2"
        T = st.shape[1] - 1; eps += st.shape[0]; ep_succ += list(Zf["success"])
        for e in range(st.shape[0]):
            fin = st[e, -1, 1:]
            ep_unrec.append(any(np.linalg.norm(fin[j] - gr[e, j]) > 0.04 and np.all(np.abs(fin[j]) <= CM.TABLE) and not rec(st, gr, e, j, T) for j in range(3)))
        kept = {(k["ep"], k["t0"]): k["n_teacher"] for k in (B.select(tag, [s], verify_prev2)[0] if on else [])}
        for sg in J["segments"]:
            e, j, t0 = sg["set_ep"], sg["cube"], sg["t0"]; t1 = sg.get("t1", t0)
            R = [rec(st, gr, e, j, t) for t in range(t0, T + 1)]
            first_bad = next((k for k, r in enumerate(R) if not r), None)
            irr = first_bad is not None and first_bad <= 20 and not any(R[first_bad:]) and np.linalg.norm(st[e, -1, 1 + j] - gr[e, j]) > 0.04
            te = min(t0 + SPAN, T); prog = float(np.linalg.norm(st[e, t0, 1 + j] - gr[e, j]) - np.linalg.norm(st[e, te, 1 + j] - gr[e, j]))
            r = dict(irreversible=bool(irr), progress17=prog, offtable17=bool(np.any(np.abs(st[e, te, 1 + j]) > CM.TABLE)))
            if on:
                v = verify(st[e], gr[e], j, t0, t1) if t1 > t0 else dict(escape=False, harm=False, contact=False, productive=False)
                status = str(sg.get("status"))
                r.update(kept=(e, t0) in kept, escape=bool(v["escape"]), harm=bool(v["harm"]), contact=bool(v["contact"]), productive=bool(v["productive"]),
                         n_teacher=int((mode[e, t0:t1] == 1).sum()), status=status, declined=status in ("infeasible", "blocked"),
                         reached=sg.get("t_reach") is not None or status == "solved")
                st_counts[status] = st_counts.get(status, 0) + 1
                for t in range(t0, t1):
                    if mode[e, t] == 1:
                        cmd = 0.125 * np.clip(A[e, t, :2], -1, 1)
                        if np.linalg.norm(cmd) >= 0.005:
                            ex.append(float((st[e, t + 1, 0] - st[e, t, 0]) @ cmd / (cmd @ cmd)))
            rows.append(r)
        kept_w += sum(kept.values())
    f = lambda k: round(float(np.mean([x[k] for x in rows])), 4) if rows else None
    out = dict(n_episodes=eps, n_events=len(rows), irreversible_rate=f("irreversible"), progress17_mean_m=f("progress17"), offtable17=f("offtable17"),
               episodes_ending_with_unrecoverable_cube=round(float(np.mean(ep_unrec)), 4), hybrid_or_policy_success_REPORTED_ONLY=round(float(np.mean(ep_succ)), 4))
    if on:
        out.update(status_counts=st_counts, declined_frac=f("declined"), reached_push_frac=f("reached"), kept_frac=f("kept"), escape_frac=f("escape"),
                   harm_frac=f("harm"), contact_frac=f("contact"), productive_frac=f("productive"),
                   teacher_steps_median=float(np.median([x["n_teacher"] for x in rows])) if rows else None,
                   teacher_cmd_exec_ratio_median=round(float(np.median(ex)), 3) if ex else None, teacher_cmd_nonexec_frac=round(float(np.mean(np.array(ex) < 0.3)), 3) if ex else None,
                   kept_teacher_windows=int(kept_w), kept_windows_per_set=round(kept_w / len(sets), 1))
    return out, rows, ep_unrec, ep_succ


def main(mode):
    if mode == "dev":
        on, rn, _, _ = arm("pdm2", True, ["PD%02d" % i for i in range(4)])
        g = dict(DV1_declined=on["declined_frac"] <= DV["DV1_declined_max"], DV2_reached=on["reached_push_frac"] >= DV["DV2_reached_push_min"],
                 DV3_safety=on["escape_frac"] <= DV["DV3_escape_harm_max"] and on["harm_frac"] <= DV["DV3_escape_harm_max"])
        res = dict(mode="dev", teacher_on_v3m2=on, gates=g, PASS=all(g.values()))
    else:
        sets = ["PF%02d" % i for i in range(16)]
        off, ro, uo, so = arm("pvo2", False, sets); on, rn, un, sn = arm("pvm2", True, sets)
        dirr = boot([r["irreversible"] for r in rn], [r["irreversible"] for r in ro]); dprog = boot([r["progress17"] for r in rn], [r["progress17"] for r in ro])
        cmp = dict(irreversible_on_minus_off=round(on["irreversible_rate"] - off["irreversible_rate"], 4), irreversible_ci90=dirr,
                   progress17_on_minus_off_m=round(on["progress17_mean_m"] - off["progress17_mean_m"], 4), progress17_ci90=dprog,
                   episodes_unrecoverable_on_minus_off=round(float(np.mean(un) - np.mean(uo)), 4), episodes_unrecoverable_ci90=boot(un, uo),
                   hybrid_success_on_minus_off_REPORTED_ONLY=round(float(np.mean(sn) - np.mean(so)), 4), hybrid_success_ci90=boot(sn, so))
        g = dict(PG1_events=off["n_events"] >= G["PG1_min_events"] and on["n_events"] >= G["PG1_min_events"],
                 PG2_prevents=on["irreversible_rate"] <= G["PG2_max_ratio"] * off["irreversible_rate"] and dirr[1] < 0,
                 PG3_not_freezing=cmp["progress17_on_minus_off_m"] >= G["PG3_progress_diff_min_m"] and dprog[0] > G["PG3_progress_ci_lower_min_m"] and on["kept_frac"] >= G["PG3_kept_frac_min"],
                 PG4_safety=on["escape_frac"] <= G["PG4_escape_max"] and on["harm_frac"] <= G["PG4_harm_max"],
                 PG5_yield=on["kept_windows_per_set"] >= G["PG5_kept_windows_per_set_min"])
        res = dict(mode="F", teacher_off=off, teacher_on_v3m2=on, comparison=cmp, gates=g, PASS=all(g.values()))
    json.dump(res, open(os.path.join(V2, ("results/prevention2_devrollout.json" if mode == "dev" else "results/prevention2_F.json")), "w"), indent=1); print(json.dumps(res, indent=1))
    sys.exit(0 if res["PASS"] else 2)


if __name__ == "__main__":
    main(sys.argv[1])
