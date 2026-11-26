"""Hover-trigger + teacher feasibility (gates_hov.json, stage F). CPU, reads leased rollouts on the FRESH feasibility
sets H00-H03 (never trained on, never used for the student's closed-loop confirmation):
  hvo  corr3 student, teacher OFF, hover trigger observed (17-step observe + 5 cooldown, as the collector)
  hvg  corr3 student + generated controller (gen1 round_1), hover trigger
  hvv  corr3 student + hand-written teacher v3, hover trigger
Every triggered segment stays in every denominator (declined / infeasible / timeout included).
Rollouts are not deterministic across runs (GPU physics: on/off traces diverge from step 1), so teacher vs policy
progress is compared between runs on the SAME scenario sets and the SAME trigger, unpaired (bootstrap over episodes).
Usage: hover_feasibility.py -> results/hover_feasibility.json; exit 0 = a teacher selected, 2 = stop"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); V2 = os.path.dirname(HERE)
from hover_trigger import scan, edge_dist, W  # noqa: E402
from verify_segments import verify  # noqa: E402
from teacher import trigger as risk_trigger  # noqa: E402
import build_buffer_short as B  # noqa: E402
OUT = os.path.join(V2, "results/corrective"); SETS = ["H%02d" % i for i in range(4)]; SPAN = 17
G = json.load(open(os.path.join(HERE, "gates_hov.json")))["stage_F_gates"]
_u = lambda v: v / max(np.linalg.norm(v), 1e-9)


def wilson(k, n, z=1.645):
    if n == 0:
        return [0.0, 1.0]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def boot_diff(a, b, n=4000, seed=7):
    rng = np.random.RandomState(seed); a, b = np.asarray(a), np.asarray(b)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return [round(float(np.quantile(d, .05)), 4), round(float(np.quantile(d, .95)), 4)]


def load(tag, on):
    R = []
    for s in SETS:
        J = json.load(open(os.path.join(OUT, "%s_%s_teacher%s_R1.json" % (tag, s, "on" if on else "off"))))
        Z = np.load(os.path.join(OUT, "%s_%s_teacher%s_R1.npz" % (tag, s, "on" if on else "off")))
        assert J["trigger"] == "hover" and J["status"] == "VALID", (tag, s)
        R.append((s, J, {k: Z[k] for k in ("states", "goal_rendered", "mode", "success", "phase")}))
    return R


def span_stats(st, gr, j, t0):
    t1 = min(t0 + SPAN, st.shape[0] - 1); c = st[:, 1 + j]; e = st[:, 0]; g = gr[j]
    prog = float(np.linalg.norm(c[t0] - g) - np.linalg.norm(c[t1] - g)); behind = False
    for t in range(t0, t1):
        mv = c[t + 1] - c[t]; r = np.linalg.norm(e[t] - c[t])
        if r < 0.06 and np.linalg.norm(mv) > 0.003 and (np.linalg.norm(c[t] - g) - np.linalg.norm(c[t + 1] - g)) > 0.002 \
                and float(_u(e[t] - c[t]) @ _u(g - c[t])) < 0 and float(_u(mv) @ _u(g - c[t])) > 0.5 and float(_u(mv) @ _u(c[t] - e[t])) > 0.5:
            behind = True
    return prog, behind, bool(edge_dist(c[t1]) < 0)


def trigger_stage():
    ev, outcome, prec, unsolved_end, risk_overlap, edges, gside, prog, behind, off17, mism = [], {}, [], [], [], [], [], [], [], [], 0
    for s, J, Z in load("hvo", False):
        st, gr = Z["states"].astype(np.float64), Z["goal_rendered"].astype(np.float64)
        logged = {}
        for sg in J["segments"]:
            logged.setdefault(sg["set_ep"], []).append((sg["t0"], sg["cube"]))
        for e in range(st.shape[0]):
            fd = np.linalg.norm(st[e, -1, 1:] - gr[e], axis=-1); off = bool((np.array([edge_dist(p) for p in st[e, -1, 1:]]) < 0).any())
            cat = "success" if Z["success"][e] else "offtable" if off else "ontable_fail"
            E = scan(st[e], gr[e]); mism += E != logged.get(e, [])
            o = outcome.setdefault(cat, dict(n_ep=0, ep_with_event=0, events=0)); o["n_ep"] += 1; o["ep_with_event"] += bool(E); o["events"] += len(E)
            for t, j in E:
                p, bh, o17 = span_stats(st[e], gr[e], j, t); prog.append(p); behind.append(bh); off17.append(o17)
                prec.append(p < 0.01); unsolved_end.append(fd[j] > 0.04); edges.append(edge_dist(st[e, t, 1 + j]))
                rel = st[e, t, 0] - st[e, t, 1 + j]
                gside.append(float(_u(rel) @ _u(gr[e, j] - st[e, t, 1 + j])) > 0.3 and np.linalg.norm(rel) < 0.06)
                risk_overlap.append(risk_trigger(st[e, t, 0], st[e, t, 1:], gr[e], on_table_only=True) is not None)
                ev.append(dict(set=s, ep=e, t=t, cube=j))
    n_ep = sum(o["n_ep"] for o in outcome.values())
    res = dict(n_events=len(ev), n_episodes=n_ep, events_per_episode=round(len(ev) / n_ep, 4), by_outcome=outcome,
               success_episodes_with_event_frac=round(outcome.get("success", {}).get("ep_with_event", 0) / max(1, outcome.get("success", {}).get("n_ep", 0)), 4),
               ontable_fail_episodes_with_event_frac=round(outcome.get("ontable_fail", {}).get("ep_with_event", 0) / max(1, outcome.get("ontable_fail", {}).get("n_ep", 0)), 4),
               precision_no_1cm_progress_17=round(float(np.mean(prec)), 4), precision_wilson90=wilson(int(np.sum(prec)), len(prec)),
               target_unsolved_at_episode_end=round(float(np.mean(unsolved_end)), 4),
               policy_17step_progress_mean_m=round(float(np.mean(prog)), 4), policy_17step_from_behind_productive=round(float(np.mean(behind)), 4), policy_17step_target_offtable=round(float(np.mean(off17)), 4),
               edge_m_quantiles=np.round(np.quantile(edges, [.1, .5, .9]), 4).tolist(), ee_goal_side_within_6cm=round(float(np.mean(gside)), 4),
               overlap_risk_trigger_same_step=round(float(np.mean(risk_overlap)), 4), collector_vs_replay_mismatch_episodes=int(mism))
    res["coverage_by_existing_corrective_rows"] = coverage(ev)
    return res, prog


def coverage(ev):
    """coarse-box overlap of hover-trigger states with the TEACHER rows already in corr3 / corr4 training buffers:
    a state is covered if some training teacher row has |dr| < 1 cm, |dcos| < 0.2, |dedge| < 1 cm (r = |EE-cube|, cos =
    side relative to the goal direction, edge = target edge distance)"""
    def feats(st, gr, j, t):
        rel = st[t, 0] - st[t, 1 + j]; return [np.linalg.norm(rel), float(_u(rel) @ _u(gr[j] - st[t, 1 + j])), edge_dist(st[t, 1 + j])]
    hv, cache = [], {}
    for x in ev:
        if ("hvo", x["set"]) not in cache:
            Z = np.load(os.path.join(OUT, "hvo_%s_teacheroff_R1.npz" % x["set"])); cache[("hvo", x["set"])] = (Z["states"].astype(np.float64), Z["goal_rendered"].astype(np.float64))
        st, gr = cache[("hvo", x["set"])]; hv.append(feats(st[x["ep"]], gr[x["ep"]], x["cube"], x["t"]))
    hv = np.array(hv); out = {}
    for name in ("corr3", "corr4"):
        man = json.load(open(os.path.join(OUT, name + "_manifest.json"))); F = []
        for sg in man["segments"]:
            src = sg.get("src", man["tag"])
            if (src, sg["set"]) not in cache:
                Z = np.load(os.path.join(OUT, "%s_%s_teacheron_R1.npz" % (src, sg["set"]))); cache[(src, sg["set"])] = (Z["states"].astype(np.float64), Z["goal_rendered"].astype(np.float64))
            st, gr = cache[(src, sg["set"])]
            F += [feats(st[sg["ep"]], gr[sg["ep"]], sg["cube"], t) for t in range(sg["t0"], sg["t0"] + sg.get("n_start", sg["t1"] - sg["t0"]))]
        F = np.array(F)
        cov = [bool(((np.abs(F[:, 0] - h[0]) < 0.01) & (np.abs(F[:, 1] - h[1]) < 0.2) & (np.abs(F[:, 2] - h[2]) < 0.01)).any()) for h in hv] if len(hv) else []
        out[name] = dict(n_train_teacher_rows=len(F), covered_frac=round(float(np.mean(cov)), 4) if cov else None,
                         train_rows_edge_median_m=round(float(np.median(F[:, 2])), 4))
    return out


def teacher_stage(tag, pol_prog):
    rows, statuses, ep_success = [], {}, []
    for s, J, Z in load(tag, True):
        st, gr = Z["states"].astype(np.float64), Z["goal_rendered"].astype(np.float64); ep_success += list(Z["success"])
        kept = {(k["ep"], k["t0"]) for k in B.select(tag, [s], verify)[0]}
        for sg in J["segments"]:
            e, j, t0 = sg["set_ep"], sg["cube"], sg["t0"]; t1 = sg.get("t1", t0)
            statuses[str(sg.get("status"))] = statuses.get(str(sg.get("status")), 0) + 1
            v = verify(st[e], gr[e], j, t0, t1) if t1 > t0 else dict(verified=False, contact=False, productive=False, detour=False, escape=False, harm=False, net_gain=0.0)
            p, bh, off17 = span_stats(st[e], gr[e], j, t0)
            rows.append(dict(kept=(e, t0) in kept, verified=v["verified"], contact=v["contact"], productive=v["productive"], detour=v["detour"],
                             escape=bool(v["escape"]), offtable17=off17, harm=bool(v["harm"]), net=float(v["net_gain"]), prog17=p, behind17=bh, n_teacher=int((Z["mode"][e, t0:t1] == 1).sum())))
    n = len(rows); k = sum(r["kept"] for r in rows); f = lambda key: round(float(np.mean([r[key] for r in rows])), 4) if rows else None
    tp = [r["prog17"] for r in rows]
    res = dict(n_segments=n, status_counts=statuses, kept_frac=round(k / max(n, 1), 4), kept_wilson90=wilson(k, n),
               verified_frac=f("verified"), contact_frac=f("contact"), productive_frac=f("productive"), detour_frac=f("detour"),
               escape_frac=f("escape"), harm_frac=f("harm"), net_gain_mean_m=f("net"),
               span17_progress_mean_m=round(float(np.mean(tp)), 4) if tp else None,
               span17_progress_minus_policy_m=round(float(np.mean(tp) - np.mean(pol_prog)), 4) if tp else None,
               span17_progress_diff_ci90=boot_diff(tp, pol_prog) if tp else None,
               span17_from_behind_productive_frac=f("behind17"), span17_target_offtable_frac=f("offtable17"),
               kept_teacher_windows=int(sum(r["n_teacher"] for r in rows if r["kept"])),
               hybrid_episode_success_REPORTED_ONLY=round(float(np.mean(ep_success)), 4))
    gates = dict(HG1_kept=res["kept_frac"] >= G["HG1_kept_frac_min"], HG2_escape=res["escape_frac"] <= G["HG2_escape_max"],
                 HG2_harm=res["harm_frac"] <= G["HG2_harm_max"],
                 HG3_progress=res["span17_progress_minus_policy_m"] is not None and res["span17_progress_minus_policy_m"] >= G["HG3_progress_gain_min_m"] and res["span17_progress_diff_ci90"][0] > 0)
    return res, gates


def main():
    trig, pol_prog = trigger_stage()
    tgates = dict(TG1_events=trig["n_events"] >= G["TG1_min_events"], TG2_precision=trig["precision_no_1cm_progress_17"] >= G["TG2_precision_min"],
                  TG3_specificity=trig["success_episodes_with_event_frac"] <= G["TG3_success_episode_event_frac_max"],
                  TG4_collector_replay_consistent=trig["collector_vs_replay_mismatch_episodes"] == 0)
    out = dict(trigger=trig, trigger_gates=tgates, trigger_PASS=all(tgates.values()), teachers={})
    for tag, name in (("hvg", "gen_r1"), ("hvv", "v3")):
        r, g = teacher_stage(tag, pol_prog); out["teachers"][name] = dict(metrics=r, gates=g, PASS=all(g.values()))
    sel = None
    if out["trigger_PASS"]:
        sel = "gen_r1" if out["teachers"]["gen_r1"]["PASS"] else "v3" if out["teachers"]["v3"]["PASS"] else None
    out["selected_teacher"] = sel; out["rule"] = "trigger gates TG1-TG4 must pass; then gen r1 iff HG1-HG3 pass, else v3 iff HG1-HG3 pass, else stop"
    json.dump(out, open(os.path.join(V2, "results/hover_feasibility.json"), "w"), indent=1); print(json.dumps(out, indent=1))
    sys.exit(0 if sel else 2)


if __name__ == "__main__":
    main()
