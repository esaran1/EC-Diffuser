"""corr4 offline-failure diagnosis (post hoc; the registered decision results/corr4_offline_decision.json is unchanged).
Answers: did corr4 (a) fail to learn the intended behaviour, (b) increase harmful pushes, (c) lose normal pushing,
(d) improve something but fail another gate? Inputs: offline_gate.json, offline_hover.json, offline_fit.json and the
per-state dumps results/offline_gate_states_{corr4,corr3,ctl10k}_10k_v3g_dump.npz (same states, same keyed noise ->
paired by state; episode-cluster bootstrap 90% CI). -> results/corr4_offline_diagnosis.json"""
import json, os
import numpy as np
V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(V2, "results")
G = json.load(open(os.path.join(R, "offline_gate.json"))); H = json.load(open(os.path.join(R, "offline_hover.json"))); F = json.load(open(os.path.join(R, "offline_fit.json")))
D = {m: np.load(os.path.join(R, "offline_gate_states_%s_v3g_dump.npz" % (m if m == "ctl10k" else m + "_10k"))) for m in ("corr4", "corr3", "ctl10k")}
for m in D:
    assert (D[m]["cluster"] == D["corr4"]["cluster"]).all() and np.allclose(D[m]["edge"], D["corr4"]["edge"])


def cboot(a, b, mask, n=4000, seed=11):
    cl = D["corr4"]["cluster"][mask]; d = (a - b)[mask]; u = np.unique(cl); idx = {c: np.where(cl == c)[0] for c in u}
    rng = np.random.RandomState(seed); bs = []
    for _ in range(n):
        s = rng.choice(u, len(u)); ii = np.concatenate([idx[c] for c in s]); bs.append(d[ii].mean())
    return dict(diff=round(float(d.mean()), 4), ci90=[round(float(np.quantile(bs, .05)), 4), round(float(np.quantile(bs, .95)), 4)], n_states=int(mask.sum()), n_episodes=len(u))


E = D["corr4"]["edge"] < 0.10; A = np.ones_like(E)
g = {m: G["%s_10k_v3g" % m if m != "ctl10k" else "ctl10k_v3g"] for m in ("corr4", "corr3")}; g["ctl10k"] = G["ctl10k_v3g"]
rep = {m: dict(near_edge_p_into=round(float(D[m]["into"][E].mean()), 4)) for m in D}
out = dict(
    registered_decision="results/corr4_offline_decision.json: FAIL (near_edge_p_into, hover_teacher_cos); thresholds unchanged",
    criteria={
        "near_edge_p_into": dict(rule="corr4 <= corr3 + 0.02", corr4=g["corr4"]["pol_ws_edge_p_into"], corr3=g["corr3"]["pol_ws_edge_p_into"], ctl10k=g["ctl10k"]["pol_ws_edge_p_into"],
                                 threshold=round(g["corr3"]["pol_ws_edge_p_into"] + 0.02, 4), missed_by=round(g["corr4"]["pol_ws_edge_p_into"] - g["corr3"]["pol_ws_edge_p_into"] - 0.02, 4), PASS=False),
        "hover_teacher_cos": dict(rule="corr4 >= corr3 + 0.10", corr4=H["corr4_10k"]["teacher_v3_cos_mean"], corr3=H["corr3_10k"]["teacher_v3_cos_mean"], ctl10k=H["ctl10k"]["teacher_v3_cos_mean"],
                                  threshold=round(H["corr3_10k"]["teacher_v3_cos_mean"] + 0.10, 4), missed_by=round(H["corr3_10k"]["teacher_v3_cos_mean"] + 0.10 - H["corr4_10k"]["teacher_v3_cos_mean"], 4), PASS=False),
        "expert_cs_p_into": dict(rule="corr4 >= ctl10k - 0.03", corr4=g["corr4"]["expert_cs_p_into"], corr3=g["corr3"]["expert_cs_p_into"], ctl10k=g["ctl10k"]["expert_cs_p_into"], PASS=True),
        "expert_cs_demo_cos": dict(rule="corr4 >= ctl10k - 0.02", corr4=g["corr4"]["expert_cs_demo_cos"], corr3=g["corr3"]["expert_cs_demo_cos"], ctl10k=g["ctl10k"]["expert_cs_demo_cos"], PASS=True)},
    dump_reproduces_registered=rep,
    paired_near_edge_p_into=dict(corr4_minus_corr3=cboot(D["corr4"]["into"], D["corr3"]["into"], E), corr4_minus_ctl10k=cboot(D["corr4"]["into"], D["ctl10k"]["into"], E),
                                 corr3_minus_ctl10k=cboot(D["corr3"]["into"], D["ctl10k"]["into"], E)),
    paired_all_wrong_side_p_into=dict(corr4_minus_corr3=cboot(D["corr4"]["into"], D["corr3"]["into"], A)),
    paired_near_edge_p_away=dict(corr4_minus_corr3=cboot(D["corr4"]["away"], D["corr3"]["away"], E)),
    fit_to_own_labels={k: {m: F[m][k]["cos"] for m in ("corr4_10k", "corr3_10k", "ctl10k")} for k in ("train", "heldout_ver", "heldout_unver", "tr3_fill")},
    hover_state_behaviour={m: {k: H[m][k] for k in ("p_into", "p_goal_side_close_next", "move_m", "frac_cos_gt_05")} for m in ("corr4_10k", "corr3_10k", "ctl10k")})
c = out["paired_near_edge_p_into"]["corr4_minus_corr3"]
out["answers"] = {
    "a_failed_to_learn_intended_behaviour": "YES at the targeted (hover) states: hover cos to v3 +0.013 vs corr3 (needed +0.10), hover P(goal-side close next) 0.217 vs 0.267, move 0.035 vs 0.034. corr4 partly fit the round-2 rows it trained on (cos to gen-r1 labels 0.566 vs corr3 0.475) but not held-out round-2 rows of the same distribution (0.521 vs 0.513); corr3 was already as aligned with gen r1 on risk-trigger states as corr4",
    "b_increased_harmful_pushes": "near-edge wrong-side P(into) %+.3f vs corr3, episode-cluster 90%% CI [%.3f, %.3f]: %s; still far below ctl10k" % (c["diff"], c["ci90"][0], c["ci90"][1], "not distinguishable from 0" if c["ci90"][0] <= 0 <= c["ci90"][1] else "a measurable increase"),
    "c_lost_normal_pushing": "NO: expert correct-side P(into) 0.525 vs ctl10k 0.527, demo cos 0.921 vs 0.928 (both within margins; same as corr3)",
    "d_improved_something": "only in-sample fit to its own round-2 rows; no held-out offline improvement over corr3 on any criterion",
    "implication": "the risk trigger sampled states (median edge 8.4 cm) where corr3 already acted like the teacher; the hover states (4.3 cm) were not targeted -> motivates the hover-targeted trigger (gates_hov.json); the null held-out generalisation at a 2.45% dose is a recorded risk for that experiment"}
json.dump(out, open(os.path.join(R, "corr4_offline_diagnosis.json"), "w"), indent=1); print(json.dumps(out, indent=1))
