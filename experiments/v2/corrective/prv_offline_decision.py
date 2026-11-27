"""Offline stop rule for the prevention-trained student (gates_prev.json offline_gate). exit 0 = pass, 2 = fail."""
import json, os, sys
V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Rg = json.load(open(os.path.join(V2, "corrective/gates_prev.json")))["offline_gate"]["thresholds"]
G = json.load(open(os.path.join(V2, "results/offline_gate.json"))); H = json.load(open(os.path.join(V2, "results/offline_prv.json")))
n, c3, k = G["prv_10k_v3g"], G["corr3_10k_v3g"], G["ctl10k_v3g"]; hn, hc = H["prv_10k"], H["corr3_10k"]
checks = dict(OG1_teacher_cos=hn["cos_selected_teacher_mean"] >= hc["cos_selected_teacher_mean"] + Rg["OG1_cos_gain_min"],
              OG2_fewer_pushes_toward_base=hn["p_push_toward_base"] <= hc["p_push_toward_base"] - Rg["OG2_toward_base_drop_min"],
              OG3_not_frozen=hn["move_m"] >= Rg["OG3_move_ratio_min"] * hc["move_m"],
              OG4_near_edge_p_into=n["pol_ws_edge_p_into"] <= c3["pol_ws_edge_p_into"] + Rg["OG4_p_into_margin"],
              OG5_expert_cs_p_into=n["expert_cs_p_into"] >= k["expert_cs_p_into"] - Rg["OG5_cs_p_into_margin"],
              OG5_expert_cs_demo_cos=n["expert_cs_demo_cos"] >= k["expert_cs_demo_cos"] - Rg["OG5_cs_cos_margin"])
vals = {m: {x: H[m][x] for x in ("cos_selected_teacher_mean", "p_push_toward_base", "p_push_toward_base_trigger_states", "p_into_all", "move_m", "cos_v3_mean")} for m in H}
vals.update(near_edge_p_into=dict(prv=n["pol_ws_edge_p_into"], corr3=c3["pol_ws_edge_p_into"], ctl10k=k["pol_ws_edge_p_into"]),
            expert_cs=dict(prv=[n["expert_cs_p_into"], n["expert_cs_demo_cos"]], ctl10k=[k["expert_cs_p_into"], k["expert_cs_demo_cos"]]))
res = dict(checks=checks, PASS=all(checks.values()), values=vals)
json.dump(res, open(os.path.join(V2, "results/prv_offline_decision.json"), "w"), indent=1); print(json.dumps(res, indent=1))
sys.exit(0 if res["PASS"] else 2)
