"""Offline stop rule for the hover-targeted student (gates_hov.json offline_gate). exit 0 = pass, 2 = fail."""
import json, os, sys
V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Rg = json.load(open(os.path.join(V2, "corrective/gates_hov.json")))["offline_gate"]["thresholds"]
G = json.load(open(os.path.join(V2, "results/offline_gate.json"))); H = json.load(open(os.path.join(V2, "results/offline_hov.json")))
n, c3, k = G["hov_10k_v3g"], G["corr3_10k_v3g"], G["ctl10k_v3g"]; hn, hc = H["hov_10k"], H["corr3_10k"]
checks = dict(OG1_hover_teacher_cos=hn["cos_selected_teacher_mean"] >= hc["cos_selected_teacher_mean"] + Rg["OG1_cos_gain_min"],
              OG2_near_edge_p_into=n["pol_ws_edge_p_into"] <= c3["pol_ws_edge_p_into"] + Rg["OG2_p_into_margin"],
              OG3_hover_goalside_p_into=hn["p_into_goalside"] <= hc["p_into_goalside"] + Rg["OG3_hover_p_into_margin"],
              OG4_expert_cs_p_into=n["expert_cs_p_into"] >= k["expert_cs_p_into"] - Rg["OG4_cs_p_into_margin"],
              OG4_expert_cs_demo_cos=n["expert_cs_demo_cos"] >= k["expert_cs_demo_cos"] - Rg["OG4_cs_cos_margin"])
vals = dict(hover_teacher_cos={m: H[m]["cos_selected_teacher_mean"] for m in H}, hover_goalside_p_into={m: H[m]["p_into_goalside"] for m in H},
            hover_move_m={m: H[m]["move_m"] for m in H}, hover_goal_side_close_next={m: H[m]["p_goal_side_close_next"] for m in H},
            hover_cos_v3={m: H[m]["cos_v3_mean"] for m in H},
            near_edge_p_into=dict(hov=n["pol_ws_edge_p_into"], corr3=c3["pol_ws_edge_p_into"], ctl10k=k["pol_ws_edge_p_into"]),
            expert_cs_p_into=dict(hov=n["expert_cs_p_into"], ctl10k=k["expert_cs_p_into"]), expert_cs_demo_cos=dict(hov=n["expert_cs_demo_cos"], ctl10k=k["expert_cs_demo_cos"]))
res = dict(checks=checks, PASS=all(checks.values()), values=vals)
json.dump(res, open(os.path.join(V2, "results/hov_offline_decision.json"), "w"), indent=1); print(json.dumps(res, indent=1))
sys.exit(0 if res["PASS"] else 2)
