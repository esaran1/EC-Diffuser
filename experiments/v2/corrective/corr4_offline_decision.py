"""Offline stop rule for corr4 (gates_corr4.json offline_gate_stop_condition). exit 0 = pass, 2 = fail."""
import json, os, sys
V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = json.load(open(os.path.join(V2, "results/offline_gate.json"))); H = json.load(open(os.path.join(V2, "results/offline_hover.json")))
n, c3, k = G["corr4_10k_v3g"], G["corr3_10k_v3g"], G["ctl10k_v3g"]
checks = dict(near_edge_p_into=n["pol_ws_edge_p_into"] <= c3["pol_ws_edge_p_into"] + 0.02,
              hover_teacher_cos=H["corr4_10k"]["teacher_v3_cos_mean"] >= H["corr3_10k"]["teacher_v3_cos_mean"] + 0.10,
              expert_cs_p_into=n["expert_cs_p_into"] >= k["expert_cs_p_into"] - 0.03,
              expert_cs_demo_cos=n["expert_cs_demo_cos"] >= k["expert_cs_demo_cos"] - 0.02)
res = dict(checks=checks, PASS=all(checks.values()),
           values=dict(near_edge_p_into=[n["pol_ws_edge_p_into"], c3["pol_ws_edge_p_into"], k["pol_ws_edge_p_into"]],
                       hover_teacher_cos=[H["corr4_10k"]["teacher_v3_cos_mean"], H["corr3_10k"]["teacher_v3_cos_mean"], H.get("ctl10k", {}).get("teacher_v3_cos_mean")],
                       expert_cs_p_into=[n["expert_cs_p_into"], k["expert_cs_p_into"]], expert_cs_demo_cos=[n["expert_cs_demo_cos"], k["expert_cs_demo_cos"]]),
           order="[corr4, corr3, ctl10k]")
json.dump(res, open(os.path.join(V2, "results/corr4_offline_decision.json"), "w"), indent=1); print(json.dumps(res, indent=1))
sys.exit(0 if res["PASS"] else 2)
