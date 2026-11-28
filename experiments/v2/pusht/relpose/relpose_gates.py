"""Offline gates of gates_fp150_relpose.json from the registered tool outputs (CPU). Writes results/fp150_relpose_gates.json.
G0 mechanism: separately trained MLP REPRESENTATION probe (diag/mlp_probe.py; inputs = treatment's final-layer row-0 action-token
   states at the last ODE call (call3_layerfinal), computed from DLP obs + DLP goal only; held-out expert episodes seed 9870, 5 folds
   by episode) -> relative-yaw sign accuracy (|rel| > 0.4) >= 0.75. (The aux head's own prediction is reported, not gated.)
G1 goal-directed rotation: (a) within-state goal-yaw flip test (diag/conditioning_probe.py --sources val; fraction of states whose
   predicted rotation for goals needing + rotation exceeds that for goals needing - rotation, i.e. moves in the GOAL-DIRECTED
   direction) treatment >= control + 0.08; AND (b) first-action torque-sign agreement with the expert on expert rotation steps
   (diag/offline_rot_check.py) treatment >= control + 0.05.
G2 moving-step error <= 1.05 x control; G3 post-success idle-step error <= 1.10 x control (offline_rot_check)."""
import json, os
PT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); J = lambda f: json.load(open(os.path.join(PT, "results", f)))  # noqa: E731
mlp = J("diag_conditioning_mlp_rpaux.json")["call3_layerfinal"]["rel_yaw"]["sign_acc_abs_rel_gt_0p4"]
mlp_c = J("diag_conditioning_mlp_rpctl.json")["call3_layerfinal"]["rel_yaw"]["sign_acc_abs_rel_gt_0p4"]
ft, fc = J("diag_conditioning_rpaux.json")["goal_yaw_sign_test"]["all"], J("diag_conditioning_rpctl.json")["goal_yaw_sign_test"]["all"]
off = J("fp150_relpose_offline.json")["runs"]; t, c = off["rpaux"], off["rpctl"]
G = dict(G0=dict(value=mlp, control_value=mlp_c, gate=">= 0.75", margin=mlp - 0.75, passed=bool(mlp >= 0.75)),
         G1a=dict(treatment=ft["within_state_flip_positive_frac"], control=fc["within_state_flip_positive_frac"], gate="treatment >= control + 0.08",
                  margin=ft["within_state_flip_positive_frac"] - fc["within_state_flip_positive_frac"] - 0.08,
                  passed=bool(ft["within_state_flip_positive_frac"] >= fc["within_state_flip_positive_frac"] + 0.08),
                  also_reported=dict(pred_rot_sign_correct=[ft["pred_rot_sign_correct"], fc["pred_rot_sign_correct"]], corr_pred_rot_need=[ft["corr_pred_rot_need"], fc["corr_pred_rot_need"]])),
         G1b=dict(treatment=t["torque_sign_agree_rot"], control=c["torque_sign_agree_rot"], gate="treatment >= control + 0.05",
                  margin=t["torque_sign_agree_rot"] - c["torque_sign_agree_rot"] - 0.05, passed=bool(t["torque_sign_agree_rot"] >= c["torque_sign_agree_rot"] + 0.05)),
         G2=dict(ratio=t["err_move"] / c["err_move"], gate="<= 1.05", margin=1.05 - t["err_move"] / c["err_move"], passed=bool(t["err_move"] <= 1.05 * c["err_move"])),
         G3=dict(ratio=t["err_done"] / c["err_done"], gate="<= 1.10", margin=1.10 - t["err_done"] / c["err_done"], passed=bool(t["err_done"] <= 1.10 * c["err_done"])))
aux_own = J("diag_conditioning_rpaux.json").get("aux_head_own_prediction_call3")
G["aux_head_own_prediction_reported_not_gated"] = aux_own
G["offline_other"] = dict(rpaux={k: t[k] for k in ("err_rot", "err_move", "err_done", "cos_rot", "cos_move")}, rpctl={k: c[k] for k in ("err_rot", "err_move", "err_done", "cos_rot", "cos_move")})
G["all_passed"] = bool(all(G[k]["passed"] for k in ("G0", "G1a", "G1b", "G2", "G3")))
json.dump(G, open(os.path.join(PT, "results", "fp150_relpose_gates.json"), "w"), indent=1); print(json.dumps(G, indent=1))
import sys; sys.exit(0 if G["all_passed"] else 1)
