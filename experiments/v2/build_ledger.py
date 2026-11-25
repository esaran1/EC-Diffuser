"""Compact machine-readable ledger for the looped EC-Diffuser v2 program -> results/ledger_v2.json."""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
os.environ.setdefault("SUB_UNITS", "results/units_v3")
sys.path[:0] = [os.path.join(EXP, "submission"), HERE]
import analyze as A  # noqa: E402
import importlib.util as _iu  # noqa: E402
_sp = _iu.spec_from_file_location("v2_spend", os.path.join(HERE, "spend.py")); spend = _iu.module_from_spec(_sp); _sp.loader.exec_module(spend)
# (a plain `import spend` resolves to experiments/submission/spend.py, the closed program's counter)

E4 = "4:euler:fp16"
L = dict(program="looped_ecdiffuser_v2", metric="rendered_goal_v3", stats="paired McNemar + 90% bootstrap CI",
         gpu_h_spent=round(spend.spent(), 3), gpu_h_cap=spend.CAP)
# A. state-first
cj = json.load(open(os.path.join(EXP, "inverse/results/compare_joint.json")))
L["A_state_first"] = dict(
    offline_act0_l1_heldout=dict(joint_nfe1=cj["joint_nfe1"]["val_l1"], joint_nfe4=cj["joint_nfe4"]["val_l1"],
                                 id1=cj["id1"]["val_l1"], id3=cj["id3"]["val_l1"], bc=cj["bc"]["val_l1"],
                                 predict_mean=cj["predict_mean"], caveat=cj["note"]),
    closed_loop_c3_R1=A.pair(A.vec("s42_400k", "3", E4 + ":id1", ("1",)), A.vec("s42_400k", "3", E4, ("1",))))
# baselines
off = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "results/official/*.json")))}
L["baseline"] = dict(
    official_protocol={k: dict(pooled=v["success_pooled"], n=v["n_pooled"], per_eval_seed={s: r["success"] for s, r in v["runs"].items()})
                       for k, v in off.items()},
    corrected_v3_c3={s: float(A.vec(s, "3", E4).mean()) for s in ("s42_400k", "s43_400k", "s44_400k")},
    ctl10k_vs_s42_400k_c3=A.pair(A.vec("ctl10k", "3", E4), A.vec("s42_400k", "3", E4)),
    note="old v2 evaluator scored the intended goal; goal construction displaces a cube in ~19% of episodes")
# C/D/E closed loop + compute
cl = {}
for c in ("loopL2_10k", "loopL4_10k"):
    cl[c] = dict(c3={r: A.pair(A.vec(c, "3", E4), A.vec("ctl10k", "3", r)) for r in (E4, "6:euler:fp16", "8:euler:fp16")},
                 c3_per_set_d_pp={s: 100 * float(A.vec(c, "3", E4, sets=[s]).mean() - A.vec("ctl10k", "3", E4, sets=[s]).mean()) for s in A.SETS},
                 c4_R1=A.pair(A.vec(c, "4", E4, ("1",)), A.vec("ctl10k", "4", E4, ("1",))))
cl["ctl10k_c3"] = {r: float(A.vec("ctl10k", "3", r).mean()) for r in (E4, "6:euler:fp16", "8:euler:fp16")}
cl["ctl10k_c3_nfe_vs_4"] = {r: A.pair(A.vec("ctl10k", "3", r), A.vec("ctl10k", "3", E4)) for r in ("6:euler:fp16", "8:euler:fp16")}
L["C_closed_loop_vs_ctl10k"] = cl
L["E_compute"] = json.load(open(os.path.join(HERE, "results/latency_looped.json")))
ld = json.load(open(glob.glob(os.path.join(HERE, "results/loop_diag_*.json"))[0]))
L["loop_diag_final_ckpts"] = {k: {R: [dict(exit=r["exit"], flow_loss=round(r["flow_loss"], 4), action_l1=round(r["action_l1"], 4)) for r in rows]
                                  for R, rows in v["by_infer_loops"].items()} for k, v in ld.items() if "@" not in k}
# failure structure
cfgs = [("s42_400k", E4), ("ctl10k", E4), ("ctl10k", "6:euler:fp16"), ("ctl10k", "8:euler:fp16"), ("loopL2_10k", E4), ("loopL4_10k", E4)]
M = np.stack([A.vec(c, "3", f) for c, f in cfgs])
a, b = A.vec("s42_400k", "3", E4, ("1",)), A.vec("s42_400k", "3", E4, ("2",))
L["failure_structure_c3"] = dict(fail_count_hist_over_6_configs=np.bincount((~M).sum(0), minlength=7).tolist(),
                                 s42_R1_fail=float((~a).mean()), s42_R2_fail=float((~b).mean()),
                                 s42_both_fail=float((~a & ~b).mean()), s42_both_fail_if_independent=float((~a).mean() * (~b).mean()))
# ---------------- attention program (stage 2: source-noise scale; stage 3: attention arms) ----------------
def _ld(name):
    p = os.path.join(HERE, "results", name)
    return json.load(open(p)) if os.path.exists(p) else None


S = ("s42_400k", "s43_400k", "s44_400k"); R1 = ("1",)
noise = {}
for tau in ("0.5", "0.0"):
    per = {s: A.pair(A.vec(s, "3", E4 + ":tau" + tau, R1), A.vec(s, "3", E4, R1)) for s in S if A.vec(s, "3", E4 + ":tau" + tau, R1) is not None}
    if per:
        noise["tau" + tau + "_vs_tau1_c3_R1"] = per
done = [s for s in S if A.vec(s, "3", E4 + ":tau0.5", R1) is not None]
if len(done) > 1:
    noise["tau0.5_vs_tau1_c3_R1_pooled"] = A.pair(np.concatenate([A.vec(s, "3", E4 + ":tau0.5", R1) for s in done]),
                                                  np.concatenate([A.vec(s, "3", E4, R1) for s in done]))
noise["note"] = "x0 = tau * N(0,I), same draws; tau=0 is degenerate (deterministic ODE), not a trained source distribution. CLOSED negative."
L["S2_noise_scale"] = noise
L["S2_failure_modes"] = _ld("failure_modes.json")
ad = _ld("attn_diag.json")
if ad:
    L["S3_attn_diag"] = dict(layer_stats=[{k: round(v, 3) for k, v in r.items()} for r in ad["attention_layer_stats"]],
                             warm_start_perturbation_no_training=ad["warm_start_perturbation"])
L["S3_offline_flow_after_training"] = _ld("attn_flow.json")
arms = {}
for arm in ("rope_t", "rope2d_axial", "rope2d_mixed", "qknorm"):
    c3 = A.vec(arm + "_10k", "3", E4)
    if c3 is None:
        continue
    c4 = A.vec(arm + "_10k", "4", E4, R1)
    arms[arm] = dict(c3_R1R2=A.pair(c3, A.vec("ctl10k", "3", E4)),
                     c3_per_set_d_pp={s: round(100 * float(A.vec(arm + "_10k", "3", E4, sets=[s]).mean() - A.vec("ctl10k", "3", E4, sets=[s]).mean()), 1) for s in A.SETS},
                     c4_R1=None if c4 is None else A.pair(c4, A.vec("ctl10k", "4", E4, R1)))
L["S3_attention_arms_vs_ctl10k"] = dict(protocol="warm start canonical s42 state_400000 (step 499k), 5k+5k steps lr 1e-5, "
                                                 "dataloader seeds 20260916/20260917, EMA eval, NFE4 Euler FP16; control ctl10k identical",
                                        arms=arms)
a4, b4 = A.vec("rope2d_mixed_10k", "4", E4, ("2",)), A.vec("ctl10k", "4", E4, ("2",))
if a4 is not None and b4 is not None:
    arms["rope2d_mixed"]["c4_R2"] = A.pair(a4, b4)
    arms["rope2d_mixed"]["c4_R1R2"] = A.pair(A.vec("rope2d_mixed_10k", "4", E4), A.vec("ctl10k", "4", E4))
q3, c3 = A.vec("qknorm_10k_s43", "3", E4), A.vec("ctl10k_s43", "3", E4)
if q3 is not None and c3 is not None:
    q4, c4 = A.vec("qknorm_10k_s43", "4", E4, R1), A.vec("ctl10k_s43", "4", E4, R1)
    L["S4_qknorm_seed43_replication"] = dict(
        rule="keep only if pooled s42+s43 c3 paired diff > 0 with 90% CI excluding 0 (fixed before the s43 result)",
        s43_c3=A.pair(q3, c3), s43_c4_R1=A.pair(q4, c4),
        pooled_c3=A.pair(np.concatenate([A.vec("qknorm_10k", "3", E4), q3]), np.concatenate([A.vec("ctl10k", "3", E4), c3])),
        pooled_c4_R1=A.pair(np.concatenate([A.vec("qknorm_10k", "4", E4, R1), q4]), np.concatenate([A.vec("ctl10k", "4", E4, R1), c4])),
        verdict="CLOSED (not replicated)")
lat = _ld("latency_attn.json")
if lat:
    L["S3_latency"] = dict(gpu=lat["gpu"], precision=lat["precision"],
                           note="peak_mem_mib is contaminated by ~230 MB per earlier model still resident in-process; not a valid memory comparison",
                           rows=[{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in lat["rows"]])
L["attention_program_gpu_h"] = dict(spent_at_start=6.3081, spent_now=round(spend.spent(), 3),
                                    split_from_lease_logs=dict(train=4.33, eval=4.17, latency=0.01),
                                    note="train includes 0.27 GPU-h of the ctl_s43 leg lost to the disk-full crash")
# ---------------- failure-driven control program (branch failure-driven-control) ----------------
F = {}
F["action_semantics"] = ("policy a (3, unnormalised) -> env clamp [-1,1] -> OSC dpos = 0.125 m * a (per axis) relative to the "
                         "CURRENT measured EE, re-anchored each control step (no accumulation); z pinned by table limits to a "
                         "1.5 cm band; 1 control step = 1/3 s = 20 physics substeps (60 Hz), OSC kp 150")
F["determinism"] = dict(
    finding="first non-matching quantity is the rendered GOAL physical state (median 0.6 mm, max 5-8 mm between runs; GPU "
            "PhysX nondeterminism during goal construction). In the 5/96 episodes whose rendered goal was bitwise equal, the "
            "step-0 action was bitwise equal -> render/DLP/keyed noise/network deterministic given the sim state.",
    outcome_flip_rate_same_noise=dict(probe_vs_canonical="51/288", plain_rerun_vs_canonical_E0="11/96"),
    outcome_flip_rate_R1_vs_R2_s42=0.163,
    consequence="episode pairing (scenario, goal, noise keys) is intact; physics jitter alone flips ~12-18% of outcomes, so "
                "'fails under one noise draw, succeeds under another' is NOT evidence of noise-specific bad samples",
    real_model_cpu_check="candidate 0 of a K=8 batch == K=1 sample to 5.9e-6 (fp32), candidates differ, keyed noise order-invariant")
for k, fn in (("data_audit", "data_audit.json"), ("expert_recovery", "recovery_demo.json"), ("expert_contact", "demo_contact.json"),
              ("probe_R1_ejection", "ejection_probe.json"), ("cap_discrimination", "cap_discrimination.json"),
              ("matched_pairs", "matched_pairs.json"), ("candidate_availability", "candidate_availability.json"),
              ("continuation", "continuation.json"), ("ws_state_rate", "ws_state_rate.json"),
              ("offline_ws_check", "offline_ws_check.json"), ("ws_shift", "ws_shift.json")):
    v = _ld(fn)
    if v is not None:
        F[k] = {kk: vv for kk, vv in v.items() if kk not in ("pairs",)}
for R in ("R1", "R12"):
    v = _ld("failure_events_%s.json" % R)
    if v:
        F["failure_events_" + R] = {kk: vv for kk, vv in v.items() if kk not in ("escape_events", "non_escape_failures")}
    v = _ld("escape_geometry_%s.json" % R)
    if v:
        F["escape_geometry_" + R] = v
v = _ld("intervention_med8_s42_400k_c3.json")
if v:
    F["medoid8_s42_c3"] = dict(v["per_ckpt"]["s42_400k"], definition="K=8 candidates (cand 0 = baseline noise, k>0 realization "
                               "1000k+R), medoid = argmin_k sum_l ||A_k - A_l||_2 over normalised planned actions t=0..3 "
                               "(12-dim, terminal-step action and all states excluded); execute medoid first action",
                               latency_ms_per_step=276.4, baseline_latency_ms_per_step_b16=34.3, gpu_h=0.75, verdict="NULL")
F["global_cap"] = "SKIPPED: escape pushes are ordinary-sized; no threshold separates them from successful contact pushes"
v = _ld("intervention_cand8-probe_s42_400k_c3.json")
if v:
    F["cand8_log_only_vs_canonical_R1"] = dict(v["per_ckpt"]["s42_400k"], note="executes candidate 0 (baseline); validity check")
F["decision"] = dict(
    bottleneck="closed-loop covariate shift into wrong-side contact with UNSOLVED cubes, worst near the table edge: on the "
               "policy's own wrong-side states the model drives into the cube 16.4% (46% within 8 cm of the edge) vs 6.5% "
               "on expert wrong-side states (expert 6.2%); only 86/192000 demo windows cover unsolved-cube wrong-side "
               "contact within 8 cm of the edge",
    closed=["global movement cap (non-discriminative)", "K=8 medoid selection (null; bad push is the dominant mode)",
            "reweighting expert wrong-side windows (model already matches the expert there)"],
    next_experiment="on-policy corrective data (DAgger-style, privileged scripted corrector used ONLY to label states the "
                    "policy visits when it enters wrong-side contact with an unsolved cube), fine-tune 5k+5k vs ctl10k",
    cost_gpu_h=dict(per_seed_screen=2.0, three_seed_confirmation_incl_s44_control=7.5, remaining=round(20 - spend.spent(), 2)))
L["S5_failure_driven_control"] = F
# ---------------- corrective-teacher program (branch corrective-training) ----------------
tv = _ld("teacher_validation.json")
if tv:
    L["S6_corrective_teacher"] = dict(
        teacher="experiments/v2/corrective/teacher.py (v2; v1 kept as teacher_v1.py): ground-truth state machine "
                "RETREAT/PUSH/DISENGAGE/APPROACH/ORBIT, push point 4.5 cm behind the cube on the goal line, clearance "
                "radii 7.5/5.5/4.5 cm, push direction rotated (<=80 deg) when the push point is out of reach, never "
                "toward an edge; same action interface as the policy (a_z = 0); labels only, never deployed",
        trigger="unsolved cube (>4 cm), EE within 6 cm on its goal side (cos>0.3), cube <10 cm from the table edge",
        gate="fixed before results: escape <=5%, local correction (target within 4 cm at segment end, <=30 steps) >=70%, harm <=10%",
        validation=tv, scenario_sets=dict(validation_v1="V0,V1 (seeds 20272000-1)", validation_v2="V2,V3 (seeds 20272002-3)",
                                          collection_reserved="C0-C9 (seeds 20271000-9, not run)"),
        cpu_tests="experiments/v2/corrective/test_teacher.py (kinematic push model) 5/5",
        decision="GATE FAILED for v1 and v2 (local correction 57%) despite 0% escapes vs 23% policy-only -> no corrective "
                 "collection/training (pre-registered stop)",
        gpu_h=round(16.2903 - 16.0619, 4))
sv = _ld("short_validation.json")
if sv:
    L["S7_short_corrective_teacher"] = dict(
        hypothesis="NEW (not a relaxation of S6): shortened intervention = teacher v1 disengage -> reach push contact "
                   "behind the unsolved cube -> <=3 push steps -> hand back to EC-Diffuser",
        gates_fixed_before_results="G1 reach within 12 steps >= 70% of ALL triggered states; G2 escape in segment <= 5%; "
                                   "G3 harm <= 10%; G4 hybrid episode success > policy-only (paired, same 192 episodes)",
        scenario_sets="V4,V5 (seeds 20272004-5), fresh", result={k: v for k, v in sv.items() if k != "segments"},
        offline_gate_baselines=_ld("offline_gate.json"),
        decision="G1 FAILED (64.3% < 70%; 71% of feasible) -> STOP before collection/training as instructed; G2-G4 passed "
                 "(hybrid +7.8 pp is the privileged teacher rescuing, NOT a learned EC-Diffuser improvement)",
        gpu_h=round(16.4414 - 16.2903, 4))
json.dump(L, open(os.path.join(HERE, "results/ledger_v2.json"), "w"), indent=1)
print("wrote results/ledger_v2.json")
