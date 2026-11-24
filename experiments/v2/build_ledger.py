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
json.dump(L, open(os.path.join(HERE, "results/ledger_v2.json"), "w"), indent=1)
print("wrote results/ledger_v2.json")
