# EC-Diffuser v2 experiment inventory

Branch `corrective-learning-v2`, HEAD `0334c77`. Built read-only from `experiments/v2/{plans,results,pusht,corrective,feasibility,agentic}`, `logs/run.log`, `spend.py` and `git log`. Nothing was re-run. A field that is not in the records is written as "not recorded".

## Conventions

- **Status tags.**
  - OFFICIAL-REGISTERED: a gate or rule that was written down before the result, or an official-protocol baseline.
  - EXPLORATORY: a screen or follow-up with no registered threshold, or one explicitly labelled exploratory.
  - DESCRIPTIVE/CPU: a diagnostic or audit.
  - HYBRID-TEACHER: rollouts in which a privileged scripted or generated controller takes over. These are never learned-policy performance.
  - CLOSED-NO-RESULT: planned or registered, but not run, or stopped before any result.
- **PandaPush statistics.** The closed-loop metric is the corrected rendered-goal evaluator ("v3"), NFE4 Euler FP16.
  - Effects are paired differences `d` in percentage points with a 90% bootstrap CI, from paired McNemar tests.
  - The scenario sets E0, E1s, E2s, E3s and E4s hold 96 frozen scenarios each. R1 and R2 are two sampling-noise realizations.
  - c3 means 3 cubes, R1+R2, n=960. c4 means 4 cubes, R1, n=480.
- **PushT statistics.** Wilson 95% CI per arm; difference as an unpaired Newcombe 90% CI (GPU PhysX is not reproducible). Full-pose success = position ≤ 0.02 m and |yaw| ≤ 0.3 rad at step 150.
- **GPU-h.** Summed from `lease acquired`/`lease released` pairs in the v2 logs, deduplicated by (stage, acquire time), the same rule `spend.py` uses.
  - Program total is 43.003 GPU-h (`spend.py` prints 43.0028, and `SPEND_FLOOR.txt` is unchanged). The phase-3 ceiling is 46.44.
  - The values per branch below are my grouping of stage names.
- **Checkpoints.**
  - PandaPush: `data/panda_push/<prefix>/3C_dlp_adalnpint_randcolor_H5_T4_seed<k>/` (`state_final` unless noted).
  - PushT: `data/panda_push/<prefix>/PushT_1C_dlp_adalnpint_H5_T4_seed42/`.
  - Result paths are relative to `experiments/v2/`.
- **Shared control and scenario reuse (applies to all of groups 1 and 2).**
  - Every PandaPush closed-loop arm is scored on the same E0–E4s scenarios and noise keys, paired by episode.
  - The comparator for loopL2, loopL4, rope_t, rope2d_axial, rope2d_mixed, qknorm s42, corr3 s42, filt and pacond is the same single **ctl10k s42** evaluation from 2026-11-22. That is at least 9 arms against one control run, with no multiplicity correction.
  - The same E sets are reused across training seeds 42, 43 and 44.
  - Physics jitter alone flips about 12–18% of episode outcomes (see D-03).

---

## 1. PandaPush architecture and inference branches

| ID | Name | Date | Tag | Hypothesis (1 line) | Treatment vs control | Train seed / eval | GPU-h | Gate → outcome | Primary result (as recorded) |
|---|---|---|---|---|---|---|---|---|---|
| A-01 | Official-protocol baselines | 11-22 | OFFICIAL-REGISTERED (baseline, no gate) | reference level | canonical 400k, NFE4; descriptive, no comparison | train 42/43/44; official eval seeds 0,1,2 ×96 (same for all three) | 0.324 | — | pooled n=288: s42 0.868, s43 0.851, s44 0.865; CI not recorded |
| A-02 | v3 baselines + ctl10k | 11-22 | OFFICIAL-REGISTERED (baseline) | ctl10k (5k+5k continued training) ≈ canonical | ctl10k vs canonical s42 400k, matched | 42/43/44; c3 E0–E4s; ctl also c4 | 0.869 + 1.118 (ctl c3/c4) | — | c3: s42 0.890, s43 0.867, s44 0.891; ctl10k−s42 −0.21 [−2.40, 1.98]; ctl10k NFE4/6/8 0.888/0.896/0.887; ctl10k c4 0.700 |
| A-03 | State-first planner + inverse dynamics (sfid) | 11-23 | EXPLORATORY | ID on planned states can replace joint actions | ID head vs canonical s42 (same ckpt) | 42; c3 R1 n=480 | 0.165 | not recorded | 0.585 vs 0.902, −31.7 [−35.8, −27.5] |
| A-04 | Looped L2 (loopL2_10k) | 11-22 | EXPLORATORY (screen) | weight-tied looping improves closed loop at matched compute | looped 5k+5k vs ctl10k (matched training) | 42; c3, c4 R1 | 1.513 | no registered gate found | c3 −2.08 [−4.38, 0.10]; vs ctl NFE6 −2.92 [−5.21, −0.63]; c4 −3.75 [−8.33, 1.04] |
| A-05 | Looped L4 (loopL4_10k) | 11-22 | EXPLORATORY (screen) | as A-04 | as A-04 | 42; c3, c4 | 2.290 (+0.030 diag/latency, shared) | none found | c3 −1.88 [−4.17, 0.31]; vs ctl NFE6 −2.71 [−5.00, −0.42]; c4 +0.21 [−4.38, 4.58] |
| A-06 | Source-noise scale τ | 11-23 | EXPLORATORY (inference only) | smaller source noise (τ<1) helps | τ0.5 / τ0 vs τ1, same ckpt and draws | 42/43/44; c3 R1 | 0.641 | closed negative | pooled τ0.5 n=1440 −3.06 [−4.93, −1.18]; τ0 (s42 only) −10.21 [−13.75, −6.67] |
| A-07 | Temporal RoPE (rope_t) | 11-23 | EXPLORATORY (screen) | RoPE improves closed loop | warm start s42 400k, 5k+5k vs ctl10k | 42; c3, c4 R1 | 1.106 | none found | c3 −0.94 [−3.13, 1.15]; c4 −1.04 [−5.42, 3.33] |
| A-08 | 2D axial RoPE | 11-24 | EXPLORATORY | as A-07 | as A-07 | 42 | 1.125 | none found | c3 −1.88 [−4.17, 0.42]; c4 −2.50 [−6.88, 1.88] |
| A-09 | 2D mixed RoPE (+ c4 R2 follow-up) | 11-24 | EXPLORATORY | as A-07 | as A-07 | 42; c3, c4 R1+R2 | 1.370 (+0.156 ctl c4 R2) | none found | c3 −3.85 [−6.15, −1.56]; c4 R1 +4.58 [0.42, 8.96], R2 −1.67 [−6.04, 2.71], R1R2 +1.46 [−1.67, 4.58] |
| A-10 | QKNorm s42 | 11-24 | EXPLORATORY | as A-07 | as A-07 | 42 | 1.114 | none found | c3 +1.46 [−0.63, 3.54]; c4 +0.63 [−3.75, 5.21] |
| A-11 | QKNorm s43 replication | 11-24 | OFFICIAL-REGISTERED (rule in ledger S4) | QKNorm gain replicates | qknorm_s43 vs ctl10k_s43 (both newly trained) | 43; c3, c4 | 2.992 (incl. 0.27 lost to disk-full crash) | keep only if pooled s42+s43 c3 diff >0 with CI excluding 0 → **CLOSED (not replicated)** | s43 c3 −2.19 [−4.48, 0.21]; pooled c3 n=1920 −0.36 [−1.93, 1.20]; pooled c4 −0.83 [−3.96, 2.19] |
| A-12 | K=8 medoid selection (med8) | 11-24 | EXPLORATORY | consensus plan avoids bad pushes | medoid of 8 candidates vs canonical s42 (candidate 0 = base noise) | 42; c3 | 0.762 (incl. pilot) | verdict NULL | −0.73 [−3.02, 1.46]; 276 ms/step vs 34 |
| A-13 | cand8 log-only validity check | 11-24 | EXPLORATORY | executes candidate 0 = baseline | vs canonical | 42; E0–E2s R1 n=288 | 0.229 | validity check | −1.04 [−4.86, 2.78] |
| A-14 | Global movement cap | 11-24 | CLOSED-NO-RESULT | capping push size stops ejections | — | — | 0 | SKIPPED: not discriminative on CPU (`cap_discrimination.json`) | none |
| A-15 | Previous-action conditioning (pacond) | 11-26 | EXPLORATORY (branch closed) | conditioning on a_{t-1} reduces dithering | zero-init MLP on the commanded a_{t-1} vs ctl10k (matched 5k+5k) | 42; c3, c4 | 1.043 | no numeric gate; **CLOSED** (`closed_branches.json`) | c3 −2.29 [−4.58, −0.10] p=0.105; off-table +2.29 [0.42, 4.17]; c4 −0.21 [−4.58, 4.17] |

**Paths, commits and caveats (group 1)**

- **A-01.**
  - Checkpoints: `canon/seed4{2,3,4}/state_400000.pt`.
  - Results: `results/official/canon_s4{2,3,4}_nfe4.json`; `ledger_v2.json` `baseline.official_protocol`.
  - Commit: f014878.
  - Caveat: no CI is recorded. The per-eval-seed spread is 0.79–0.91.
- **A-02.**
  - Checkpoints: as A-01, plus `uwm_ctl_ext/..._seed42`. ctl10k s42 was trained in an earlier program, so its training is not in the v2 leases.
  - Results: `ledger_v2.json` `baseline`, `C_closed_loop_vs_ctl10k`.
  - Commit: f014878.
  - Caveat: the ledger notes that the old v2 evaluator scored the intended goal, and goal construction displaces a cube in about 19% of episodes. This is why the "v3" evaluator was introduced.
- **A-03.**
  - Results: `ledger_v2.json` `A_state_first`.
  - Commit: f014878.
  - Caveat: in the offline comparison the joint model saw the held-out episodes in training and the ID/BC models did not (recorded).
- **A-04, A-05.**
  - Checkpoints: `looped_ext/`, `looped4_ext/`; stage-1 legs `looped/`, `looped4/`.
  - Results: `ledger_v2.json` `C_closed_loop_vs_ctl10k`, `E_compute`, `loop_diag_final_ckpts`; `results/latency_looped.json`; `results/loop_diag_*.json`.
  - Commits: f014878 (implementation ea99165).
  - Caveat: the NFE6/NFE8 rows compare loop@NFE4 against ctl@NFE6/8 as a compute match. The per-set effects are heterogeneous, with E3s at −6 to −8 pp.
- **A-06.**
  - Results: `ledger_v2.json` `S2_noise_scale`.
  - Commits: f56a223, 3ec966f.
  - Caveat: plan `s2_noise_tau.json` was trimmed after the τ0 s42 result (see `logs/chain_s2.log`). The τ0 run on s43/s44 and the `tauR2` group were **never run** and replaced by `s2b`. τ=0 is a degenerate deterministic ODE (recorded).
- **A-07 to A-10.**
  - Checkpoints: `attn_{rope_t,rope2d_axial,rope2d_mixed,qknorm}_ext/..._seed42`.
  - Results: `ledger_v2.json` `S3_attention_arms_vs_ctl10k`, `S3_offline_flow_after_training`, `S3_latency`; `results/attn_flow.json`; `results/latency_attn.json`.
  - Commits: f56a223, 3ec966f, d378e45, eafc96c.
  - Caveat: the rope2d_mixed c4 R1 "gain" did not survive R2. The peak memory in `S3_latency` is contaminated (recorded).
- **A-11.**
  - Checkpoints: `attn_qknorm_ext/..._seed43`, `uwm_ctl_ext/..._seed43`.
  - Results: `ledger_v2.json` `S4_qknorm_seed43_replication`.
  - Commit: eafc96c.
  - Caveat: ctl10k_s43 is reused later as the control for corr3 s43 (B-08).
- **A-12, A-13.**
  - Results: `results/intervention_med8_s42_400k_c3.json`, `results/intervention_cand8-probe_s42_400k_c3.json`; `ledger_v2.json` `S5_failure_driven_control`.
  - Commit: 1c8308e.
  - Caveat: the comparator is canonical s42 (A-02), not ctl10k.
- **A-15.**
  - Checkpoints: `pacond_ext/..._seed42`.
  - Results: `results/cl_pacond_vs_ctl10k_c{3,4}.json`, `results/closed_branches.json`.
  - Commits: cd158b9 (implementation), e55cff3 (result), ecc7e33 (closed).
  - Caveat: it conditions on the commanded action, not the achieved motion. Reopening requires the achieved-motion evidence described in D-11.

---

## 2. PandaPush corrective and teacher branches

All teacher-on rollouts below are **HYBRID-TEACHER** (privileged controller acting). Hybrid success numbers are teacher rescue, not learned-policy results.

| ID | Name | Date | Tag | Hypothesis | Treatment vs control | Seeds / eval sets | GPU-h | Gate → outcome | Primary result |
|---|---|---|---|---|---|---|---|---|---|
| B-01 | S6 full corrective teacher v1/v2 | 11-24 | HYBRID-TEACHER; OFFICIAL-REGISTERED gate | scripted ground-truth teacher gives usable corrections | teacher-on vs policy-only (unpaired runs) | canonical s42; V0,V1 (v1), V2,V3 (v2) | 0.228 | escape ≤5%, local correction ≥70%, harm ≤10% → **FAIL** (both versions) | local correction (feasible) 0.574 (v1), 0.566 (v2); escape 0 vs 23% for policy-only |
| B-02 | corr (s8, `corr_v1`) student | — | CLOSED-NO-RESULT | — | plan `s8_corr_s42.json` | — | 0 | pre-registered stop after B-01 failed | no checkpoint, no lease |
| B-03 | S7 short teacher (v1 disengage → reach → ≤3 pushes) | 11-24 | HYBRID-TEACHER; registered gate | shortened intervention is feasible | hybrid vs policy-only, same 192 paired episodes | V4,V5 | 0.151 | G1 reach ≥70% → **FAIL** 0.643 (G2–G4 pass) → STOP | hybrid +7.81 [3.65, 11.98] n=192 (teacher rescue) |
| B-04 | Teacher v3 development + frozen validation | 11-25 | HYBRID-TEACHER; OFFICIAL-REGISTERED (`gates_v3.json`) | geometric pure-pursuit planner gives consistent labels | v3 on vs off | dev V0–V3 (3 iterations, 2 amendments); frozen W0,W1 once | 0.461 dev + 0.131 frozen | G1–G6 on W0/W1 → **PASS** | reach12 0.778, escape 0, harm 0.032, safe 0.952; hybrid +10.94 [6.77, 15.10] n=192 |
| B-05 | v3 on W2/W3 (fv3w) and gen1 round 0 on W2/W3 | 11-25 | HYBRID-TEACHER | (reference for the generated controller) | v3 or gen r0 vs policy-only | W2,W3 | 0.148 + 0.058 | G1 → **FAIL** for both (v3 0.684, gen r0 0.656) | hybrid v3 +3.65 [−1.04, 8.33]; gen r0 +8.33 [4.17, 12.50] |
| B-06 | gen1 round 1 W4–W7 confirmation | 11-26 | HYBRID-TEACHER; OFFICIAL-REGISTERED (`agentic/gates_gen2.json`) | one agent revision passes the data-collection gates | gen r1, gen r0 and v3 vs policy-only on identical scenarios | dev feedback V0–V3 (dg1); confirm W4–W7 once | 0.084 + 0.338 | gen r1 **PASS** (P1 ≥0.60 etc.); gen r0 FAIL; v3 PASS own gates | gen r1 P1 0.659 [0.587, 0.724]; hybrid +3.39 [0.0, 6.77] n=384; v3 P1 0.748 |
| B-07 | corr3 s42 student | 11-25 | OFFICIAL-REGISTERED (offline gate in `gates_v3.json`); closed loop has no success threshold | on-policy v3 corrections at risk states reduce wrong-side pushing | corr3 (canonical s42 + 4.9% corrective windows, ×2) vs ctl10k, matched 5k+5k | 42; buffer T00–T31 (972 triggers, 600 kept); c3, c4 | 1.577 collection + 1.729 | offline student gate → **PASS** (near-edge P(into) 0.475 → 0.342) | c3 +1.15 [−0.94, 3.23]; off-table −3.75 [−5.42, −2.08]; c4 +3.13 [−1.25, 7.50]; c4 off-table −11.46 [−14.58, −8.33] |
| B-08 | corr3 s43/s44 replication + 3-seed pool | 11-26 | EXPLORATORY (plans `s12_*`; no written success threshold found) | corr3 effect replicates across seeds | corr3_s4x vs ctl10k_s4x (ctl s44 trained here; ctl s43 from A-11) | 43/44; same E sets as s42 | 1.027 + 1.045 + 1.076 (ctl s44) | — | pooled c3 n=2880: +1.18 [−0.07, 2.40]; off-table −3.51 [−4.48, −2.53]; pooled c4 n=1440 +3.82 [1.32, 6.32]; c4 off-table −10.21 [−12.08, −8.33] |
| B-09 | Demonstration filtering (filt) | 11-25 | EXPLORATORY (control) | removing failed or off-table demos explains corr3 | 1948/2000 demos (52 dropped) vs ctl10k, matched | 42; c3, c4 | 1.042 | none; recorded "null" | c3 −1.04 [−3.23, 1.15]; off-table +0.52 [−1.46, 2.50]; c4 +2.08 [−2.29, 6.67] |
| B-10 | corr3q8 / corr3q16 (data efficiency), corrU (uniform trigger) | — | CLOSED-NO-RESULT | dose and trigger targeting | plans `s11_*`, `s13_corrU_s42.json`; q8/q16 buffers built | — | 0 | deferred (cd158b9); `gates_corr4.json` forbids scaling runs | no checkpoint, no lease |
| B-11 | corr4 (round-2 near-edge detour corrections) | 11-26 | OFFICIAL-REGISTERED (`gates_corr4.json` + amendment 1) | on-policy corrections on corr3's own states fix hover failures | corr4 vs corr3 vs ctl10k; buffer matched exactly (5112×2 teacher windows) | 42; collection C00–C31 with corr3 student + gen r1 | 0.674 collection + 0.712 train/OG (+0.356 post-hoc diag) | offline gate → **FAIL** (near-edge 0.365 > 0.362; hover cos 0.014 < 0.1005) → STOP, no closed loop | H1–H4 never tested |
| B-12 | hov (hover-triggered corrections) stage F | 11-26 | OFFICIAL-REGISTERED (`gates_hov.json`) | targeting stalled hover states supplies the missing corrections | teacher-on (gen r1 or v3) vs teacher-off (unpaired) | corr3 s42; H00–H03 | 0.299 | TG1 events ≥80 → **FAIL** (71); HG1 kept ≥0.35 → **FAIL** (0.163 / 0.193) → STOP | no collection, no student; plan `s16_hov_s42.json` never run |
| B-13 | Hover route closure (`agentic/gates_hover_gen.json`) | 11-26 | CLOSED-NO-RESULT (DESCRIPTIVE) | a generated hover controller | registered, generator round not run | H00–H03 traces (+ hvz) | (in B-12) | closed: kinematic dead zone at x < −0.17 makes C2 unreachable | 58/71 hover events at the base edge; corr3 trapped-cube failures 45% vs ctl10k 20% |
| B-14 | prv (prevention supervision) stage F | 11-26 | OFFICIAL-REGISTERED (`gates_prev.json`) | correcting at the last recoverable state prevents dead-zone entry | v3m on vs off (unpaired) | corr3 s42; P00–P07 | 0.336 | PG2/PG3/PG5 → **FAIL** → STOP | irreversible rate 0.107 vs 0.123, −0.016 [−0.072, 0.039]; kept 0.10; 163/216 declined |
| B-15 | prv2 (corrected contact model) dev rollout | 11-26 | OFFICIAL-REGISTERED (`gates_prev2.json`) | shared 4.5 cm contact model removes the declines | v3m2 + trigger v2, dev only | PD00–PD03; PF00–PF15 never run | 0.086 | DV1 declined ≤0.25 → **FAIL** 0.44 → STOP; prevention **CLOSED** | declined 29/66; reached push 0.79 |

**Paths, commits and caveats (group 2)**

- **B-01.**
  - Results: `results/teacher_validation.json`; `ledger_v2.json` `S6_corrective_teacher`.
  - Commit: cb2b648.
- **B-03.**
  - Results: `results/short_validation.json`; `ledger_v2.json` `S7`.
  - Commit: a525dbb.
  - Caveat: the ledger states that the +7.8 pp is privileged rescue, not a learned improvement.
- **B-04.**
  - Results: `results/dev_v3*.json`, `results/frozen_v3.json`; `corrective/gates_v3.json`.
  - Commits: 85e10f5, a48dd58.
  - Caveat: the development bound was raised from 2 to 3 iterations, and the trigger was changed to on-table only, both before frozen validation (amendments recorded). **The pass did not replicate on W2/W3 (B-05). It passed again on W4–W7 (B-06).**
- **B-05.**
  - Results: `results/frozen_v3_W23.json`, `results/frozen_gen1.json`.
  - Commit: b68e7ca.
- **B-06.**
  - Results: `results/confirm_gen2_W47.json`; `results/corrective/cw47*`.
  - Commits: 72c578c, e55cff3.
  - Caveat: the generator received development feedback, so this is not zero-shot. The hybrid CI lower bound is exactly 0.0 (the gate was only d>0). gen r1 was selected by rule even though v3 had the higher P1.
- **B-07.**
  - Checkpoints: `corr3_ext/..._seed42` (leg a in `corr3/`).
  - Results: `results/offline_gate.json`, `results/cl_corr3_vs_ctl10k_c{3,4}.json`, `results/cl_corr3_vs_canon_c3.json`, `results/corrective/corr3_manifest.json`, `results/audit_windows_corr3.json`.
  - Commits: a48dd58, 0902e7e, cd158b9.
  - Caveat: the success gain is not significant at c3. The robust effect is fewer off-table episodes. Only 66% of the kept segments physically verify (D-08).
- **B-08.**
  - Checkpoints: `corr3_ext/..._seed4{3,4}`, `uwm_ctl_ext/..._seed4{3,4}`.
  - Results: `results/cl_corr3_vs_ctl_s4{3,4}_c{3,4}.json`, `results/cl_corr3_vs_ctl_pooled3.json`, `results/corr3_seed_heterogeneity.json`.
  - Commit: 72c578c.
  - Caveat: **one corrective buffer, collected with the canonical s42 policy, is reused for all three seeds** (config docstring). Only the warm start, `flow/..._seed4x/state_400000`, differs. The c4 pooled gain depends on s44: leaving s44 out gives +1.98 [−1.0, 5.0].
- **B-09.**
  - Checkpoints: `filt_ext/..._seed42`.
  - Results: `results/cl_filt_vs_ctl10k_c{3,4}.json`, `results/filt_manifest.json`.
  - Commits: 0902e7e, 02cc3d9.
- **B-10.**
  - Results: `results/corrective/corr3_q{8,16}_manifest.json` (buffers only).
  - Configs: `diffuser/config/pandapush_corr3q*`.
- **B-11.**
  - Checkpoints: `corr4_ext/..._seed42`.
  - Results: `results/corr4_offline_decision.json`, `results/corr4_offline_failure.json`, `results/corr4_offline_diagnosis.json`, `results/corr4_data_record.json`, `results/audit_windows_corr4.json`, `results/offline_fit.json`.
  - Commits: 02cc3d9, c85b1d7, 70fc4ef, de4c968, 3d6b111, 942e46b.
  - Caveat: corr4 confounds quality filtering with new states (recorded). The follow-up control corr4q was never run.
- **B-12, B-13.**
  - Results: `results/hover_feasibility.json`, `results/hover_teacher_diag.json`, `results/ee_response_curve.json`, `results/hover_route_closure.json`.
  - Commits: b76b30c, 7ef5b90, 9f6d7a8, 2fd2361.
- **B-14, B-15.**
  - Results: `results/prevention_feasibility.json`, `results/prevention_stage.json`, `results/prevention2_dev_cpu.json`, `results/prevention2_devrollout.json`.
  - Commits: e7500cd, 89b1c93, 15c3bf6, eea39c9.
  - Caveat: the prv failure was an analyst-introduced 4 cm vs 4.5 cm inconsistency (post hoc). The recorded opportunity ceiling is about 4 points of 3-cube success.

---

## 3. Diagnostics

| ID | Name | Date | Tag | Question | Data | GPU-h | Outcome / headline | Results; commit |
|---|---|---|---|---|---|---|---|---|
| D-01 | Failure taxonomy (S2) | 11-23 | DESCRIPTIVE/CPU | how the v3-baseline episodes fail | 2880 eps, 339 fails | 0 | stalled 78.5% of failures; failures cluster by scenario | `ledger_v2.json` `S2_failure_modes`, `results/failure_modes.json`; f56a223 |
| D-02 | Attention diagnostics + warm-start perturbation (S3) | 11-23 | DESCRIPTIVE/CPU | attention pathology? | canonical s42 | 0 | per-layer statistics only, no verdict recorded in v2; rope_t perturbs the warm start most (act0 L1 0.70) | `results/attn_diag.json`, `ledger_v2.json` `S3_attn_diag`; f56a223 |
| D-03 | Determinism and rerun probe (S5) | 11-24 | DESCRIPTIVE (GPU) | can the same noise reproduce an outcome? | s42, E0–E2s R1/R2, E0 rerun | 0.249 | first divergence is goal-construction PhysX; rerun flips 11/96; R1 vs R2 flip 0.163 | `ledger_v2.json` `S5.determinism`, `results/ejection_probe.json`; 7057ad3, 1c8308e |
| D-04 | Ejection, escape, matched-pair, candidate-availability and wrong-side shift analyses | 11-24 | DESCRIPTIVE/CPU | the failure bottleneck | probe logs + demos | 0 | bottleneck = covariate shift into wrong-side contact near the edge (policy P(into) 16.4% vs expert 6.5%) | `results/{failure_events_*,escape_*,matched_pairs,candidate_availability,ws_shift,offline_ws_check,data_audit,recovery_demo}.json`; 1c8308e, 35b4a90 |
| D-05 | DLP representation probe | 11-25 | DESCRIPTIVE/CPU | are risk states decodable from DLP? | V0–V3 train / V4–V5 test | 0 | wrong-side AUROC 0.84 (GT-state MLP 0.83) | `results/repr_probe.json`; 85e10f5 |
| D-06 | Force / proprioception probe + ablation | 11-25 | DESCRIPTIVE/CPU | does a contact signal add information? | V/W sets | 0 | information gain is mostly motion/action history; force-like residual weakest; no force model trained | `results/proprio_probe.json`, `results/proprio_ablation.json`, `results/force_information_summary.json`; 0902e7e, cd158b9 |
| D-07 | D0–D7 contact diagnostic (corr3 vs ctl10k, teacher off) | 11-25 | DESCRIPTIVE (GPU) | what corr3's new failures are | 768 paired eps | 0.361 | success +1.43 [−1.04, 3.91]; off-table −4.04 [−5.86, −2.21]; corr3 bottleneck = goal-side hover at near-edge cubes | `results/diag_contact_D*.json`, `results/stage6_decision.json`; b68e7ca |
| D-08 | corr3 segment verification / coverage | 11-26 | DESCRIPTIVE/CPU | are the kept corrections physically productive? | 600 corr3 segments | 0 | verified 0.66 | `results/corr3_segment_verification.json`, `results/corr3_coverage.json`; 02cc3d9 |
| D-09 | corr4 fit / offline diagnosis (post hoc) | 11-26 | DESCRIPTIVE (GPU) | why corr4 failed its offline gate | corr4/corr3/ctl10k dumps | 0.356 | corrections sampled at ~8 cm edge distance vs hover at ~4 cm; dose 2.45% | `results/offline_fit.json`, `results/corr4_offline_diagnosis.json`, `results/offline_hover.json`; b76b30c, 942e46b |
| D-10 | Prevention feasibility (dev data) | 11-26 | DESCRIPTIVE/CPU | are the trapped cubes recoverable earlier? | D0–D7, H00–H03 | 0 | 100% recoverable earlier; corr3 35/80 failures end with an unrecoverable cube | `results/prevention_feasibility.json`; e7500cd |
| D-11 | Action-feasibility analysis | 11-26 | DESCRIPTIVE/CPU (pre-registered criteria, `feasibility/gates_actfeas.json`) | is non-execution predictable from deployable inputs, and does history add? | PandaPush 2688 policy eps; PushT 256 expert eps | 0 | T1 reliable (PandaPush VMA AUROC 0.966 [0.960, 0.970]; PushT 0.931 [0.895, 0.955]); history increment criterion ≥0.02 **NOT met**; T3 not actionable (PandaPush) / unreliable (PushT) | `results/action_feasibility.json`, `logs/actfeas_*.txt`; 15c3bf6 (prereg), 823a0b3 |
| D-12 | fp150 policy diagnostics (orientation probes, goal-yaw sensitivity, rotation audit, success detection) | 11-27 | DESCRIPTIVE/CPU | why the fp150 baseline does not rotate | frozen fp150 ckpt; seeds 9870/9990 | 0 | yaw decodable (probe median 0.031–0.036 rad); policy rotations toward goal 53% vs expert 97.5%; contact follows a habit that is not goal-conditioned (0.789 when they disagree) | `pusht/results/diag_{orientation_probe,orientation_probe_tf,goal_sensitivity,rotation_audit,rotation_supervision,success_detect}.json`; 378b6f1 |
| D-13 | Goal-conditioning probes of the action token | 11-27 | DESCRIPTIVE/CPU | does goal orientation reach the action read-out? | base, rotarm, rpaux, rpctl | 0 | base: rel_xy R² 0.85, rel_yaw sign 0.54, goal yaw median 0.91 rad | `pusht/results/diag_conditioning_*.json`; 663452c |
| D-14 | Loop exit diagnostics | 11-22 | DESCRIPTIVE (GPU) | do later loop exits help? | looped / looped4 ckpts | (in A-05) | action L1 grows with exit depth beyond the trained loop count | `ledger_v2.json` `loop_diag_final_ckpts`; f014878 |

Caveats:
- D-11 PushT uses expert rollouts, not a learned policy (recorded limitation).
- D-07 and D-10 data (D0–D7) were later reused for hov and prv trigger design and calibration. They were never used for gates.

---

## 4. PushT benchmark construction

| ID | Name | Date | Tag | Hypothesis / question | Seeds | GPU-h | Gate → outcome | Primary result |
|---|---|---|---|---|---|---|---|---|
| P-01 | Readiness/audit + pretrained 3T checkpoint full-pose eval | 11-25/26 | DESCRIPTIVE | can the existing PushT model be used for full pose? | eval seeds 0,1,2 ×96 | 0.201 | — | pretrained `PushT_3C_dlp_pintlarge` 1.1M: legacy 0.212, **full-pose 0/288** |
| P-02 | Goal-yaw audit + goal sweep sim check | 11-26 | DESCRIPTIVE (CPU + 6 s GPU) | why goal yaw shifts | 16 envs × 3 seeds | 0.002 | — | arm move-back sweep displaces the goal T in 9/48 envs |
| P-03 | goalfix round 1 (`goalArmPark`, off-table park) | 11-26 | OFFICIAL-REGISTERED (`gates_goalfix.json`) | parking objects during the sweep fixes goal construction | 9101–9108; gate 9200 (T=100) | 0.179 | **FAIL**: A1, A2, E, R1, R3 fail; B1–D3 pass | expert E 99/128 = 0.773 [0.694, 0.837] |
| P-04 | goalfix round 2 (`'raised'` park) + `pusht1T_fp150` | 11-26 | OFFICIAL-REGISTERED (`gates_goalfix2.json`) | collision-free raised park | 9601–9608, grid 9650, gate 9700 | 0.220 | construction G1–G3/C/B/D/P1 **PASS**; expert E **FAIL** | 101/128 = 0.789 [0.711, 0.851] at step 150 |
| P-05 | Expert r1 | 11-26 | OFFICIAL-REGISTERED (`gates_expert_r1.json`) | push escalation + workspace limit fixes stalls | 9800 | 0.121 | ≥0.80 → **FAIL** → STOP | 97/128 = 0.758 [0.677, 0.824] |
| P-06 | Expert r2 (final revision) | 11-26 | OFFICIAL-REGISTERED (`gates_expert_r2.json`) | multi-push planner + graded workspace | dev 9850/9851; val 9870 | 0.340 | ≥0.80 → **PASS** | 110/128 = 0.859 [0.789, 0.909] |
| P-07 | fp150 dataset (`fp150_r2_2000`) | 11-26/27 | OFFICIAL-REGISTERED (collection rule in P-06) | — | 9900, 2000 eps × 150 | 1.530 | checks pass except the literal no-teleport proxy (3/300k steps 0.121–0.126 m > 0.12) | full-pose 1646/2000 = 0.823 [0.806, 0.839]; base-side goals 0.587 |

**Paths, commits and caveats (group 4)**

- **P-01.**
  - Results: `pusht/readiness.json`, `pusht/audit.json`, `pusht/results/pusht3T_c3.json`.
  - Commits: 85e10f5, e55cff3.
- **P-02.**
  - Results: `pusht/results/goal_yaw_audit.json`, `pusht/results/goal_sweep_check.npz`.
  - Commits: 44417ef, e9dcdbf.
- **P-03.**
  - Results: `pusht/results/goalfix_validation.json`, `pusht/results/goal_construction_audit_other.json`.
  - Commit: 0625923.
  - Caveat: R3 passes in the supplementary comparison against a second flag-off run (report only). Unmodified HEAD is not reproducible across processes.
- **P-04.**
  - Results: `pusht/results/goalfix2_validation.json`, `pusht/results/diag_gate128.json`.
  - Commit: d9260bc.
- **P-05, P-06.**
  - Results: `pusht/results/expert_r1_validation.json`, `pusht/results/expert_r1_dev.json`, `pusht/results/expert_r2_validation.json`.
  - Commits: 063895a, 84e30e0.
  - Caveat: three expert gates failed before r2 passed (0.773, 0.789, 0.758). r2 is the declared final revision. On base-side goals r2 reaches only 0.675.
- **P-07.**
  - Results: `pusht/results/fp150_dataset_record.json` (`all_checks_pass: false`, literal check documented as OSC overshoot).
  - Commits: 84e30e0, 1be2a8a.
  - Caveat: the 354 failed demonstrations are kept with hindsight goals.

---

## 5. PushT learned-policy experiments

| ID | Name | Date | Tag | Hypothesis | Treatment vs control | Train seed / eval | GPU-h | Gate → outcome | Primary result |
|---|---|---|---|---|---|---|---|---|---|
| L-01 | fp150 baseline (EC-Diffuser flow, 500k from scratch) | 11-27 | OFFICIAL-REGISTERED (`gates_fp150_baseline.json`); frozen | clean full-pose baseline | none (single arm); expert reference unpaired | 42 (dataloader 20261127); headline 9990 n=256; curve 9980 n=128 | 8.240 (train 7.995 incl. ~0.74 recomputed) | one headline evaluation → reported | **69/256 = 0.270 [0.219, 0.327]**; curve 100k–400k 0.023 / 0.125 / 0.188 / 0.305 |
| L-02 | fp150_rot (rotation-window oversampling, K=7) | 11-27 | OFFICIAL-REGISTERED (`gates_fp150_rot.json`) | 4.9% → 26.3% rotation windows improves goal-directed rotation | rot vs ctl: both 50k from the frozen baseline, same seeds; only `window_repeats_path` differs | 42 (dataloader 20261128); offline states 9870; closed-loop seed 9985 reserved, unused | 1.456 | O1 0.788 pass, O2 1.012 pass, **O3 1.192 > 1.10 FAIL** → STOP | no registered closed loop |
| L-03 | fp150_rot exploratory closed loop | 11-27 | EXPLORATORY (`plan_fp150_rot_explore.json`, recorded before rollouts) | (R1/R2 decide a balanced arm) | same two arms | seed 9975, n=384/arm, same nominal scenarios | 0.214 | R1 **FAIL**, R2 **FAIL** → hypothesis **CLOSED** | success 135/384 = 0.352 vs 125/384 = 0.326, +0.026 [−0.030, 0.082]; toward-goal 0.542 vs 0.560 |
| L-04 | fp150_relpose (relative-pose aux head, w=0.1 vs 0.0) | 11-27 | OFFICIAL-REGISTERED (`gates_fp150_relpose.json`; proposal `proposal_fp150_relpose_aux.json`) | supervising the action token with relative pose improves goal-directed rotation | rpaux vs rpctl: identical code and head, weight 0.0; 50k from the frozen baseline | 42 (dataloader 20261129); offline 9870; closed-loop seed 9965 reserved, unused | 1.476 (incl. smoke 0.005) | **G0 PASS** 0.951 (ctl 0.508); **G1a FAIL** +0.032 (<+0.08); **G1b FAIL** +0.045 (<+0.05); **G2 FAIL** 1.177; **G3 FAIL** 1.191 → STOP | no closed loop |

**Paths, commits and caveats (group 5)**

- **L-01.**
  - Checkpoints: `pusht_fp150/.../state_{0,100000..400000,final}.pt` (sha256 in `pusht/results/fp150_baseline_freeze.json`).
  - Results: `pusht/results/fp150_baseline.json`.
  - Commits: 880a0e9, 09f5876, e102579, a386186, 6707cb2.
  - Caveat: training was killed at ~351k and resumed exactly from state_300000 (verified). The 400k curve point (0.305, seed 9980) is not comparable to the headline (seed 9990). Translation is learned but rotation is not (median final yaw error 1.62 rad).
- **L-02.**
  - Checkpoints: `pusht_fp150_ctl/`, `pusht_fp150_rot/`.
  - Results: `pusht/results/fp150_rot_offline.json`, `pusht/results/fp150_rotation_repeats_record.json`.
  - Commits: 015a158, 9b71470, 87648d3.
  - Caveat: the control is matched continued training, never the 500k baseline. Single training seed.
- **L-03.**
  - Results: `pusht/results/fp150_rot_explore_9975.json`.
  - Commits: c4a320d, c79cce0.
  - Caveat: the arms are unpaired. Secondary results: final yaw error 0.90 vs 1.57 rad (boot90 [−1.12, −0.005]) and within 5 cm 0.826 vs 0.875 (−0.050 [−0.092, −0.007]). These are exploratory only.
- **L-04.**
  - Checkpoints: `pusht_fp150_rpaux/`, `pusht_fp150_rpctl/`.
  - Results: `pusht/results/fp150_relpose_gates.json`, `pusht/results/fp150_relpose_offline.json`, `pusht/results/fp150_relpose_audit.json` (A1–A4 pass), `pusht/results/fp150_relpose_targets_record.json`.
  - Commits: 663452c, cbb6244, 0334c77.
  - Caveat: the representation changed (G0) but behaviour did not, and moving and idle action error worsened by 18–19%.

---

## Discrepancies and record issues found

1. **`results/ledger_v2.json` is stale.** It records `gpu_h_spent` 16.441 and `gpu_h_cap` 20.0 and stops at S7. The lease total is now 43.003 against a 46.44 ceiling. corr3 and every later branch exists only in separate result files, not in the ledger.
2. **Teacher v3 frozen pass vs later sets.** `frozen_v3.json` (W0/W1, the registered single evaluation) passes. The same frozen teacher fails G1 on W2/W3 (`frozen_v3_W23.json`, reach12 0.684) and passes again on W4–W7 (0.780). This is not a contradiction of the gate, but the B-07 corr3 labels come from a teacher whose G1 pass is set-dependent.
3. **`pusht/results/fp150_relpose_offline.json` has a stale note.** Its `note` field reads "Offline validation of gates_fp150_rot.json" (the script was reused). Its numbers are the rpctl/rpaux arms and agree with `fp150_relpose_gates.json` (G2 0.2769/0.2353 = 1.177; G3 0.0707/0.0594 = 1.19).
4. **`fp150_dataset_record.json` has an ambiguous field.** `collection.expert_sha256` holds the **original** expert hash (512c57a1…) next to `expert: "r2"` and a separate `expert_r2_sha256`. The label is ambiguous; r2 subclasses r1, which subclasses the original. `all_checks_pass` is false, which `gates_fp150_baseline.json` documents as the accepted literal no-teleport deviation.
5. **Plans that never ran.** Plans exist for `s8_corr_s42`, `s11_corr3q8/q16_s42`, `s13_corrU_s42`, `s16_hov_s42` and `s17_prv_s42`, but none has a lease, checkpoint directory or closed-loop result. Their stopping points are recorded in gates or commits. The `s2_noise_tau.json` groups for τ0 on s43/s44 and `tauR2` were also replaced mid-run by `s2b` (log only, not in the ledger).
6. **corr3 seed replication shares one buffer.** All three seeds use one corrective buffer collected on canonical s42 states. The pooled 3-seed CIs therefore do not include data-collection variance. The ctl10k_s43 control is shared with the QKNorm replication (A-11).
7. **One control evaluation for many arms.** The ctl10k s42 evaluation is the comparator for at least 9 arms, and no correction for multiple comparisons is recorded anywhere.
8. **No discrepancy found** between `closed_branches.json`, commit messages and result files for pacond, prevention, fp150_rot and fp150_relpose. The quoted values agree to the recorded precision. The corr4 offline-gate miss (0.3648 vs threshold 0.362) is stated consistently as "+0.023 > 0.02" and as "0.003 beyond the margin".

---

## Metadata corrections (2026-11-28)

These are recorded in `results/metadata_corrections_2026-11-28.json`. No historical value or outcome changed.
- **`results/ledger_v2.json`:** the 16.441 GPU-h it shows is the phase-1/2 ledger, frozen at the phase-3 floor (16.4414). The authoritative total is the spend log, currently 43.0028.
- **`pusht/results/fp150_dataset_record.json`:** `expert_sha256` is the hash of the base module `fullpose_expert.py`. The generating expert is r2, recorded as `expert_r2_sha256`.
- **`pusht/results/fp150_relpose_offline.json`:** its `note` field is the reused checker docstring. The file holds the fp150_relpose offline record, not an fp150_rot result.
