#!/bin/bash
# Stage 1 (v2 program). Every GPU step goes through the fail-closed lease.
cd /home/jren313/EC-Diffuser-1; export LD_LIBRARY_PATH=/home/jren313/miniconda3/envs/ecdiffuser-linux/lib PYTHONPATH=/home/jren313/EC-Diffuser-1:/home/jren313/EC-Diffuser-1/diffuser
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; V=experiments/v2; L=$V/logs/chain_s1.log
log(){ echo "[$(date +%FT%T)] $*" >> $L; }
log "=== stage 1 start, spent $($PY $V/spend.py) ==="
# 0. state-first sanity: offline same-window comparison + closed-loop planner+inverse-dynamics
[ -f experiments/inverse/results/compare_joint.json ] || { $PY $V/leased_v2.py sf:offline "$PY experiments/inverse/compare_joint.py > $V/logs/compare_joint.txt 2>&1"; log "compare_joint rc=$?"; }
$PY $V/run_v2.py $V/plans/s0_statefirst_id.json >> $L 2>&1; log "state-first ID closed loop rc=$?"
# A. official-compatible baseline
for s in 42 43 44; do
  [ -f $V/results/official/canon_s${s}_nfe4.json ] && continue
  $PY $V/leased_v2.py official:s$s "$PY $V/official_eval.py --loadpath canon/seed$s --epoch 400000 --tag canon_s${s}_nfe4 --seeds 0,1,2 > $V/logs/official_s$s.txt 2>&1"; log "official s$s rc=$?"
done
# B. corrected (rendered-goal v3) baseline + matched control
$PY $V/run_v2.py $V/plans/s1_baseline_v3.json >> $L 2>&1; log "baseline v3 rc=$?"
# C. looped training (5k + 5k, mirrors ctl10k)
for spec in "pandapush_looped_seed42:looped:l2a:0.6" "pandapush_looped_seed42_ext:looped_ext:l2b:0.6" "pandapush_looped4_seed42:looped4:l4a:0.8" "pandapush_looped4_seed42_ext:looped4_ext:l4b:0.8"; do
  IFS=: read cfg pre tag cost <<< "$spec"
  $PY $V/train_v2.py --config config.$cfg --prefix $pre --tag $tag --cost $cost >> $L 2>&1; rc=$?; log "train $tag rc=$rc"
  [ $rc -ne 0 ] && { log "training failed/stopped; abort stage 1"; exit 1; }
done
# D. loop diagnostics
R=3C_dlp_adalnpint_randcolor_H5_T4_seed42
$PY $V/leased_v2.py diag:loops "$PY $V/loop_diag.py uwm_ctl_ext looped@1000 looped@2000 looped looped_ext looped4@1000 looped4@2000 looped4 looped4_ext > $V/logs/loop_diag.txt 2>&1"; log "loop_diag rc=$?"
# E. closed-loop screen
$PY $V/run_v2.py $V/plans/s1_looped_screen.json >> $L 2>&1; log "looped screen rc=$?"
log "=== STAGE 1 FINISHED, spent $($PY $V/spend.py) ==="
