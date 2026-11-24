#!/bin/bash
# Stage 4: seed-43 replication of QKNorm (the only arm positive on 3-cube at s42) with its own matched control.
# Pre-registered rule: keep QKNorm only if the pooled s42+s43 3-cube paired difference is > 0 with 90% CI excluding 0.
cd /home/jren313/EC-Diffuser-1; export LD_LIBRARY_PATH=/home/jren313/miniconda3/envs/ecdiffuser-linux/lib PYTHONPATH=/home/jren313/EC-Diffuser-1:/home/jren313/EC-Diffuser-1/diffuser
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; V=experiments/v2; L=$V/logs/chain_s4.log
log() { echo "[$(date +%FT%T)] $*" >> $L; }
log "=== stage 4 start, spent $($PY $V/spend.py) ==="
for spec in "uwm_ctl_seed43:uwm_ctl:ctl_s43" "uwm_ctl_seed43_ext:uwm_ctl_ext:ctl_s43_ext" \
            "attn_qknorm_seed43:attn_qknorm:qknorm_s43" "attn_qknorm_seed43_ext:attn_qknorm_ext:qknorm_s43_ext"; do
  IFS=: read cfg prefix tag <<< "$spec"
  $PY $V/train_v2.py --config config.pandapush_$cfg --prefix $prefix --tag $tag --seed 43 --cost 0.6 --reserve 1.0 >> $L 2>&1; rc=$?
  log "train $tag rc=$rc"; [ $rc -ne 0 ] && { log "abort stage 4"; exit 1; }
  r=data/panda_push/$prefix/3C_dlp_adalnpint_randcolor_H5_T4_seed43   # disk: keep only state_0 + state_final
  [ -s $r/state_final.pt ] && ls $r/state_*.pt | grep -vE "/state_(0|final)\.pt$" | xargs -r rm -f && log "pruned intermediates in $r"
done
$PY $V/run_v2.py $V/plans/s4_qknorm_s43.json >> $L 2>&1; log "eval s4 rc=$?"
log "=== STAGE 4 FINISHED, spent $($PY $V/spend.py) ==="
