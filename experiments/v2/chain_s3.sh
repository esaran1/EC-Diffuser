#!/bin/bash
# Stage 3 (attention program): per arm, 5k + 5k continued training from canonical s42 (matched to ctl10k),
# then closed-loop screen (c3 R1,R2 + c4 R1, NFE4 FP16, rendered-goal v3).
cd /home/jren313/EC-Diffuser-1; export LD_LIBRARY_PATH=/home/jren313/miniconda3/envs/ecdiffuser-linux/lib PYTHONPATH=/home/jren313/EC-Diffuser-1:/home/jren313/EC-Diffuser-1/diffuser
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; V=experiments/v2; L=$V/logs/chain_s3.log
log() { echo "[$(date +%FT%T)] $*" >> $L; }
while pgrep -f chain_s2.sh > /dev/null; do sleep 60; done
log "=== stage 3 start, spent $($PY $V/spend.py) ==="
for arm in ${ARMS:-rope_t rope2d_axial rope2d_mixed qknorm}; do
  for leg in "" _ext; do
    $PY $V/train_v2.py --config config.pandapush_attn_${arm}_seed42${leg} --prefix attn_${arm}${leg} --tag ${arm}${leg:-_a} --cost 0.6 >> $L 2>&1; rc=$?
    log "train ${arm}${leg} rc=$rc"; [ $rc -ne 0 ] && { log "training failed/stopped; abort stage 3"; exit 1; }
  done
  $PY $V/run_v2.py $V/plans/s3_${arm}.json >> $L 2>&1; log "eval ${arm} rc=$?"
done
log "=== STAGE 3 FINISHED, spent $($PY $V/spend.py) ==="
