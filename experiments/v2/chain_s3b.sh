#!/bin/bash
# Stage 3b: second noise realization (R2) of the 4-cube zero-shot screen for ctl10k and rope2d_mixed
# (R1 showed +4.6pp on 4-cube while 3-cube was -3.9pp); runs after stage 3.
cd /home/jren313/EC-Diffuser-1; export LD_LIBRARY_PATH=/home/jren313/miniconda3/envs/ecdiffuser-linux/lib PYTHONPATH=/home/jren313/EC-Diffuser-1:/home/jren313/EC-Diffuser-1/diffuser
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; V=experiments/v2; L=$V/logs/chain_s3.log
log() { echo "[$(date +%FT%T)] $*" >> $L; }
while kill -0 827274 2>/dev/null; do sleep 60; done
log "=== stage 3b (c4 R2: ctl10k, rope2d_mixed) start, spent $($PY $V/spend.py) ==="
$PY $V/run_v2.py $V/plans/s3b_c4R2.json >> $L 2>&1; log "eval s3b rc=$?"
