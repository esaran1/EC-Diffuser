#!/bin/bash
# Stage 5a (failure-driven control): probed baseline rerun (substep EE/cube states) of canonical s42, R1, E0-E2s.
cd /home/jren313/EC-Diffuser-1; export LD_LIBRARY_PATH=/home/jren313/miniconda3/envs/ecdiffuser-linux/lib PYTHONPATH=/home/jren313/EC-Diffuser-1:/home/jren313/EC-Diffuser-1/diffuser
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; V=experiments/v2; L=$V/logs/chain_s5.log
log() { echo "[$(date +%FT%T)] $*" >> $L; }
log "=== stage 5a probe start, spent $($PY $V/spend.py) ==="
$PY $V/run_v2.py $V/plans/${PLAN:-s5_probe.json} >> $L 2>&1; log "eval ${PLAN:-s5_probe.json} rc=$?"
