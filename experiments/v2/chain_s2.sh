#!/bin/bash
# Stage 2 (attention program), part 1: source-noise scale diagnostic (inference only).
cd /home/jren313/EC-Diffuser-1; export LD_LIBRARY_PATH=/home/jren313/miniconda3/envs/ecdiffuser-linux/lib PYTHONPATH=/home/jren313/EC-Diffuser-1:/home/jren313/EC-Diffuser-1/diffuser
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; V=experiments/v2; L=$V/logs/chain_s2.log
log() { echo "[$(date +%FT%T)] $*" >> $L; }
log "=== stage 2 noise start, spent $($PY $V/spend.py) ==="
$PY $V/run_v2.py $V/plans/s2b_noise_tau05.json >> $L 2>&1; log "noise tau0.5 s43/s44 rc=$?"
