#!/bin/bash
# Re-run of the state-first ID closed loop (first attempt hit a runner cost-parser bug on head configs).
cd /home/jren313/EC-Diffuser-1; export LD_LIBRARY_PATH=/home/jren313/miniconda3/envs/ecdiffuser-linux/lib PYTHONPATH=/home/jren313/EC-Diffuser-1:/home/jren313/EC-Diffuser-1/diffuser
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; V=experiments/v2; L=$V/logs/chain_s1.log
log() { echo "[$(date +%FT%T)] $*" >> $L; }
while kill -0 1812664 2>/dev/null; do sleep 60; done
$PY $V/run_v2.py $V/plans/s0_statefirst_id.json >> $L 2>&1; log "state-first ID closed loop (retry) rc=$?"
