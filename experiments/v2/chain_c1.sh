#!/bin/bash
# Corrective program stage 1: teacher validation on fresh scenario sets V0,V1 (teacher on / off), leased; retry on contention.
cd /home/jren313/EC-Diffuser-1; V=experiments/v2; L=$V/logs/chain_c1.log
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python
log() { echo "[$(date +%FT%T)] $*" >> $L; }
log "=== corrective validation start, spent $(python3 $V/spend.py) ==="
for mode in on off; do
  for try in 1 2 3 4 5 6; do
    python3 $V/leased_v2.py corr:val:teacher_$mode "$PY experiments/v2/corrective/collect.py --sets V0,V1 --seeds 20272000,20272001 --teacher $mode --tag val >> $V/logs/collect_val_$mode.txt 2>&1"
    rc=$?; log "val teacher=$mode try $try rc=$rc spent $(python3 $V/spend.py)"
    [ $rc -eq 0 ] && break; [ $rc -ne 7 ] && { log "abort (rc=$rc)"; exit 1; }; sleep 300
  done
done
log "=== corrective validation done ==="
