#!/bin/bash
# Shortened-teacher hypothesis: validation on FRESH V4,V5 -- short teacher (v1-based) on, and policy-only off.
cd /home/jren313/EC-Diffuser-1; V=experiments/v2; L=$V/logs/chain_c3.log
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python
log() { echo "[$(date +%FT%T)] $*" >> $L; }
log "=== short-teacher validation start, spent $(python3 $V/spend.py) ==="
for mode in on off; do
  for try in 1 2 3 4 5 6; do
    python3 $V/leased_v2.py corr:sval:$mode "$PY experiments/v2/corrective/collect.py --sets V4,V5 --seeds 20272004,20272005 --teacher $mode --kind short --tag sval >> $V/logs/collect_sval_$mode.txt 2>&1"
    rc=$?; log "sval teacher=$mode try $try rc=$rc spent $(python3 $V/spend.py)"
    [ $rc -eq 0 ] && break; [ $rc -ne 7 ] && { log "abort (rc=$rc)"; exit 1; }; sleep 300
  done
done
log "=== short-teacher validation done ==="
