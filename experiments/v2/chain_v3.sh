#!/bin/bash
# Teacher v3 FROZEN validation on fresh W0,W1 (seeds 20273000,20273001): teacher on (v3) and policy-only off.
cd /home/jren313/EC-Diffuser-1; V=experiments/v2; L=$V/logs/chain_v3.log
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python
log() { echo "[$(date +%FT%T)] $*" >> $L; }
log "=== v3 frozen validation start, spent $(python3 $V/spend.py) ==="
for mode in on off; do
  for try in 1 2 3 4 5 6; do
    python3 $V/leased_v2.py corr:fv3:$mode "$PY experiments/v2/corrective/collect.py --sets W0,W1 --seeds 20273000,20273001 --teacher $mode --kind v3 --tag fv3 >> $V/logs/collect_fv3_$mode.txt 2>&1"
    rc=$?; log "fv3 teacher=$mode try $try rc=$rc spent $(python3 $V/spend.py)"
    [ $rc -eq 0 ] && break; [ $rc -ne 7 ] && { log "abort (rc=$rc)"; exit 1; }; sleep 300
  done
done
log "=== v3 frozen validation done ==="
