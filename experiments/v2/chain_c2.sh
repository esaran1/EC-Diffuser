#!/bin/bash
# Corrective program stage 2: teacher v2 re-validation on FRESH sets V2,V3 (teacher on), after chain_c1.
cd /home/jren313/EC-Diffuser-1; V=experiments/v2; L=$V/logs/chain_c1.log
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python
log() { echo "[$(date +%FT%T)] $*" >> $L; }
while pgrep -x -f "/bin/bash ./chain_c1.sh" > /dev/null; do sleep 30; done
for try in 1 2 3 4 5 6; do
  python3 $V/leased_v2.py corr:val2:teacher_on "$PY experiments/v2/corrective/collect.py --sets V2,V3 --seeds 20272002,20272003 --teacher on --tag val2 >> $V/logs/collect_val2_on.txt 2>&1"
  rc=$?; log "val2 (teacher v2) try $try rc=$rc spent $(python3 $V/spend.py)"
  [ $rc -eq 0 ] && break; [ $rc -ne 7 ] && { log "abort (rc=$rc)"; exit 1; }; sleep 300
done
log "=== teacher v2 re-validation done ==="
