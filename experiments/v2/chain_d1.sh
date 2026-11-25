#!/bin/bash
# Teacher v3 simulator DEVELOPMENT run (dev sets V0-V3, teacher on); policy-only references exist for V0,V1.
cd /home/jren313/EC-Diffuser-1; V=experiments/v2; L=$V/logs/chain_d1.log; TAG=${1:-${TAG}}
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python
log() { echo "[$(date +%FT%T)] $*" >> $L; }
log "=== v3 dev ($TAG) start, spent $(python3 $V/spend.py) ==="
for try in 1 2 3 4 5 6; do
  python3 $V/leased_v2.py corr:$TAG:on "$PY experiments/v2/corrective/collect.py --sets V0,V1,V2,V3 --seeds 20272000,20272001,20272002,20272003 --teacher on --kind v3 --tag $TAG >> $V/logs/collect_$TAG.txt 2>&1"
  rc=$?; log "$TAG try $try rc=$rc spent $(python3 $V/spend.py)"
  [ $rc -eq 0 ] && break; [ $rc -ne 7 ] && { log "abort (rc=$rc)"; exit 1; }; sleep 300
done
log "=== v3 dev ($TAG) done ==="
