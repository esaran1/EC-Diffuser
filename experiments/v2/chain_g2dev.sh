#!/bin/bash
# Development rollouts for the round-1 revision: generated round-0 controller on DEV sets V0-V3 (teacher on).
cd /home/jren313/EC-Diffuser-1; V=experiments/v2; L=$V/logs/chain_g2dev.log; PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python
log() { echo "[$(date +%FT%T)] $*" >> $L; }
for try in 1 2 3 4 5 6; do
  python3 $V/leased_v2.py corr:dg1 "$PY experiments/v2/corrective/collect.py --sets V0,V1,V2,V3 --seeds 20272000,20272001,20272002,20272003 --teacher on --kind gen --controller experiments/v2/agentic/runs/gen1/round_0/controller.py --tag dg1 --envs 32 >> $V/logs/collect_dg1.txt 2>&1"
  rc=$?; log "dg1 try $try rc=$rc spent $(python3 $V/spend.py)"; [ $rc -eq 0 ] && break; [ $rc -ne 7 ] && exit 1; sleep 300
done
log "=== g2dev done ==="
