#!/bin/bash
# Simulator gate for the agent-generated controller (gen1 r0) vs hand-written v3, on FRESH frozen sets W2/W3
# (seeds 20273002/3; never used by either teacher). Same gates G1-G6 as gates_v3.json.
cd /home/jren313/EC-Diffuser-1; V=experiments/v2; L=$V/logs/chain_g1.log
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python
log() { echo "[$(date +%FT%T)] $*" >> $L; }
for spec in "on gen fg1 --controller experiments/v2/agentic/runs/gen1/round_0/controller.py" "on v3 fv3w" "off v3 fv3w"; do
  set -- $spec; mode=$1; kind=$2; tag=$3; shift 3
  for try in 1 2 3 4 5 6; do
    python3 $V/leased_v2.py corr:$tag:$mode "$PY experiments/v2/corrective/collect.py --sets W2,W3 --seeds 20273002,20273003 --teacher $mode --kind $kind --tag $tag $* >> $V/logs/collect_$tag.txt 2>&1"
    rc=$?; log "$tag $kind teacher=$mode try $try rc=$rc spent $(python3 $V/spend.py)"
    [ $rc -eq 0 ] && break; [ $rc -ne 7 ] && { log "abort (rc=$rc)"; exit 1; }; sleep 300
  done
done
log "=== g1 done ==="
