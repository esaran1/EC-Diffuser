#!/bin/bash
# Pre-registered confirmation (agentic/gates_gen2.json; corrective/gates_corr4.json): fresh W4-W7, arms on identical
# scenarios: policy-only, gen r1, gen r0, hand-written v3. Rollout policy = canonical s42@400k (as W2/W3). Run ONCE.
cd /home/jren313/EC-Diffuser-1; V=experiments/v2; L=$V/logs/chain_g2conf.log; PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python
log() { echo "[$(date +%FT%T)] $*" >> $L; }
[ -f $V/agentic/runs/gen1/round_1/controller.py ] || { log "no round_1 controller"; exit 1; }
G=experiments/v2/agentic/runs/gen1
for spec in "off v3 cw47off" "on gen cw47r1 --controller $G/round_1/controller.py" "on gen cw47r0 --controller $G/round_0/controller.py" "on v3 cw47v3"; do
  set -- $spec; mode=$1; kind=$2; tag=$3; shift 3
  for try in 1 2 3 4 5 6; do
    python3 $V/leased_v2.py corr:$tag:$mode "$PY experiments/v2/corrective/collect.py --sets W4,W5,W6,W7 --seeds 20273004,20273005,20273006,20273007 --teacher $mode --kind $kind --tag $tag --envs 32 $* >> $V/logs/collect_$tag.txt 2>&1"
    rc=$?; log "$tag $kind teacher=$mode try $try rc=$rc spent $(python3 $V/spend.py)"
    [ $rc -eq 0 ] && break; [ $rc -ne 7 ] && { log "abort (rc=$rc)"; exit 1; }; sleep 300
  done
done
$PY $V/agentic/gen2_confirm.py > $V/logs/confirm_gen2.txt 2>&1; log "score rc=$?"
log "=== g2conf done ==="
