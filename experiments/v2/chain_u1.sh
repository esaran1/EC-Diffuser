#!/bin/bash
# Corrective TRAINING collection (fresh sets T00..T31, seeds 20275000..20274031), canonical s42 policy + teacher v3
# (only after the frozen validation passed). 32 envs per batch (layout irrelevant for training data).
cd /home/jren313/EC-Diffuser-1; V=experiments/v2; L=$V/logs/chain_u1.log; N=${1:-32}
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python
log() { echo "[$(date +%FT%T)] $*" >> $L; }
SETS=$(python3 -c "print(','.join('U%02d'%i for i in range($N)))"); SEEDS=$(python3 -c "print(','.join(str(20275000+i) for i in range($N)))")
log "=== uniform collection ($N sets) start, spent $(python3 $V/spend.py) ==="
for try in 1 2 3 4 5 6 7 8; do
  python3 $V/leased_v2.py corr:uni3 "$PY experiments/v2/corrective/collect.py --sets $SETS --seeds $SEEDS --teacher on --kind v3 --tag uni3 --trigger uniform --q ${Q:-0.0032} --envs 32 >> $V/logs/collect_uni3.txt 2>&1"
  rc=$?; log "tr3 try $try rc=$rc spent $(python3 $V/spend.py)"
  [ $rc -eq 0 ] && break; [ $rc -ne 7 ] && { log "abort (rc=$rc)"; exit 1; }; sleep 300
done
log "=== uniform collection done ==="
