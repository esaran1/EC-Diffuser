#!/bin/bash
# Generic matched arm: train config.pandapush_$CFG (5k) then ${CFG}_ext (5k->10k) with the ctl10k protocol, prune to
# state_0/2000/final, then run the eval plan $PLAN (c3 R1+R2, c4 R1, NFE4 fp16). Env: CFG NAME SEED PLAN
cd /home/jren313/EC-Diffuser-1; export LD_LIBRARY_PATH=/home/jren313/miniconda3/envs/ecdiffuser-linux/lib PYTHONPATH=/home/jren313/EC-Diffuser-1:/home/jren313/EC-Diffuser-1/diffuser
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; V=experiments/v2; L=$V/logs/chain_arm_${NAME}_s$SEED.log
log() { echo "[$(date +%FT%T)] $*" >> $L; }
log "=== $NAME start, spent $($PY $V/spend.py) ==="
for spec in "$CFG:$NAME:${NAME}_s${SEED}_a" "${CFG}_ext:${NAME}_ext:${NAME}_s${SEED}_b"; do
  IFS=: read cfg prefix tag <<< "$spec"
  r=data/panda_push/$prefix/3C_dlp_adalnpint_randcolor_H5_T4_seed$SEED
  if [ -s $r/state_final.pt ]; then log "$tag already trained"; continue; fi
  $PY $V/train_v2.py --config config.pandapush_$cfg --prefix $prefix --tag $tag --seed $SEED --cost 0.45 --reserve 1.0 >> $L 2>&1; rc=$?
  log "train $tag rc=$rc"; [ $rc -ne 0 ] && { log "abort"; exit 1; }
  [ -s $r/state_final.pt ] && ls $r/state_*.pt | grep -vE "/state_(0|2000|final)\.pt$" | xargs -r rm -f && log "pruned $r"
done
[ -n "$PLAN" ] && { $PY $V/run_v2.py $V/plans/$PLAN >> $L 2>&1; log "eval $PLAN rc=$?"; }
log "=== $NAME done, spent $($PY $V/spend.py) ==="
