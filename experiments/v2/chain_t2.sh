#!/bin/bash
# corr3 student (seed 42): build + CPU-validate the corrective buffer, then fine-tune 5k+5k (matched to ctl10k).
cd /home/jren313/EC-Diffuser-1; export LD_LIBRARY_PATH=/home/jren313/miniconda3/envs/ecdiffuser-linux/lib PYTHONPATH=/home/jren313/EC-Diffuser-1:/home/jren313/EC-Diffuser-1/diffuser
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; V=experiments/v2; L=$V/logs/chain_t2.log
NAME=${NAME:-corr3}; TAG=${TAG:-tr3}; SETS=${SETS:-$(python3 -c "print(','.join('T%02d'%i for i in range(32)))")}; SEED=${SEED:-42}; CFG=${CFG:-corr3_seed42}
log() { echo "[$(date +%FT%T)] $*" >> $L; }
log "=== $NAME start, spent $($PY $V/spend.py) ==="
if [ ! -s ecdiffuser-data/push_cubes/3C_randcolor_corrective/$NAME.pkl ]; then
  MAX_DUP=${MAX_DUP:-2} $PY $V/corrective/build_buffer_short.py $TAG $SETS $NAME >> $L 2>&1 || { log "buffer build failed"; exit 1; }
fi
CUDA_VISIBLE_DEVICES="" $PY $V/corrective/test_buffer.py $NAME >> $L 2>&1 || { log "buffer test FAILED -> stop"; exit 1; }
log "buffer test PASS"
for spec in "$CFG:$NAME:${NAME}_a" "${CFG}_ext:${NAME}_ext:${NAME}_b"; do
  IFS=: read cfg prefix tag <<< "$spec"
  $PY $V/train_v2.py --config config.pandapush_$cfg --prefix $prefix --tag $tag --seed $SEED --cost 0.45 --reserve 1.0 >> $L 2>&1; rc=$?
  log "train $tag rc=$rc"; [ $rc -ne 0 ] && { log "abort"; exit 1; }
  r=data/panda_push/$prefix/3C_dlp_adalnpint_randcolor_H5_T4_seed$SEED      # disk: keep state_0, state_2000, state_final
  [ -s $r/state_final.pt ] && ls $r/state_*.pt | grep -vE "/state_(0|2000|final)\.pt$" | xargs -r rm -f && log "pruned $r"
done
log "=== $NAME trained, spent $($PY $V/spend.py) ==="
