#!/bin/bash
# fp150 baseline recovery (2026-11-27): the training process was killed at ~step 351k when the Claude session ended
# (it ran as a child of the session shell; no contention checkpoint). EXACT resume from the full-state periodic
# checkpoint state_300000.pt (model, EMA, optimizer, all RNGs, dataloader generator, batches_drawn; train.py verifies
# the data-stream replay and refuses otherwise). Config, data, seeds unchanged. Then the registered eval chain.
cd /home/jren313/EC-Diffuser-1/experiments/v2
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python
D=/home/jren313/EC-Diffuser-1/data/panda_push/pusht_fp150/PushT_1C_dlp_adalnpint_H5_T4_seed42
echo "resume start $(date +%T)"
python3 leased_v2.py train:fp150_s42:resume300k "EC_RESUME_FROM=300000 $PY diffuser/scripts/train.py --config config.pusht_fp150_seed42 --push_t --num_entity 1 --seed 42 >> linux_logs/train_fp150_s42.txt 2>&1"
echo "resume rc=$? $(date +%T)"
if [ ! -f $D/RUN_COMPLETE.json ]; then
  if ls $D/state_contention_*.pt >/dev/null 2>&1; then
    echo "contention stop -> train_v2 exact-resume loop $(date +%T)"
    python3 train_v2.py --config config.pusht_fp150_seed42 --prefix pusht_fp150 --tag fp150_s42 --cost 3.5 --reserve 1.5 --seed 42 \
      --train_args "--push_t --num_entity 1" --run "PushT_1C_dlp_adalnpint_H5_T4_seed{seed}"
    echo "train_v2 rc=$? $(date +%T)"
  fi
fi
[ -f $D/RUN_COMPLETE.json ] || { echo "STOP: no RUN_COMPLETE.json and no contention checkpoint; inspect linux_logs/train_fp150_s42.txt"; exit 3; }
./chain_fp150_eval.sh
echo "ALL DONE rc=$? $(date +%T)"
