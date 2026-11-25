#!/bin/bash
# Master sequential GPU queue (one project job at a time; every step also takes the shared lease). Order = decision value.
cd /home/jren313/EC-Diffuser-1/experiments/v2; PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; L=logs/queue_main.log
log() { echo "[$(date +%FT%T)] $*" >> $L; }
while pgrep -f "run_v2.py experiments/v2/plans/s9_corr3_s42.json" > /dev/null; do sleep 60; done
log "start, spent $($PY spend.py)"
./chain_g1.sh; log "g1 rc=$?"
CFG=filt_seed42 NAME=filt SEED=42 PLAN=s10_filt_s42.json ./chain_arm.sh; log "filt rc=$?"
CFG=uwm_ctl_seed44 NAME=uwm_ctl SEED=44 PLAN=s12_ctl_s44.json ./chain_arm.sh; log "ctl s44 rc=$?"
CFG=corr3_seed43 NAME=corr3 SEED=43 PLAN=s12_corr3_s43.json ./chain_arm.sh; log "corr3 s43 rc=$?"
CFG=corr3_seed44 NAME=corr3 SEED=44 PLAN=s12_corr3_s44.json ./chain_arm.sh; log "corr3 s44 rc=$?"
CFG=corr3q8_seed42 NAME=corr3q8 SEED=42 PLAN=s11_corr3q8_s42.json ./chain_arm.sh; log "q8 rc=$?"
CFG=corr3q16_seed42 NAME=corr3q16 SEED=42 PLAN=s11_corr3q16_s42.json ./chain_arm.sh; log "q16 rc=$?"
./chain_u1.sh 32; log "uniform collection rc=$?"
cd /home/jren313/EC-Diffuser-1 && MAX_DUP=2 MATCH_WINDOWS=10224 $PY experiments/v2/corrective/build_buffer_short.py uni3 $(python3 -c "print(','.join('U%02d'%i for i in range(32)))") corrU >> experiments/v2/logs/queue_main.log 2>&1 \
  && CUDA_VISIBLE_DEVICES="" $PY experiments/v2/corrective/test_buffer.py corrU >> experiments/v2/logs/queue_main.log 2>&1 && cd experiments/v2 \
  && CFG=corrU_seed42 NAME=corrU SEED=42 PLAN=s13_corrU_s42.json ./chain_arm.sh; log "uniform arm rc=$?"
log "queue done, spent $($PY spend.py)"
