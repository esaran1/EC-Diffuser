#!/bin/bash
# Replacement master queue (2026-11-25 19:10): data-efficiency points and uniform baseline DEFERRED until the
# stalling diagnosis picks a targeted fix. Waits on the running g1 chain by PID (not by command-line pattern).
cd /home/jren313/EC-Diffuser-1/experiments/v2; PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; L=logs/queue_main.log
log() { echo "[$(date +%FT%T)] $*" >> $L; }
while kill -0 3038793 2>/dev/null; do sleep 30; done
log "g1 rc=done (chain_g1 exited)"
./chain_dx.sh; log "dx rc=$?"
CFG=filt_seed42 NAME=filt SEED=42 PLAN=s10_filt_s42.json ./chain_arm.sh; log "filt rc=$?"
CFG=uwm_ctl_seed44 NAME=uwm_ctl SEED=44 PLAN=s12_ctl_s44.json ./chain_arm.sh; log "ctl s44 rc=$?"
CFG=corr3_seed43 NAME=corr3 SEED=43 PLAN=s12_corr3_s43.json ./chain_arm.sh; log "corr3 s43 rc=$?"
CFG=corr3_seed44 NAME=corr3 SEED=44 PLAN=s12_corr3_s44.json ./chain_arm.sh; log "corr3 s44 rc=$?"
log "queue2 done, spent $($PY spend.py)"
