#!/bin/bash
# Stalling diagnosis: corr3_10k vs ctl10k (s42) standalone (teacher OFF; trigger only logged), full state logging,
# on FRESH scenario sets D0-D7 (seeds 20276000-7; not used for any training/selection). 32 envs.
cd /home/jren313/EC-Diffuser-1; V=experiments/v2; L=$V/logs/chain_dx.log
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python
log() { echo "[$(date +%FT%T)] $*" >> $L; }
for spec in "dxc corr3_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42" "dxk uwm_ctl_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42"; do
  set -- $spec
  for try in 1 2 3 4 5 6; do
    python3 $V/leased_v2.py corr:$1 "$PY experiments/v2/corrective/collect.py --sets D0,D1,D2,D3,D4,D5,D6,D7 --seeds 20276000,20276001,20276002,20276003,20276004,20276005,20276006,20276007 --teacher off --kind v3 --tag $1 --envs 32 --loadpath $2 --epoch final >> $V/logs/collect_$1.txt 2>&1"
    rc=$?; log "$1 try $try rc=$rc spent $(python3 $V/spend.py)"
    [ $rc -eq 0 ] && break; [ $rc -ne 7 ] && { log "abort (rc=$rc)"; exit 1; }; sleep 300
  done
done
log "=== dx done ==="
