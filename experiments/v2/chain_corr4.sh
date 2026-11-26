#!/bin/bash
# corr4 (pre-registered corrective/gates_corr4.json). Args: KIND [CONTROLLER]  (KIND from results/confirm_gen2_W47.json
# decision: gen + round_1 controller, or v3). Collect on-policy round-2 corrections of corr3 on C00-C15 (C16-C31 once if
# short) -> verified matched buffer -> test -> train 5k+5k -> offline gate (stop rule) -> closed loop + D8-D15.
cd /home/jren313/EC-Diffuser-1; export LD_LIBRARY_PATH=/home/jren313/miniconda3/envs/ecdiffuser-linux/lib PYTHONPATH=/home/jren313/EC-Diffuser-1:/home/jren313/EC-Diffuser-1/diffuser
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; V=experiments/v2; L=$V/logs/chain_corr4.log
log() { echo "[$(date +%FT%T)] $*" >> $L; }
KIND=$1; CTRL=""; [ "$KIND" = gen ] && CTRL="--controller $2"
[ "$KIND" = gen ] || [ "$KIND" = v3 ] || { log "bad kind $KIND"; exit 1; }
collect() {  # sets seeds
  for try in 1 2 3 4 5 6; do
    python3 $V/leased_v2.py corr:r2c "$PY experiments/v2/corrective/collect.py --sets $1 --seeds $2 --teacher on --kind $KIND $CTRL --tag r2c --envs 32 --loadpath corr3_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42 --epoch final >> $V/logs/collect_r2c.txt 2>&1"
    rc=$?; log "collect $1 try $try rc=$rc spent $($PY $V/spend.py)"; [ $rc -eq 0 ] && return 0; [ $rc -ne 7 ] && return 1; sleep 300
  done; return 1
}
S1=$(seq -f "C%02g" 0 15 | paste -sd,); Q1=$(seq 20278000 20278015 | paste -sd,)
S2=$(seq -f "C%02g" 16 31 | paste -sd,); Q2=$(seq 20278016 20278031 | paste -sd,)
log "=== corr4 start kind=$KIND $CTRL spent $($PY $V/spend.py) ==="
[ -s $V/results/corrective/r2c_C15_teacheron_R1.json ] || collect $S1 $Q1 || { log abort; exit 1; }
$PY $V/corrective/build_buffer_corr4.py r2c $S1 corr4 >> $L 2>&1; rc=$?
if [ $rc -eq 4 ]; then
  [ -s $V/results/corrective/r2c_C31_teacheron_R1.json ] || collect $S2 $Q2 || { log abort; exit 1; }
  $PY $V/corrective/build_buffer_corr4.py r2c $S1,$S2 corr4 >> $L 2>&1; rc=$?
fi
log "build rc=$rc"; [ $rc -ne 0 ] && { log "abort: buffer (shortfall or error)"; exit 1; }
$PY $V/corrective/test_buffer.py corr4 >> $L 2>&1; rc=$?; log "test_buffer rc=$rc"; [ $rc -ne 0 ] && exit 1
$PY $V/corrective/audit_corr4_windows.py >> $L 2>&1; rc=$?; log "window audit rc=$rc"; [ $rc -ne 0 ] && exit 1
CFG=corr4_seed42 NAME=corr4 SEED=42 PLAN= $V/chain_arm.sh; log "train rc=$?"
python3 $V/leased_v2.py og:corr4 "STATES=v3 DEVICE=cuda $PY $V/corrective/offline_gate.py corr4_ext:final corr4_10k_v3g >> $L 2>&1 && DEVICE=cuda $PY $V/corrective/offline_hover.py corr4_ext:final corr4_10k >> $L 2>&1"
log "offline gate rc=$?"
$PY $V/corrective/corr4_offline_decision.py >> $L 2>&1; rc=$?; log "offline decision rc=$rc (0 pass, 2 fail)"
[ $rc -ne 0 ] && { log "=== corr4 stopped at offline gate ==="; exit 0; }
$PY $V/run_v2.py $V/plans/s15_corr4_s42.json >> $L 2>&1; log "eval rc=$?"
for spec in "x4n corr4_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42" "x4c corr3_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42" "x4k uwm_ctl_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42"; do
  set -- $spec
  for try in 1 2 3 4 5 6; do
    python3 $V/leased_v2.py corr:$1 "$PY experiments/v2/corrective/collect.py --sets D8,D9,D10,D11,D12,D13,D14,D15 --seeds 20276008,20276009,20276010,20276011,20276012,20276013,20276014,20276015 --teacher off --kind v3 --tag $1 --envs 32 --loadpath $2 --epoch final >> $V/logs/collect_$1.txt 2>&1"
    rc=$?; log "$1 try $try rc=$rc"; [ $rc -eq 0 ] && break; [ $rc -ne 7 ] && break; sleep 300
  done
done
log "=== corr4 done, spent $($PY $V/spend.py) ==="
