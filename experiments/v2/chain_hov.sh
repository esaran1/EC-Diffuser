#!/bin/bash
# Hover-targeted corrective experiment (pre-registered corrective/gates_hov.json). Stages:
#  F  feasibility on fresh H00-H03: corr3 teacher-off (trigger stats) + gen r1 + v3 teacher-on, hover trigger -> hover_feasibility.py (stop if no teacher)
#  C  collection with the selected teacher on H04.. (N sets from the registered rule; one extension of N once) -> exact matched buffer (stop on shortfall)
#  B  test_buffer + full-window audit (0 mismatches / 0 unverified)
#  T  train 5k + 5k (chain_arm, identical protocol to corr3/corr4)
#  O  offline gate (hov_offline_decision.py; stop if fail)
#  E  closed loop c3 R1,R2 + c4 R1 (plans/s16_hov_s42.json) + fresh D8-D15 contact rollouts for hov / corr3 / ctl10k
cd /home/jren313/EC-Diffuser-1; export LD_LIBRARY_PATH=/home/jren313/miniconda3/envs/ecdiffuser-linux/lib PYTHONPATH=/home/jren313/EC-Diffuser-1:/home/jren313/EC-Diffuser-1/diffuser
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; V=experiments/v2; L=$V/logs/chain_hov.log
CTRL=experiments/v2/agentic/runs/gen1/round_1/controller.py; C3=corr3_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42
log() { echo "[$(date +%FT%T)] $*" >> $L; }
sets() { seq -f "H%02g" $1 $2 | paste -sd,; }; seeds() { seq $((20281000 + $1)) $((20281000 + $2)) | paste -sd,; }
collect() {  # tag teacher kind sets seeds
  local extra=""; [ "$3" = gen ] && extra="--controller $CTRL"
  for try in 1 2 3 4 5 6; do
    python3 $V/leased_v2.py hov:$1 "$PY experiments/v2/corrective/collect.py --sets $4 --seeds $5 --teacher $2 --kind $3 $extra --trigger hover --tag $1 --envs 32 --loadpath $C3 --epoch final >> $V/logs/collect_$1.txt 2>&1"
    rc=$?; log "collect $1 ($4) try $try rc=$rc spent $($PY $V/spend.py)"; [ $rc -eq 0 ] && return 0; [ $rc -ne 7 ] && return 1; sleep 300
  done; return 1
}
log "=== hov start spent $($PY $V/spend.py) ==="
$PY $V/preflight.py --ckpt $C3:final --controller $CTRL --file $V/corrective/gates_hov.json >> $L 2>&1 || { log "preflight F failed"; exit 9; }
# ---- F
collect hvo off gen "$(sets 0 3)" "$(seeds 0 3)" || { log abort F hvo; exit 1; }
collect hvg on gen "$(sets 0 3)" "$(seeds 0 3)" || { log abort F hvg; exit 1; }
collect hvv on v3 "$(sets 0 3)" "$(seeds 0 3)" || { log abort F hvv; exit 1; }
$PY $V/corrective/hover_feasibility.py >> $L 2>&1; rc=$?; log "feasibility rc=$rc (0 teacher selected, 2 stop)"
[ $rc -ne 0 ] && { log "=== hov stopped at feasibility ==="; exit 0; }
read KIND N <<< $($PY -c "
import json,math; F=json.load(open('$V/results/hover_feasibility.json')); s=F['selected_teacher']
w=F['teachers'][s]['metrics']['kept_teacher_windows']/4.0; print('gen' if s=='gen_r1' else 'v3', max(8, min(64, math.ceil(1.3*2556/max(w,1e-9)))))")
TAG=hvc; log "selected kind=$KIND, N=$N collection sets"
# ---- C
S1=$(sets 4 $((3 + N))); Q1=$(seeds 4 $((3 + N))); S2=$(sets $((4 + N)) $((3 + 2 * N))); Q2=$(seeds $((4 + N)) $((3 + 2 * N)))
collect $TAG on $KIND "$S1" "$Q1" || { log abort C; exit 1; }
PREREG=gates_hov.json $PY $V/corrective/build_buffer_corr4.py $TAG $S1 hov >> $L 2>&1; rc=$?
if [ $rc -eq 4 ]; then
  collect $TAG on $KIND "$S2" "$Q2" || { log abort C2; exit 1; }
  PREREG=gates_hov.json $PY $V/corrective/build_buffer_corr4.py $TAG $S1,$S2 hov >> $L 2>&1; rc=$?
fi
log "build rc=$rc"; [ $rc -ne 0 ] && { log "=== hov stopped: buffer shortfall or error (no smaller buffer) ==="; exit 0; }
# ---- B
$PY $V/corrective/test_buffer.py hov >> $L 2>&1; rc=$?; log "test_buffer rc=$rc"; [ $rc -ne 0 ] && exit 1
$PY $V/corrective/audit_corr4_windows.py hov >> $L 2>&1; rc=$?; log "window audit rc=$rc"; [ $rc -ne 0 ] && exit 1
# ---- T
$PY $V/preflight.py --config config.pandapush_hov_seed42 >> $L 2>&1 || { log "preflight T failed"; exit 9; }
CFG=hov_seed42 NAME=hov SEED=42 PLAN= $V/chain_arm.sh; log "train rc=$?"
$PY $V/preflight.py --ckpt hov_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42:final >> $L 2>&1 || { log "preflight O failed"; exit 9; }
# ---- O
OT=$KIND; OH="DEVICE=cuda $PY $V/corrective/offline_hov.py"
python3 $V/leased_v2.py og:hov "STATES=v3 DEVICE=cuda $PY $V/corrective/offline_gate.py hov_ext:final hov_10k_v3g >> $L 2>&1 && $OH hov_ext:final hov_10k $OT >> $L 2>&1 && $OH corr3_ext:final corr3_10k $OT >> $L 2>&1 && $OH uwm_ctl_ext:final ctl10k $OT >> $L 2>&1 && $OH corr4_ext:final corr4_10k $OT >> $L 2>&1"
log "offline gate rc=$?"
$PY $V/corrective/hov_offline_decision.py >> $L 2>&1; rc=$?; log "offline decision rc=$rc (0 pass, 2 fail)"
[ $rc -ne 0 ] && { log "=== hov stopped at offline gate ==="; exit 0; }
# ---- E
$PY $V/run_v2.py $V/plans/s16_hov_s42.json >> $L 2>&1; log "eval rc=$?"
for spec in "x5h hov_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42" "x5c $C3" "x5k uwm_ctl_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42"; do
  set -- $spec
  for try in 1 2 3 4 5 6; do
    python3 $V/leased_v2.py hov:$1 "$PY experiments/v2/corrective/collect.py --sets D8,D9,D10,D11,D12,D13,D14,D15 --seeds 20276008,20276009,20276010,20276011,20276012,20276013,20276014,20276015 --teacher off --kind v3 --tag $1 --envs 32 --loadpath $2 --epoch final >> $V/logs/collect_$1.txt 2>&1"
    rc=$?; log "$1 try $try rc=$rc"; [ $rc -eq 0 ] && break; [ $rc -ne 7 ] && break; sleep 300
  done
done
log "=== hov done, spent $($PY $V/spend.py) ==="
