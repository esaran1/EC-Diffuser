#!/bin/bash
# Prevention-based corrective experiment (pre-registered corrective/gates_prev.json). Stages:
#  F  fresh P00-P07: corr3 teacher-off + v3m teacher-on, prevention trigger -> prevention_stage.py (stop if fail)
#  C  collection v3m on PX.. (N from the registered rule; one extension) -> exact matched buffer (stop on shortfall)
#  B  test_buffer + full-window audit;  T  train 5k+5k;  O  offline gate (stop if fail)
#  E  closed loop c3 R1,R2 + c4 R1 (plans/s17_prv_s42.json) + fresh D8-D15 for prv / corr3 / ctl10k
cd /home/jren313/EC-Diffuser-1; export LD_LIBRARY_PATH=/home/jren313/miniconda3/envs/ecdiffuser-linux/lib PYTHONPATH=/home/jren313/EC-Diffuser-1:/home/jren313/EC-Diffuser-1/diffuser
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; V=experiments/v2; L=$V/logs/chain_prv.log
C3=corr3_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42
log() { echo "[$(date +%FT%T)] $*" >> $L; }
sets() { seq -f "$1%02g" $2 $3 | paste -sd,; }; seeds() { seq $(($1 + $2)) $(($1 + $3)) | paste -sd,; }
collect() {  # tag teacher kind sets seeds
  for try in 1 2 3 4 5 6; do
    python3 $V/leased_v2.py prv:$1 "$PY experiments/v2/corrective/collect.py --sets $4 --seeds $5 --teacher $2 --kind $3 --trigger prevent --tag $1 --envs 32 --loadpath $C3 --epoch final >> $V/logs/collect_$1.txt 2>&1"
    rc=$?; log "collect $1 ($4) try $try rc=$rc spent $($PY $V/spend.py)"; [ $rc -eq 0 ] && return 0; [ $rc -ne 7 ] && return 1; sleep 300
  done; return 1
}
log "=== prv start spent $($PY $V/spend.py) ==="
$PY $V/preflight.py --ckpt $C3:final --file $V/corrective/gates_prev.json --file $V/corrective/teacher_v3m.py >> $L 2>&1 || { log "preflight F failed"; exit 9; }
collect pvo off v3m "$(sets P 0 7)" "$(seeds 20281400 0 7)" || { log abort F pvo; exit 1; }
collect pvm on v3m "$(sets P 0 7)" "$(seeds 20281400 0 7)" || { log abort F pvm; exit 1; }
$PY $V/corrective/prevention_stage.py >> $L 2>&1; rc=$?; log "stage F rc=$rc (0 pass, 2 stop)"
[ $rc -ne 0 ] && { log "=== prv stopped at stage F ==="; exit 0; }
N=$($PY -c "import json,math; F=json.load(open('$V/results/prevention_stage.json')); w=F['teacher_on_v3m']['kept_windows_per_set']; print(max(8, min(64, math.ceil(1.3*2556/max(w,1e-9)))))")
log "N=$N collection sets"
S1=$(sets PX 0 $((N - 1))); Q1=$(seeds 20281500 0 $((N - 1))); S2=$(sets PX $N $((2 * N - 1))); Q2=$(seeds 20281500 $N $((2 * N - 1)))
collect pxc on v3m "$S1" "$Q1" || { log abort C; exit 1; }
NEW_VERIFY=prev PREREG=gates_prev.json $PY $V/corrective/build_buffer_corr4.py pxc $S1 prv >> $L 2>&1; rc=$?
if [ $rc -eq 4 ]; then
  collect pxc on v3m "$S2" "$Q2" || { log abort C2; exit 1; }
  NEW_VERIFY=prev PREREG=gates_prev.json $PY $V/corrective/build_buffer_corr4.py pxc $S1,$S2 prv >> $L 2>&1; rc=$?
fi
log "build rc=$rc"; [ $rc -ne 0 ] && { log "=== prv stopped: buffer shortfall or error (no smaller buffer) ==="; exit 0; }
$PY $V/corrective/test_buffer.py prv >> $L 2>&1; rc=$?; log "test_buffer rc=$rc"; [ $rc -ne 0 ] && exit 1
$PY $V/corrective/audit_corr4_windows.py prv >> $L 2>&1; rc=$?; log "window audit rc=$rc"; [ $rc -ne 0 ] && exit 1
$PY $V/preflight.py --config config.pandapush_prv_seed42 >> $L 2>&1 || { log "preflight T failed"; exit 9; }
CFG=prv_seed42 NAME=prv SEED=42 PLAN= $V/chain_arm.sh; log "train rc=$?"
$PY $V/preflight.py --ckpt prv_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42:final >> $L 2>&1 || { log "preflight O failed"; exit 9; }
OH="OH_TAG=pvo OH_SETS=$(sets P 0 7) OH_OUT=results/offline_prv.json DEVICE=cuda $PY $V/corrective/offline_hov.py"
python3 $V/leased_v2.py og:prv "STATES=v3 DEVICE=cuda $PY $V/corrective/offline_gate.py prv_ext:final prv_10k_v3g >> $L 2>&1 && $OH prv_ext:final prv_10k v3m >> $L 2>&1 && $OH corr3_ext:final corr3_10k v3m >> $L 2>&1 && $OH uwm_ctl_ext:final ctl10k v3m >> $L 2>&1 && $OH corr4_ext:final corr4_10k v3m >> $L 2>&1"
log "offline gate rc=$?"
$PY $V/corrective/prv_offline_decision.py >> $L 2>&1; rc=$?; log "offline decision rc=$rc (0 pass, 2 fail)"
[ $rc -ne 0 ] && { log "=== prv stopped at offline gate ==="; exit 0; }
$PY $V/run_v2.py $V/plans/s17_prv_s42.json >> $L 2>&1; log "eval rc=$?"
for spec in "x6p prv_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42" "x6c $C3" "x6k uwm_ctl_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42"; do
  set -- $spec
  for try in 1 2 3 4 5 6; do
    python3 $V/leased_v2.py prv:$1 "$PY experiments/v2/corrective/collect.py --sets D8,D9,D10,D11,D12,D13,D14,D15 --seeds 20276008,20276009,20276010,20276011,20276012,20276013,20276014,20276015 --teacher off --kind v3 --tag $1 --envs 32 --loadpath $2 --epoch final >> $V/logs/collect_$1.txt 2>&1"
    rc=$?; log "$1 try $try rc=$rc"; [ $rc -eq 0 ] && break; [ $rc -ne 7 ] && break; sleep 300
  done
done
log "=== prv done, spent $($PY $V/spend.py) ==="
