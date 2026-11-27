#!/bin/bash
# Corrected prevention validation (pre-registered corrective/gates_prev2.json): dev rollout PD00-PD03 -> DV gates ->
# stage F PF00-PF15 (teacher off / v3m2) -> PG1-PG5 unchanged. No collection, no student (PI: separate decision).
cd /home/jren313/EC-Diffuser-1; export LD_LIBRARY_PATH=/home/jren313/miniconda3/envs/ecdiffuser-linux/lib PYTHONPATH=/home/jren313/EC-Diffuser-1:/home/jren313/EC-Diffuser-1/diffuser
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; V=experiments/v2; L=$V/logs/chain_prv2.log
C3=corr3_ext/3C_dlp_adalnpint_randcolor_H5_T4_seed42
log() { echo "[$(date +%FT%T)] $*" >> $L; }
sets() { seq -f "$1%02g" $2 $3 | paste -sd,; }; seeds() { seq $(($1 + $2)) $(($1 + $3)) | paste -sd,; }
collect() {  # tag teacher sets seeds
  for try in 1 2 3 4 5 6; do
    python3 $V/leased_v2.py prv2:$1 "$PY experiments/v2/corrective/collect.py --sets $3 --seeds $4 --teacher $2 --kind v3m2 --trigger prevent2 --tag $1 --envs 32 --loadpath $C3 --epoch final >> $V/logs/collect_$1.txt 2>&1"
    rc=$?; log "collect $1 ($3) try $try rc=$rc spent $($PY $V/spend.py)"; [ $rc -eq 0 ] && return 0; [ $rc -ne 7 ] && return 1; sleep 300
  done; return 1
}
log "=== prv2 start spent $($PY $V/spend.py) ==="
$PY $V/preflight.py --ckpt $C3:final --file $V/corrective/gates_prev2.json --file $V/corrective/teacher_v3m2.py --file $V/corrective/contact_model.py --file $V/corrective/prevention_trigger2.py >> $L 2>&1 || { log "preflight failed"; exit 9; }
collect pdm2 on "$(sets PD 0 3)" "$(seeds 20281600 0 3)" || { log abort dev; exit 1; }
$PY $V/corrective/prevention_stage2.py dev >> $L 2>&1; rc=$?; log "dev rc=$rc (0 pass, 2 stop)"
[ $rc -ne 0 ] && { log "=== prv2 stopped at dev rollout ==="; exit 0; }
collect pvo2 off "$(sets PF 0 15)" "$(seeds 20281700 0 15)" || { log abort F pvo2; exit 1; }
collect pvm2 on "$(sets PF 0 15)" "$(seeds 20281700 0 15)" || { log abort F pvm2; exit 1; }
$PY $V/corrective/prevention_stage2.py F >> $L 2>&1; rc=$?; log "stage F rc=$rc (0 pass, 2 stop)"
log "=== prv2 done spent $($PY $V/spend.py) ==="
