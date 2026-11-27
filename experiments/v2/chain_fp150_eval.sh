#!/bin/bash
# gates_fp150_baseline.json: after training completes -> headline eval (state_final, seed 9990, n 256) -> learning curve
# (state_100000..400000, seed 9980, n 128, reported only) -> CPU analysis. Every GPU step under the lease, preflight first.
cd /home/jren313/EC-Diffuser-1/experiments/v2
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python
RUN=pusht_fp150/PushT_1C_dlp_adalnpint_H5_T4_seed42
D=/home/jren313/EC-Diffuser-1/data/panda_push/$RUN
until [ -f $D/RUN_COMPLETE.json ] || ! pgrep -f "train_v2.py --config config.pusht_fp150_seed42" >/dev/null; do sleep 60; done
[ -f $D/RUN_COMPLETE.json ] || { echo "CHAIN STOP: training ended without RUN_COMPLETE.json"; exit 3; }
echo "training complete $(date +%T)"
ev() {  # epoch seed n out
  python3 preflight.py --ckpt $RUN:$1 || { echo "CHAIN STOP preflight $1"; exit 9; }
  for k in 1 2 3 4 5; do
    python3 leased_v2.py pusht:fp150_eval_$1 "$PY experiments/v2/pusht/eval_fp150_policy.py --loadpath $RUN --epoch $1 --seed $2 --n $3 --envs 32 --out experiments/v2/pusht/data/$4 >> experiments/v2/logs/pusht_fp150_eval.txt 2>&1"
    rc=$?; echo "eval $1 attempt $k rc=$rc $(date +%T)"
    [ $rc -eq 0 ] && return 0
    [ $rc -eq 7 ] || { echo "CHAIN STOP eval $1 rc=$rc"; exit 4; }
    sleep 300
  done
  echo "CHAIN STOP eval $1 contended 5x"; exit 5
}
ev final 9990 256 fp150_eval_final_9990
for s in 100000 200000 300000 400000; do ev $s 9980 128 fp150_curve_${s}_9980; done
$PY pusht/fp150_policy_analysis.py --headline data/fp150_eval_final_9990 --curve \
  100000=data/fp150_curve_100000_9980 200000=data/fp150_curve_200000_9980 300000=data/fp150_curve_300000_9980 400000=data/fp150_curve_400000_9980 \
  > logs/fp150_analysis.txt 2>&1
echo "CHAIN DONE rc=$? $(date +%T)"
