#!/bin/bash
# gates_fp150_rot.json runner: control arm -> treatment arm -> offline check (CPU) -> closed loop both arms (seed 9985, n 384) -> analysis
cd /home/jren313/EC-Diffuser-1/experiments/v2
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python
RUNNAME=PushT_1C_dlp_adalnpint_H5_T4_seed42
DD=/home/jren313/EC-Diffuser-1/data/panda_push
over() { python3 -c "import sys; sys.path.insert(0,'.'); from spend import spent; sys.exit(0 if spent() + $1 > 45.4 else 1)"; }
for arm in ctl rot; do
  over 0.85 && { echo "STOP budget before $arm"; exit 2; }
  python3 preflight.py --config config.pusht_fp150_${arm}_seed42 || { echo "STOP preflight $arm"; exit 9; }
  python3 train_v2.py --config config.pusht_fp150_${arm}_seed42 --prefix pusht_fp150_${arm} --tag fp150_${arm}_s42 --cost 0.85 --reserve 0.0 --seed 42 \
     --train_args "--push_t --num_entity 1" --run "PushT_1C_dlp_adalnpint_H5_T4_seed{seed}"
  [ -f $DD/pusht_fp150_${arm}/$RUNNAME/RUN_COMPLETE.json ] || { echo "STOP: arm $arm did not complete"; exit 3; }
  echo "arm $arm complete $(date +%T)"
done
CUDA_VISIBLE_DEVICES="" $PY pusht/diag/offline_rot_check.py --runs ctl=pusht_fp150_ctl/$RUNNAME:final rot=pusht_fp150_rot/$RUNNAME:final > logs/fp150_rot_offline.txt 2>&1
python3 -c "import json,sys; c=json.load(open('pusht/results/fp150_rot_offline.json'))['criteria']; print('OFFLINE', c); sys.exit(0 if c['all_pass'] else 1)" \
  || { echo "STOP: offline criteria failed (no closed-loop evaluation)"; exit 4; }
for arm in ctl rot; do
  over 0.2 && { echo "STOP budget before eval $arm"; exit 2; }
  python3 preflight.py --ckpt pusht_fp150_${arm}/$RUNNAME:final || exit 9
  for k in 1 2 3 4 5; do
    python3 leased_v2.py pusht:fp150_rot_eval_$arm "$PY experiments/v2/pusht/eval_fp150_policy.py --loadpath pusht_fp150_${arm}/$RUNNAME --epoch final --seed 9985 --n 384 --envs 32 --out experiments/v2/pusht/data/fp150_rot_eval_${arm}_9985 >> experiments/v2/logs/pusht_fp150_rot_eval.txt 2>&1"
    rc=$?; echo "eval $arm attempt $k rc=$rc $(date +%T)"; [ $rc -eq 0 ] && break; [ $rc -eq 7 ] || exit 5; sleep 300
  done
  $PY pusht/fp150_policy_analysis.py --headline data/fp150_rot_eval_${arm}_9985 --out pusht/results/fp150_rot_closedloop_${arm}.json > logs/fp150_rot_analysis_${arm}.txt 2>&1
done
echo "CHAIN DONE $(date +%T)"
