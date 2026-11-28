#!/bin/bash
# plan_fp150_rot_explore.json: EXPLORATORY closed-loop eval of the frozen fp150_rot arms, seed 9975, n 384 each, then CPU analysis
cd /home/jren313/EC-Diffuser-1/experiments/v2
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; RUNNAME=PushT_1C_dlp_adalnpint_H5_T4_seed42
for arm in ctl rot; do
  python3 -c "import sys; sys.path.insert(0,'.'); from spend import spent; sys.exit(0 if spent() + 0.2 > 45.4 else 1)" && { echo "STOP budget"; exit 2; }
  python3 preflight.py --ckpt pusht_fp150_${arm}/$RUNNAME:final || exit 9
  for k in 1 2 3 4 5; do
    python3 leased_v2.py pusht:fp150_rot_explore_$arm "$PY experiments/v2/pusht/eval_fp150_policy.py --loadpath pusht_fp150_${arm}/$RUNNAME --epoch final --seed 9975 --n 384 --envs 32 --out experiments/v2/pusht/data/fp150_rot_explore_${arm}_9975 >> experiments/v2/logs/pusht_fp150_rot_explore.txt 2>&1"
    rc=$?; echo "eval $arm attempt $k rc=$rc $(date +%T)"; [ $rc -eq 0 ] && break; [ $rc -eq 7 ] || exit 5; sleep 300
  done
done
cd pusht/diag && ~/miniconda3/envs/adp/bin/python explore_compare.py --ctl data/fp150_rot_explore_ctl_9975 --rot data/fp150_rot_explore_rot_9975 --out results/fp150_rot_explore_9975.json > ../../logs/fp150_rot_explore_analysis.txt 2>&1
echo "CHAIN DONE rc=$? $(date +%T)"
