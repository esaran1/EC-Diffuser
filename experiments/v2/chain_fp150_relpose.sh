#!/bin/bash
# gates_fp150_relpose.json runner: control -> treatment (train_v2, lease) -> offline gate tools (CPU) -> gates -> closed loop (seed 9965) -> analysis
cd /home/jren313/EC-Diffuser-1/experiments/v2
PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; RUN=PushT_1C_dlp_adalnpint_H5_T4_seed42; DD=/home/jren313/EC-Diffuser-1/data/panda_push
over() { python3 -c "import sys; sys.path.insert(0,'.'); from spend import spent; sys.exit(0 if spent() + $1 > 45.4 else 1)"; }
for arm in rpctl rpaux; do
  over 0.85 && { echo "STOP budget before $arm"; exit 2; }
  python3 preflight.py --config config.pusht_fp150_${arm}_seed42 --file experiments/v2/pusht/data/fp150_r2_2000/relpose_targets.npz || { echo "STOP preflight $arm"; exit 9; }
  python3 train_v2.py --config config.pusht_fp150_${arm}_seed42 --prefix pusht_fp150_${arm} --tag fp150_${arm}_s42 --cost 0.85 --reserve 0.0 --seed 42 \
     --train_args "--push_t --num_entity 1" --run "PushT_1C_dlp_adalnpint_H5_T4_seed{seed}"
  [ -f $DD/pusht_fp150_${arm}/$RUN/RUN_COMPLETE.json ] || { echo "STOP: arm $arm did not complete"; exit 3; }
  echo "arm $arm complete $(date +%T)"
done
cd pusht/diag
CUDA_VISIBLE_DEVICES="" $PY offline_rot_check.py --runs rpctl=pusht_fp150_rpctl/$RUN:final rpaux=pusht_fp150_rpaux/$RUN:final --out ../results/fp150_relpose_offline.json > ../../logs/fp150_relpose_offline.txt 2>&1 || { echo "STOP offline tool"; exit 6; }
for arm in rpctl rpaux; do
  CUDA_VISIBLE_DEVICES="" $PY conditioning_probe.py --run pusht_fp150_${arm}/$RUN --tag $arm --sources val > ../../logs/diag_conditioning_$arm.txt 2>&1 || { echo "STOP probe $arm"; exit 6; }
  CUDA_VISIBLE_DEVICES="" $PY mlp_probe.py $arm > ../../logs/diag_mlp_$arm.txt 2>&1 || { echo "STOP mlp $arm"; exit 6; }
done
cd ../relpose
python3 relpose_gates.py > ../../logs/fp150_relpose_gates.txt 2>&1 || { echo "STOP: offline gates failed (no closed-loop evaluation)"; tail -40 ../../logs/fp150_relpose_gates.txt; exit 4; }
echo "GATES PASS $(date +%T)"
cd ../..
for arm in rpctl rpaux; do
  over 0.2 && { echo "STOP budget before eval $arm"; exit 2; }
  python3 preflight.py --ckpt pusht_fp150_${arm}/$RUN:final || exit 9
  for k in 1 2 3 4 5; do
    python3 leased_v2.py pusht:fp150_relpose_eval_$arm "$PY experiments/v2/pusht/eval_fp150_policy.py --loadpath pusht_fp150_${arm}/$RUN --epoch final --seed 9965 --n 384 --envs 32 --out experiments/v2/pusht/data/fp150_relpose_eval_${arm}_9965 >> experiments/v2/logs/pusht_fp150_relpose_eval.txt 2>&1"
    rc=$?; echo "eval $arm attempt $k rc=$rc $(date +%T)"; [ $rc -eq 0 ] && break; [ $rc -eq 7 ] || exit 5; sleep 300
  done
done
cd pusht/relpose && ~/miniconda3/envs/adp/bin/python relpose_compare.py > ../../logs/fp150_relpose_compare.txt 2>&1
echo "CHAIN DONE rc=$? $(date +%T)"
