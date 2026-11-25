#!/bin/bash
# offline student gate (registered in gates_v3.json): GPU, same CPU-seeded noise; ctl10k re-run on the same device for a matched comparison
cd /home/jren313/EC-Diffuser-1; PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; V=experiments/v2
for spec in "corr3_ext:final corr3_10k_v3g" "uwm_ctl_ext:final ctl10k_v3g" "corr3:2000 corr3_2k_v3g" "corr3:final corr3_5k_v3g" "flow:400000 canonical_v3g"; do
  set -- $spec
  STATES=v3 DEVICE=cuda $PY $V/corrective/offline_gate.py $1 $2 || exit 1
done
