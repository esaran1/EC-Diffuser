#!/bin/bash
# PushT full-pose baseline (a): existing 3T checkpoint under the full-pose metric (after the g1 sim gate)
cd /home/jren313/EC-Diffuser-1/experiments/v2; PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python
until grep -q "g1 rc=" logs/queue_main.log 2>/dev/null; do sleep 60; done
python3 leased_v2.py pusht:fp_base "$PY experiments/v2/pusht/eval_fullpose.py --tag pusht3T_c3 --colors 3 --num_entity 3 --episode_length 150 --seeds 0,1,2 >> experiments/v2/logs/pusht_fp_base.txt 2>&1"
echo "pusht base rc=$?" >> logs/queue_main.log
