#!/bin/bash
cd /home/jren313/EC-Diffuser-1/experiments/v2; PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python
until grep -q "pusht base rc=" logs/queue_main.log 2>/dev/null; do sleep 60; done
python3 leased_v2.py pusht:fp_smoke "$PY experiments/v2/pusht/collect_fullpose.py --n 16 --seed 0 --T 100 --out experiments/v2/pusht/data/smoke16 >> experiments/v2/logs/pusht_fp_smoke.txt 2>&1"
echo "pusht smoke rc=$?" >> logs/queue_main.log
