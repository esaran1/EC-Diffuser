#!/bin/bash
cd /home/jren313/EC-Diffuser-1; export CUDA_VISIBLE_DEVICES=""
for v in id1 id3 bc; do
  /home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python experiments/inverse/inverse_dynamics.py $v --steps 6000 --threads 16 > experiments/inverse/logs/$v.txt 2>&1
done
