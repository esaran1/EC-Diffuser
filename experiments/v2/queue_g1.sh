#!/bin/bash
cd /home/jren313/EC-Diffuser-1/experiments/v2
while pgrep -f "run_v2.py experiments/v2/plans/s9_corr3_s42.json" > /dev/null; do sleep 60; done
./chain_g1.sh
