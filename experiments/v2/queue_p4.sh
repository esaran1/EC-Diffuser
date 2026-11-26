#!/bin/bash
# sequential GPU queue (one project job at a time; each step also takes the shared lease)
cd /home/jren313/EC-Diffuser-1/experiments/v2
while pgrep -f "run_v2.py experiments/v2/plans/s9_corr3_s42.json" > /dev/null; do sleep 60; done
CFG=filt_seed42 NAME=filt SEED=42 PLAN=s10_filt_s42.json ./chain_arm.sh
