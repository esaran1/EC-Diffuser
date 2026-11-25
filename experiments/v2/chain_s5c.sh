#!/bin/bash
# Determinism control: uninstrumented rerun of canonical s42 R1 E0 (current code), after the R2 probe.
cd /home/jren313/EC-Diffuser-1/experiments/v2
while pgrep -x -f "/bin/bash ./chain_s5b.sh" > /dev/null; do sleep 60; done
PLAN=s5_rerun.json ./chain_s5.sh
