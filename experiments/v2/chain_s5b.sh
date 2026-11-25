#!/bin/bash
# Stage 5a': second noise realization of the probed baseline (matched success/failure pairs); after chain_s5.
cd /home/jren313/EC-Diffuser-1/experiments/v2
while pgrep -x -f "/bin/bash ./chain_s5.sh" > /dev/null; do sleep 60; done
PLAN=s5_probe_R2.json ./chain_s5.sh
