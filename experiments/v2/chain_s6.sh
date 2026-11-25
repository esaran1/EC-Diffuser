#!/bin/bash
# Stage 6: K=8 plan-medoid consensus. Pilot (16 eps), then -- only after manual review creates
# logs/s6_GO -- the seed-42 screen (c3, R1+R2, E0-E4s) paired against the canonical s42_400k units.
cd /home/jren313/EC-Diffuser-1/experiments/v2
while pgrep -x -f "/bin/bash ./chain_s5c.sh" > /dev/null; do sleep 60; done
PLAN=s6_med8_pilot.json ./chain_s5.sh
until [ -f logs/s6_GO ] || [ -f logs/s6_STOP ]; do sleep 60; done
[ -f logs/s6_GO ] && PLAN=s6_med8_s42.json ./chain_s5.sh
