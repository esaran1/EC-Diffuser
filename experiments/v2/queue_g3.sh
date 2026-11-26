#!/bin/bash
# After the round-1 controller is generated + sandbox-validated (marker round_1/READY written by hand after the
# kinematic validator report), run the pre-registered W4-W7 confirmation ONCE, then corr4 with the teacher chosen by
# gates_corr4.json teacher_selection (results/confirm_gen2_W47.json "decision"); "none" -> no collection.
cd /home/jren313/EC-Diffuser-1/experiments/v2; L=logs/queue_main.log; G=experiments/v2/agentic/runs/gen1
until [ -f agentic/runs/gen1/round_1/READY ]; do sleep 60; done
[ -s results/confirm_gen2_W47.json ] || { ./chain_g2conf.sh; echo "[$(date +%FT%T)] g2conf rc=$?" >> $L; }
D=$(python3 -c "import json;print(json.load(open('results/confirm_gen2_W47.json'))['decision'])")
echo "[$(date +%FT%T)] teacher decision: $D" >> $L
case $D in
  gen_r1) ./chain_corr4.sh gen $G/round_1/controller.py; echo "[$(date +%FT%T)] corr4 rc=$?" >> $L ;;
  v3) ./chain_corr4.sh v3; echo "[$(date +%FT%T)] corr4 rc=$?" >> $L ;;
  *) echo "[$(date +%FT%T)] corr4 NOT RUN: no teacher passed its pre-registered gates" >> $L ;;
esac
