#!/bin/bash
cd /home/jren313/EC-Diffuser-1/experiments/v2
until grep -q "dx rc=" logs/queue_main.log; do sleep 60; done
./chain_g2dev.sh; echo "[$(date +%FT%T)] g2dev rc=$?" >> logs/queue_main.log
