#!/bin/bash
cd /home/jren313/EC-Diffuser-1/experiments/v2; PY=/home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python; L=logs/queue_main.log
log() { echo "[$(date +%FT%T)] $*" >> $L; }
until grep -q "queue2 done" $L; do sleep 60; done
CFG=pacond_seed42 NAME=pacond SEED=42 PLAN=s14_pacond_s42.json ./chain_arm.sh; log "pacond rc=$?"
