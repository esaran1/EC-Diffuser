#!/bin/bash
# Paired closed-loop comparison of an attention arm (X_10k) vs the matched control ctl10k, NFE4 FP16.
# Usage: compare_arm.sh ARM [wait]   (wait: block until chain_s3 logs "eval ARM rc=")
ARM=$1; V2=/home/jren313/EC-Diffuser-1/experiments/v2
if [ "$2" = wait ]; then until grep -q "eval $ARM rc=\|abort stage" $V2/logs/chain_s3.log; do sleep 180; done; fi
grep "train \|eval \|abort" $V2/logs/chain_s3.log | tail -4
cd $V2/../submission; SUB_UNITS=results/units_v3 python3 -c "
import analyze as A
for ne,Rs in (('3',('1','2')),('4',('1',))):
  a=A.vec('${ARM}_10k',ne,'4:euler:fp16',Rs); b=A.vec('ctl10k',ne,'4:euler:fp16',Rs)
  if a is not None: print('$ARM c'+ne, A.fmt(A.pair(a,b)), 'per-set', [round(100*(A.vec('${ARM}_10k',ne,'4:euler:fp16',Rs,sets=[s]).mean()-A.vec('ctl10k',ne,'4:euler:fp16',Rs,sets=[s]).mean()),1) for s in A.SETS])
"
python3 $V2/spend.py | tail -1
if grep -q "train ${ARM}_ext rc=0" $V2/logs/chain_s3.log; then
  CUDA_VISIBLE_DEVICES= nice -n 10 /home/jren313/miniconda3/envs/ecdiffuser-linux/bin/python $V2/attn/flow_compare.py ${ARM}_10k=attn_${ARM}_ext 2>&1 | grep -E "^${ARM}|Error"
fi
