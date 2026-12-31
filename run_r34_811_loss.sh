#!/bin/bash
# 8:1:1 24개 (6:2:2 valid acc 순서), 저장 epoch 기준 = valid loss 최저 (SELECT=loss; ES 있음 조합은 patience 도 valid loss 기준)
cd /home/soo/Intern_soogyung
export PY=/home/soo/miniconda3/envs/mcl/bin/python OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 SELECT=loss
OUTD=results_resnet34
run_one() { line="$1"; name=$(echo "$line" | sed -E 's/.*NAME=([^ ]+).*/\1/')
  [ -f $OUTD/$name/metrics.json ] && exit 0
  mkdir -p $OUTD/$name; env $line $PY exp_ls.py > $OUTD/$name/train.log 2>&1; }
export -f run_one; export OUTD
cat $OUTD/jobs_811_ordered.txt | xargs -P 4 -I{} bash -c 'run_one "{}"'
echo ALL_DONE > $OUTD/ALL_DONE
