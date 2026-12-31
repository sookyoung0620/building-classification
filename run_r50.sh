#!/bin/bash
# ResNet-50 48개 (분할2 x ES유무2 x 증강2 x 스케줄러2 x 배치3). 끝나면 멈춰둔 results_final_ls 큐를 SIGCONT 로 재개.
cd /home/soo/Intern_soogyung
export PY=/home/soo/miniconda3/envs/mcl/bin/python OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
OUTD=results_resnet50; mkdir -p $OUTD
jobs=()
for sp in 622 811; do
  if [ $sp = 622 ]; then R="TR=6 VA=8"; else R="TR=8 VA=9"; fi
  for es in es noes; do if [ $es = es ]; then P=20; else P=100000; fi
    for aug in basic strong; do for sc in cosine none; do for bs in 32 64 16; do
      jobs+=("NAME=r50_${sp}_${es}_${aug}_${sc}_bs${bs} MODEL=resnet50 IMG=128 AUG=$aug SCHED=$sc BS=$bs PATIENCE=$P OUT=$OUTD $R"); done; done; done; done
done
printf '%s\n' "${jobs[@]}" > $OUTD/jobs.txt
run_one() { line="$1"; name=$(echo "$line" | sed -E 's/.*NAME=([^ ]+).*/\1/')
  [ -f $OUTD/$name/metrics.json ] && exit 0
  mkdir -p $OUTD/$name; env $line $PY exp_ls.py > $OUTD/$name/train.log 2>&1; }
export -f run_one; export OUTD
cat $OUTD/jobs.txt | xargs -P 4 -I{} bash -c 'run_one "{}"'
echo ALL_DONE > $OUTD/ALL_DONE
echo "resuming paused queue"; kill -CONT $(cat paused_pids.txt) 2>/dev/null
