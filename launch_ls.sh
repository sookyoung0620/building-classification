#!/bin/bash
# label smoothing(0.1) + 새 지표 실험. 6:2:2 전체 -> 8:1:1 전체 순서 (각 28개 = 모델/입력크기 7 x 증강 2 x 스케줄러 2).
# results_final 의 구성에서 255px -> 256px. 결과는 results_final_ls/<분할>_<모델>_<px>_<증강>_<스케줄러>/ . 4개씩 병렬, 재실행 시 끝난 것은 건너뜀.
cd /home/soo/Intern_soogyung
export PY=/home/soo/miniconda3/envs/mcl/bin/python OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
OUTD=results_final_ls; mkdir -p $OUTD
jobs=()
for sp in 622 811; do
  if [ $sp = 622 ]; then R="TR=6 VA=8"; else R="TR=8 VA=9"; fi
  for m in resnet mobilenet; do for img in 256 128 64; do for aug in basic strong; do for sc in cosine none; do
    jobs+=("NAME=${sp}_${m}_${img}_${aug}_${sc} MODEL=$m IMG=$img AUG=$aug SCHED=$sc $R"); done; done; done; done
  for aug in basic strong; do for sc in cosine none; do
    jobs+=("NAME=${sp}_cnn_64_${aug}_${sc} MODEL=cnn IMG=64 AUG=$aug SCHED=$sc $R"); done; done
done
printf '%s\n' "${jobs[@]}" > $OUTD/jobs.txt
run_one() { line="$1"; name=$(echo "$line" | sed -E 's/.*NAME=([^ ]+).*/\1/')
  [ -f $OUTD/$name/metrics.json ] && exit 0
  mkdir -p $OUTD/$name; env $line $PY exp_ls.py > $OUTD/$name/train.log 2>&1; }
export -f run_one; export OUTD
cat $OUTD/jobs.txt | xargs -P 4 -I{} bash -c 'run_one "{}"'
echo ALL_DONE > $OUTD/ALL_DONE
