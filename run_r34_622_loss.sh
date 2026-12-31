#!/bin/bash
# 6:2:2 상위 4개 조합을 valid loss 기준 저장(SELECT=loss)으로 다시 학습 -> 끝나면 멈춰 둔 8:1:1 큐 재개
cd /home/soo/Intern_soogyung
export PY=/home/soo/miniconda3/envs/mcl/bin/python OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 SELECT=loss
OUTD=results_resnet34_622_loss; mkdir -p $OUTD
cat > $OUTD/jobs.txt <<'J'
NAME=r34_622_noes_basic_cosine_bs16 MODEL=resnet34 IMG=128 AUG=basic SCHED=cosine BS=16 PATIENCE=100000 OUT=results_resnet34_622_loss TR=6 VA=8
NAME=r34_622_noes_strong_cosine_bs32 MODEL=resnet34 IMG=128 AUG=strong SCHED=cosine BS=32 PATIENCE=100000 OUT=results_resnet34_622_loss TR=6 VA=8
NAME=r34_622_noes_basic_none_bs64 MODEL=resnet34 IMG=128 AUG=basic SCHED=none BS=64 PATIENCE=100000 OUT=results_resnet34_622_loss TR=6 VA=8
NAME=r34_622_noes_strong_cosine_bs16 MODEL=resnet34 IMG=128 AUG=strong SCHED=cosine BS=16 PATIENCE=100000 OUT=results_resnet34_622_loss TR=6 VA=8
J
run_one() { line="$1"; name=$(echo "$line" | sed -E 's/.*NAME=([^ ]+).*/\1/')
  [ -f $OUTD/$name/metrics.json ] && exit 0
  mkdir -p $OUTD/$name; env $line $PY exp_ls.py > $OUTD/$name/train.log 2>&1; }
export -f run_one; export OUTD
cat $OUTD/jobs.txt | xargs -P 4 -I{} bash -c 'run_one "{}"'
echo 622_LOSS_DONE > $OUTD/DONE
echo "8:1:1 큐 재개"; kill -CONT $(cat paused_pids_r34.txt)
