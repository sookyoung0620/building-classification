#!/bin/bash
# 6:2:2 24개가 모두 끝나면, 6:2:2 의 validation accuracy 가 높은 조합 순서(동점이면 valid loss 낮은 순)로 8:1:1 24개를 실행
cd /home/soo/Intern_soogyung
export PY=/home/soo/miniconda3/envs/mcl/bin/python OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
OUTD=results_resnet34
while [ $(ls $OUTD/r34_622_*/metrics.json 2>/dev/null | wc -l) -lt 24 ]; do sleep 20; done
$PY - <<'P' > $OUTD/jobs_811_ordered.txt
import json,glob,re
R=[]
for f in glob.glob("results_resnet34/r34_622_*/metrics.json"):
    d=json.load(open(f)); R.append((-d["valid"]["acc"], d["valid"]["loss"], d["name"]))
R.sort()
jobs={l.split("NAME=")[1].split()[0]:l.strip() for l in open("results_resnet34/jobs.txt")}
for _,_,n in R:
    print(jobs[n.replace("r34_622","r34_811")])
P
run_one() { line="$1"; name=$(echo "$line" | sed -E 's/.*NAME=([^ ]+).*/\1/')
  [ -f $OUTD/$name/metrics.json ] && exit 0
  mkdir -p $OUTD/$name; env $line $PY exp_ls.py > $OUTD/$name/train.log 2>&1; }
export -f run_one; export OUTD
cat $OUTD/jobs_811_ordered.txt | xargs -P 4 -I{} bash -c 'run_one "{}"'
echo ALL_DONE > $OUTD/ALL_DONE
