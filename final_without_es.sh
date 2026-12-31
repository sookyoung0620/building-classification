#!/bin/bash
# results_final_ls 전체 56개가 끝나면 train acc(동률이면 train F1, valid acc) 상위 5개를 early stopping 없이 200 epoch 재학습 -> final_without_es/
cd /home/soo/Intern_soogyung
export PY=/home/soo/miniconda3/envs/mcl/bin/python OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
until [ -f results_final_ls/ALL_DONE ]; do sleep 60; done
$PY - <<'PY' > final_without_es_picks.txt
import json,glob
rows=[]
for f in glob.glob("results_final_ls/*/metrics.json"):
    m=json.load(open(f)); rows.append((m["train"]["acc"],m["train"]["macro_f1"],m["valid"]["acc"],m["name"]))
rows.sort(reverse=True)
for r in rows[:5]: print(r[3], f"train_acc={r[0]:.4f} train_f1={r[1]:.4f} valid_acc={r[2]:.4f}")
PY
cat final_without_es_picks.txt
mkdir -p final_without_es
while read name rest; do
  sp=${name%%_*}; r=${name#*_}; model=${r%%_*}; r=${r#*_}; img=${r%%_*}; r=${r#*_}; aug=${r%%_*}; sc=${r#*_}
  if [ $sp = 622 ]; then R="TR=6 VA=8"; else R="TR=8 VA=9"; fi
  [ -f final_without_es/$name/metrics.json ] && continue
  mkdir -p final_without_es/$name
  env NAME=$name MODEL=$model IMG=$img AUG=$aug SCHED=$sc $R PATIENCE=100000 OUT=final_without_es $PY exp_ls.py > final_without_es/$name/train.log 2>&1 &
done < final_without_es_picks.txt
wait
echo DONE > final_without_es/ALL_DONE
