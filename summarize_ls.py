# results_final_ls/*/metrics.json -> summary.csv / summary.md  (train/valid/test accuracy, macro-F1)
import glob, json, os, sys
D = sys.argv[1] if len(sys.argv) > 1 else "results_final_ls"
rows = []
for f in sorted(glob.glob(f"{D}/*/metrics.json")):
    r = json.load(open(f)); c = r["config"]
    rows.append({"name": r["name"], "split": c["split"], "model": c["model"], "img": c["img_size"], "aug": c["aug"], "sched": c["sched"],
                 "ls": c["label_smoothing"], "params_M": round(r["params"] / 1e6, 2), "epochs": r["epochs_run"], "best_ep": r["best_epoch"],
                 **{f"{k}_{m}": round(r[k][m], 4) for k in ("train", "valid", "test") for m in ("acc", "macro_f1")},
                 "test_loss": round(r["test"]["loss"], 4)})
import csv
if rows:
    with open(f"{D}/summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    h = "| 실험 | 모델 | px | 증강 | sched | best ep | Train acc | Train F1 | Valid acc | Valid F1 | Test acc | Test F1 |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    md = "# label smoothing(0.1) 실험 결과 (best valid acc 가중치, eval 모드·증강 없음, seed 42)\n\n"
    for sp, title in (("6:8", "6:2:2 분할"), ("8:9", "8:1:1 분할")):
        sub = sorted([r for r in rows if r["split"] == sp], key=lambda r: -r["test_acc"])
        if sub:
            md += f"## {title} (test acc 내림차순)\n\n" + h + "".join(
                f"| {r['name']} | {r['model']} | {r['img']} | {r['aug']} | {r['sched']} | {r['best_ep']}/{r['epochs']} | {r['train_acc']:.3f} | {r['train_macro_f1']:.3f} | "
                f"{r['valid_acc']:.3f} | {r['valid_macro_f1']:.3f} | **{r['test_acc']:.3f}** | {r['test_macro_f1']:.3f} |\n" for r in sub) + "\n"
    open(f"{D}/summary.md", "w").write(md)
print(f"{len(rows)} runs summarized -> {D}/summary.md")
