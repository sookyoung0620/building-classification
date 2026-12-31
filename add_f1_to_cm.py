# 사용: python add_f1_to_cm.py <결과폴더> [입력크기=128]
# 결과폴더의 model.pt 와 split.csv 로 test 를 다시 예측해서, 제목에 accuracy / macro-F1 (소수점 둘째 자리) 이 들어간 confusion_matrix.png 로 덮어쓴다.
import csv, json, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import CLASS_NAMES, BuildingDataset, make_class_images
from model import load_checkpoint

D = sys.argv[1]; SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 128
rows = [r for r in csv.DictReader(open(D + "/split.csv")) if r["split"] == "test"]
ci = make_class_images("data/shared")
test = {c: [os.path.join("data/shared", r["file"]) for r in rows if r["label"] == c] for c in ci}
ds = BuildingDataset(test, img_size=SIZE)
X = torch.stack([ds[i][0] for i in range(len(ds))]); y = np.array(ds.labels)
model, _ = load_checkpoint(D + "/model.pt")
with torch.no_grad():
    p = torch.cat([model(X[i:i + 64]).argmax(1) for i in range(0, len(X), 64)]).numpy()
n = len(CLASS_NAMES); cm = np.zeros((n, n), int)
for a, b in zip(y, p): cm[a, b] += 1
rec = np.diag(cm) / cm.sum(1); pre = np.diag(cm) / np.maximum(cm.sum(0), 1)
f1 = 2 * pre * rec / np.maximum(pre + rec, 1e-12)
acc, mf1 = np.trace(cm) / cm.sum(), f1.mean()
m = json.load(open(D + "/metrics.json"))["test"]
print(f"계산: acc {acc:.4f} macroF1 {mf1:.4f} | metrics.json: acc {m['acc']:.4f} macroF1 {m['macro_f1']:.4f}")
fig, ax = plt.subplots(figsize=(6, 5)); im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(n), CLASS_NAMES); ax.set_yticks(range(n), CLASS_NAMES)
ax.set(xlabel="Predicted", ylabel="True", title=f"Confusion matrix (test)  accuracy: {acc:.2f}  macro-F1: {mf1:.2f}")
for i in range(n):
    for k in range(n):
        ax.text(k, i, cm[i, k], ha="center", va="center", color="white" if cm[i, k] > cm.max() / 2 else "black")
fig.colorbar(im); fig.tight_layout(); fig.savefig(D + "/confusion_matrix.png", dpi=150)
