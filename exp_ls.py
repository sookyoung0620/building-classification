# ============================================================
# exp_ls.py : label smoothing + (train/valid/test accuracy, macro-F1) 기록용 실험 스크립트
#   기존 train.py / load.py / model.py / preprocessing.py 는 수정하지 않고 가져다 쓴다.
#   설정은 환경변수로 받는다:
#     NAME(필수) MODEL(resnet|mobilenet|cnn) IMG AUG(basic|strong) SCHED(none|cosine)
#     TR VA (분할 경계 %, 622 -> TR=6 VA=8 / 811 -> TR=8 VA=9)  LS(label smoothing, 기본 0.1)
#     DROPOUT  OUT(결과 폴더, 기본 results_final_ls)  EPOCHS(스모크 테스트용)
#   평가용 loss 는 label smoothing 없는 일반 CrossEntropy (이전 결과와 비교 가능), 학습 loss 만 smoothing 적용.
#   최종 지표는 best valid acc 가중치로, eval 모드 + 증강 없음 상태에서 train/valid/test 를 각각 측정한다.
# ============================================================
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import BuildingDataset, CLASS_NAMES, make_class_images
from model import build_model, count_parameters, save_checkpoint
from preprocessing import augment_image, augment_image_strong
from train import plot_confusion_matrix, plot_curves, set_seed

ROOT = os.path.dirname(os.path.abspath(__file__))
E = os.environ.get
NAME, MODEL, IMG = E("NAME"), E("MODEL", "resnet"), int(E("IMG", 128))
AUG, SCHED, LS = E("AUG", "strong"), E("SCHED", "cosine"), float(E("LS", 0.1))
TR, VA = int(E("TR", 8)), int(E("VA", 9))
DROPOUT = float(E("DROPOUT", 0.5 if MODEL == "cnn" else 0.3))
EPOCHS, PATIENCE, SEED = int(E("EPOCHS", 200)), int(E("PATIENCE", 20)), 42
OUT = os.path.join(E("OUT", os.path.join(ROOT, "results_final_ls")), NAME)
CFG = dict(num_classes=5, in_channels=3, img_size=IMG, batch_size=int(E("BS", 36)), epochs=EPOCHS, lr=1e-3, seed=SEED,
           model=MODEL, base=32, dropout=DROPOUT, aug=AUG, sched=SCHED, label_smoothing=LS, split=f"{TR}:{VA}", select=E("SELECT", "acc"))


class DS(BuildingDataset):
    """BuildingDataset 에 증강 함수를 고를 수 있게 한 것 (원본은 strong 고정)."""
    def __init__(self, class_images, img_size, aug_fn=None):
        super().__init__(class_images, img_size, augment=False)
        self.aug_fn = aug_fn

    def __getitem__(self, i):
        x = self.images[i]
        return (self.aug_fn(x) if self.aug_fn else x), self.labels[i]


def split(class_images):
    """DatasetSplitter 와 같은 규칙(클래스별 seed42 셔플)에 경계(TR,VA)만 바꾼 것. 6:2:2 -> 6,8 / 8:1:1 -> 8,9"""
    rng = random.Random(SEED)
    tr, va, te = {}, {}, {}
    for c, paths in sorted(class_images.items()):
        im = sorted(paths); rng.shuffle(im)
        a, b = len(im) * TR // 10, len(im) * VA // 10
        tr[c], va[c], te[c] = im[:a], im[a:b], im[b:]
    return tr, va, te


def macro_f1(y, p, k=5):
    cm = np.zeros((k, k), dtype=int)
    for t, q in zip(y, p): cm[t, q] += 1
    f1, rec, prec = [], [], []
    for i in range(k):
        tp = cm[i, i]; r = tp / max(cm[i].sum(), 1); pr = tp / max(cm[:, i].sum(), 1)
        rec.append(float(r)); prec.append(float(pr)); f1.append(float(2 * pr * r / (pr + r)) if pr + r > 0 else 0.0)
    return float(np.mean(f1)), f1, rec, prec


@torch.no_grad()
def run_eval(model, loader, crit, device):
    model.eval(); loss, y, p = 0.0, [], []
    for x, t in loader:
        out = model(x.to(device)); loss += crit(out, t.to(device)).item() * len(t)
        p += out.argmax(1).cpu().tolist(); y += t.tolist()
    y, p = np.array(y), np.array(p)
    mf, f1, rec, prec = macro_f1(y, p)
    return {"loss": loss / len(y), "acc": float((y == p).mean()), "macro_f1": mf, "f1_per_class": f1,
            "recall_per_class": rec, "precision_per_class": prec, "n": int(len(y))}, y, p


def train_epoch(model, loader, crit, opt, device):
    model.train(); loss, ok, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad(); out = model(x); l = crit(out, y); l.backward(); opt.step()
        loss += l.item() * len(y); ok += (out.argmax(1) == y).sum().item(); n += len(y)
    return loss / n, ok / n


def main():
    os.makedirs(OUT, exist_ok=True)
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_ci, va_ci, te_ci = split(make_class_images(os.path.join(ROOT, "data/shared")))
    from preprocessing import DatasetSplitter
    DatasetSplitter(SEED).summary(tr_ci, va_ci, te_ci)
    DatasetSplitter(SEED).save(tr_ci, va_ci, te_ci, os.path.join(OUT, "split.csv"))
    aug_fn = augment_image_strong if AUG == "strong" else augment_image
    ds_tr, ds_tr_plain = DS(tr_ci, IMG, aug_fn), None
    ds_tr_plain = DS(tr_ci, IMG); ds_tr_plain.images = ds_tr.images        # 같은 텐서를 공유 (증강 없음)
    mk = lambda d, sh: DataLoader(d, batch_size=CFG["batch_size"], shuffle=sh)
    L_tr, L_trp = mk(ds_tr, True), mk(ds_tr_plain, False)
    L_va, L_te = mk(DS(va_ci, IMG), False), mk(DS(te_ci, IMG), False)

    model = build_model(CFG).to(device)
    print(f"{NAME} | {CFG}\ndevice={device}, params={count_parameters(model):,} ({count_parameters(model) * 4 / 1024**2:.1f}MB)", flush=True)
    crit_train, crit_eval = nn.CrossEntropyLoss(label_smoothing=LS), nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS) if SCHED == "cosine" else None

    SELECT = E("SELECT", "acc")      # 저장할 epoch 의 기준: acc(valid acc 최고, 기본) / loss(valid loss 최저)
    best, bad, hist, ckpt = (float("inf") if SELECT == "loss" else 0.0), 0, [], os.path.join(OUT, "model.pt")
    for ep in range(1, EPOCHS + 1):
        tl, ta = train_epoch(model, L_tr, crit_train, opt, device)
        v, _, _ = run_eval(model, L_va, crit_eval, device)
        if sch: sch.step()
        hist.append((tl, ta, v["loss"], v["acc"]))
        print(f"[{ep:2d}/{EPOCHS}] train loss {tl:.4f} acc {ta:.3f} | valid loss {v['loss']:.4f} acc {v['acc']:.3f} f1 {v['macro_f1']:.3f}", flush=True)
        if (v["loss"] < best) if SELECT == "loss" else (v["acc"] > best):
            best, bad, best_ep = (v["loss"] if SELECT == "loss" else v["acc"]), 0, ep
            save_checkpoint(model, ckpt, CFG)
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"early stopping: {PATIENCE} epoch 동안 valid acc 개선 없음 (epoch {ep} 에서 중단)"); break

    model.load_state_dict(torch.load(ckpt, map_location=device)["state_dict"])
    res = {"name": NAME, "config": CFG, "params": count_parameters(model), "epochs_run": len(hist), "best_epoch": best_ep}
    for k, loader in (("train", L_trp), ("valid", L_va), ("test", L_te)):
        res[k], y, p = run_eval(model, loader, crit_eval, device)
        if k == "test": y_t, p_t = y, p
    json.dump(res, open(os.path.join(OUT, "metrics.json"), "w"), ensure_ascii=False, indent=1)
    print(f"best epoch {best_ep} | " + " | ".join(f"{k} acc {res[k]['acc']:.3f} f1 {res[k]['macro_f1']:.3f}" for k in ("train", "valid", "test")))
    plot_curves(hist, os.path.join(OUT, "curves.png"))
    plot_confusion_matrix(y_t, p_t, CLASS_NAMES, os.path.join(OUT, "confusion_matrix.png"))


if __name__ == "__main__":
    main()
