# ============================================================
# train.py : (제출 X, 학습 전용) 모델을 학습하고 model.pt 저장
# ============================================================
import random

import numpy as np
import torch
import torch.nn as nn

from load import BuildingDataset, make_class_images, make_dataloader, CLASS_NAMES
from model import build_model, count_parameters, save_checkpoint
from preprocessing import DatasetSplitter, IMG_SIZE

DATA_DIR = "data/shared"
CFG = dict(num_classes=5, in_channels=3, img_size=IMG_SIZE,
           batch_size=36, epochs=200, lr=1e-3, seed=42,
           model="resnet", base=32, dropout=0.3)     # model: "resnet" / "mobilenet" / "cnn"(LeNet 계열, dropout=0.5 사용)
PATIENCE = 20       # early stopping: valid acc 가 이 epoch 수만큼 연속으로 최고 기록을 못 깨면 중단. None 이면 끔


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()              # 이전 배치의 gradient 지우기
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()                    # gradient 계산
        optimizer.step()                   # 가중치 갱신
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """valid/test 평가 (가중치 갱신 없음). (평균 loss, accuracy) 반환"""
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
#loader 전체의 (정답 라벨, 예측 라벨) 을 numpy 배열로 반환 -> confusion matrix
def predict(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        y_pred.extend(model(x.to(device)).argmax(1).cpu().tolist())
        y_true.extend(y.tolist())
    return np.array(y_true), np.array(y_pred)

#loss / accuracy 곡선 저장
def plot_curves(history, out_path="curves.png"):
    import matplotlib.pyplot as plt
    tr_loss, tr_acc, va_loss, va_acc = zip(*history)
    epochs = range(1, len(history) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, tr_loss, label="Train")
    axes[0].plot(epochs, va_loss, "--", label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Loss")
    axes[0].legend()
    axes[1].plot(epochs, tr_acc, label="Train")
    axes[1].plot(epochs, va_acc, "--", label="Validation")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)         # 서버에서도 되도록 plt.show() 대신 파일로 저장
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, class_names, out_path="confusion_matrix.png"):
    import matplotlib.pyplot as plt
    n = len(class_names)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    accuracy = np.trace(cm) / cm.sum()      # 대각선(맞춘 개수) 합 / 전체 개수

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n), class_names)
    ax.set_yticks(range(n), class_names)
    ax.set(xlabel="Predicted", ylabel="True", title=f"Confusion matrix (test)  accuracy: {accuracy:.3f}")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    # 클래스별 recall(정답 중 맞춘 비율) / precision(예측 중 맞은 비율)
    for i, name in enumerate(class_names):
        recall = cm[i, i] / max(cm[i].sum(), 1)
        precision = cm[i, i] / max(cm[:, i].sum(), 1)
        print(f"  {name}: recall {recall:.3f}  precision {precision:.3f}")
    return cm


def main():
    set_seed(CFG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) 데이터: 클래스별로 묶기 -> 6:2:2 분할 -> Dataset / DataLoader
    splitter = DatasetSplitter(seed=CFG["seed"])
    train_ci, valid_ci, test_ci = splitter.split(make_class_images(DATA_DIR))
    splitter.summary(train_ci, valid_ci, test_ci)
    splitter.save(train_ci, valid_ci, test_ci)                       # split.csv 로 기록

    train_loader = make_dataloader(BuildingDataset(train_ci, augment=True), CFG["batch_size"], shuffle=True)   # 증강은 train 에만
    valid_loader = make_dataloader(BuildingDataset(valid_ci), CFG["batch_size"], shuffle=False)
    test_loader = make_dataloader(BuildingDataset(test_ci), CFG["batch_size"], shuffle=False)

    # 2) 모델 / 손실 / 옵티마이저
    model = build_model(CFG).to(device)
    print(f"device={device}, params={count_parameters(model):,} ({count_parameters(model) * 4 / 1024**2:.1f}MB)")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["epochs"])   # 학습률을 코사인 곡선으로 0 근처까지 줄임

    # 3) 학습 루프: valid accuracy 가 최고인 epoch 의 가중치를 model.pt 로 저장
    best_val_acc = 0.0
    no_improve = 0                         # 최고 기록을 못 깬 epoch 가 몇 번 연속인지
    history = []
    for epoch in range(1, CFG["epochs"] + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, valid_loader, criterion, device)
        scheduler.step()                   # epoch 마다 학습률 갱신
        history.append((tr_loss, tr_acc, va_loss, va_acc))
        print(f"[{epoch:2d}/{CFG['epochs']}] train loss {tr_loss:.4f} acc {tr_acc:.3f} | "
              f"valid loss {va_loss:.4f} acc {va_acc:.3f}")
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            no_improve = 0
            save_checkpoint(model, "model.pt", CFG)
        else:
            no_improve += 1
            if PATIENCE and no_improve >= PATIENCE:     # early stopping
                print(f"early stopping: {PATIENCE} epoch 동안 valid acc 개선 없음 (epoch {epoch} 에서 중단)")
                break

    # 4) 최종 평가: best 가중치를 다시 불러 test 로 '딱 한 번'만 잰다 (튜닝에는 쓰지 않는다)
    model.load_state_dict(torch.load("model.pt", map_location=device)["state_dict"])
    te_loss, te_acc = evaluate(model, test_loader, criterion, device)
    print(f"best valid acc {best_val_acc:.3f} | test loss {te_loss:.4f} acc {te_acc:.3f}")

    # 5) 결과 확인용 그림 저장 (curves.png, confusion_matrix.png)
    plot_curves(history)
    y_true, y_pred = predict(model, test_loader, device)
    plot_confusion_matrix(y_true, y_pred, CLASS_NAMES)

if __name__ == "__main__":
    main()
