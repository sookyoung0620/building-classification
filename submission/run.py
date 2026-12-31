# ============================================================
# run.py : 추론 전용 (학습 코드 없음). 이 폴더에서  python run.py  로 실행 -> prediction.csv
# python run.py 테스트폴더경로    : 지정한 폴더의 jpg 전부를 예측
# 이미 테스트 폴더 경로라면 python run.py 로 가능 
# ============================================================
import csv
import os
import sys
import time

import torch

from load import CLASS_NAMES, load_test_images
from model import load_checkpoint
from preprocessing import load_image

MODEL_PATH = "model.pt"
OUT_PATH = "prediction.csv"
BATCH_SIZE = 32
TEST_DIR_CANDIDATES = ["test", "data/test", "data", "."]     


def find_test_images():
    if len(sys.argv) > 1:
        return load_test_images(sys.argv[1])
    for d in TEST_DIR_CANDIDATES:
        paths = load_test_images(d)
        if paths:
            return paths
    return []


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) 학습한 모델 불러오기 (eval 모드)
    model, cfg = load_checkpoint(MODEL_PATH, device)

    # 2) 테스트 이미지 경로
    paths = find_test_images()
    assert paths, "테스트 이미지(jpg)를 찾지 못했습니다. python run.py 테스트폴더경로 로 실행하세요."

    # 3) 배치로 추론 -> argmax -> 클래스 코드(B01~B05)
    preds = []
    start = time.time()
    with torch.no_grad():
        for i in range(0, len(paths), BATCH_SIZE):
            batch = torch.stack([load_image(p, cfg["img_size"]) for p in paths[i:i + BATCH_SIZE]])
            preds.extend(model(batch.to(device)).argmax(1).cpu().tolist())
    elapsed = time.time() - start

    # 4) prediction.csv 저장 (filename, label)
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        for p, c in zip(paths, preds):
            writer.writerow([os.path.basename(p), CLASS_NAMES[c]])
    #이미지 추론 시간 제약 조건 확인용
    print(f"{len(paths)}장 예측 완료 -> {OUT_PATH}  (이미지 1장당 평균 {elapsed / len(paths) * 1000:.1f} ms)")

    # 5) 파일명이 B01_001.jpg 처럼 정답을 담고 있을 때만 정확도 출력 (정답이 없으면 건너뜀)
    answers = [os.path.basename(p).split("_")[0] for p in paths]
    if all(a in CLASS_NAMES for a in answers):
        correct = sum(CLASS_NAMES[c] == a for c, a in zip(preds, answers))
        print(f"test accuracy (파일명 기준): {correct / len(paths):.4f}  ({correct}/{len(paths)})")

        # macro-F1 - 추가 참고용 
        pred_labels = [CLASS_NAMES[c] for c in preds]
        f1_list = []
        for name in CLASS_NAMES:
            tp = sum(p == name and a == name for p, a in zip(pred_labels, answers))
            pred_n, true_n = pred_labels.count(name), answers.count(name)
            if pred_n == 0 and true_n == 0:
                continue
            precision = tp / pred_n if pred_n else 0.0
            recall = tp / true_n if true_n else 0.0
            f1_list.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        print(f"test macro-F1  (파일명 기준): {sum(f1_list) / len(f1_list):.4f}")


if __name__ == "__main__":
    main()
