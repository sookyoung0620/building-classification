# ============================================================
# run.py : 추론 전용. 실행: Intern_soogyung 폴더에서  python run.py
#   - 학습 코드 절대 포함 X. model/preprocessing/load 만 import
#   - 결과: prediction.csv
#   - 기본: split.csv 의 test 이미지를 예측.  다른 폴더를 쓰려면:  python run.py 테스트폴더경로
# ============================================================
import csv
import os
import sys
import time

import torch

from load import CLASS_NAMES, load_split_test_images, load_test_images
from model import load_checkpoint
from preprocessing import load_image

SPLIT_FILE = "split.csv"        # train.py 가 저장한 분할 파일 (여기서 test 로 나눈 이미지를 사용)
DATA_DIR = "data/shared"
MODEL_PATH = "model.pt"
OUT_PATH = "prediction.csv"
BATCH_SIZE = 32


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) 학습한 모델 불러오기 (eval 모드)
    model, cfg = load_checkpoint(MODEL_PATH, device)

    # 2) 테스트 이미지 경로
    if len(sys.argv) > 1:                       # python run.py 폴더경로  -> 그 폴더의 jpg 전부
        paths = load_test_images(sys.argv[1])
    else:                                       # python run.py           -> split.csv 의 test 이미지
        paths = load_split_test_images(SPLIT_FILE, DATA_DIR)
    assert paths, "테스트 이미지를 찾지 못했습니다"

    # 3) 배치로 추론 -> argmax -> 클래스 코드(B01~B05)
    preds = []
    start = time.time()
    with torch.no_grad():
        for i in range(0, len(paths), BATCH_SIZE):
            batch = torch.stack([load_image(p, cfg["img_size"]) for p in paths[i:i + BATCH_SIZE]])
            preds.extend(model(batch.to(device)).argmax(1).cpu().tolist())
    elapsed = time.time() - start

    # 4) prediction.csv 저장
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        for p, c in zip(paths, preds):
            writer.writerow([os.path.basename(p), CLASS_NAMES[c]])

    print(f"{len(paths)}장 예측 완료 -> {OUT_PATH}  (이미지 1장당 평균 {elapsed / len(paths) * 1000:.1f} ms)")

    # 5) 파일명이 B01_001.jpg 처럼 정답을 담고 있을 때만 정확도 출력 (숨겨진 테스트 파일명에 정답이 없으면 건너뜀)
    answers = [os.path.basename(p).split("_")[0] for p in paths]
    if all(a in CLASS_NAMES for a in answers):
        correct = sum(CLASS_NAMES[c] == a for c, a in zip(preds, answers))
        print(f"test accuracy (파일명 기준): {correct / len(paths):.3f}  ({correct}/{len(paths)})")


if __name__ == "__main__":
    main()
