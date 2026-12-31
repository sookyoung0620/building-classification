# ------------------------------------------------------------
# [이미지 전처리] 이미지 사이즈
# ------------------------------------------------------------
import csv
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMG_SIZE = 128     


def load_image(path, img_size=IMG_SIZE):
    with Image.open(path) as im:
        im = im.convert("RGB").resize((img_size, img_size), Image.BILINEAR)
    x = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(x).permute(2, 0, 1)


# ------------------------------------------------------------
# [데이터 증강] (학습에서만 사용, run.py 추론에서는 사용하지 않음)
# ------------------------------------------------------------
def augment_image_strong(x):
    _, H, W = x.shape

    # 1) 좌우 반전 (50% 확률)
    if torch.rand(1).item() < 0.5:
        x = x.flip(2)

    # 2) 랜덤 아핀: 회전/확대·축소/이동을 한 번에 적용, 비는 부분은 가장자리를 거울처럼 채움
    ang = (torch.rand(1).item() - 0.5) * 2 * math.radians(10)
    scale = 1 / (0.8 + torch.rand(1).item() * 0.4)
    tx, ty = ((torch.rand(2) - 0.5) * 0.24).tolist()
    theta = torch.tensor([[scale * math.cos(ang), -scale * math.sin(ang), tx],
                          [scale * math.sin(ang),  scale * math.cos(ang), ty]], dtype=torch.float32).unsqueeze(0)
    grid = F.affine_grid(theta, (1, 3, H, W), align_corners=False)
    x = F.grid_sample(x.unsqueeze(0), grid, mode="bilinear", padding_mode="reflection",
                      align_corners=False).squeeze(0)

    # 3) 밝기/대비 ±25%
    brightness = 1 + (torch.rand(1).item() - 0.5) * 0.5
    contrast = 1 + (torch.rand(1).item() - 0.5) * 0.5
    mean = x.mean()
    x = ((x - mean) * contrast + mean) * brightness

    # 4) 채도 ±30%: 흑백 이미지와의 비율을 바꿔 색을 진하게/연하게
    saturation = 1 + (torch.rand(1).item() - 0.5) * 0.6
    gray = x.mean(0, keepdim=True)
    x = (x - gray) * saturation + gray

    # 5) 랜덤 지우기(Cutout): 일부를 가려서 한 부분에만 의존하지 않게 함
    if torch.rand(1).item() < 0.5:
        area = H * W * (0.05 + torch.rand(1).item() * 0.15)
        h = int(min(H, max(4, math.sqrt(area) * (0.5 + torch.rand(1).item()))))
        w = int(min(W, max(4, area / h)))
        top = torch.randint(0, H - h + 1, (1,)).item()
        left = torch.randint(0, W - w + 1, (1,)).item()
        x = x.clone()
        x[:, top:top + h, left:left + w] = x.mean()
    return x.clamp(0, 1)


# ------------------------------------------------------------
# [데이터 분할] Train / Valid / Test = 6 : 2 : 2   (추론에는 사용x)
#  - 클래스 비율 그대로 유지
# ------------------------------------------------------------
class DatasetSplitter:
    def __init__(self, seed=42):
        self.seed = seed

    #train:valid:test = 6:2:2 분할
    def split(self, class_images):
        rng = random.Random(self.seed)
        train, valid, test = {}, {}, {}

        for class_id, paths in sorted(class_images.items()):
            images = sorted(paths)
            rng.shuffle(images)

            train_end = len(images) * 6 // 10
            valid_end = len(images) * 8 // 10

            train[class_id] = images[:train_end]
            valid[class_id] = images[train_end:valid_end]
            test[class_id] = images[valid_end:]

        return train, valid, test

    #분할 결과 csv에 저장
    def save(self, train, valid, test, out_path="split.csv"):
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["file", "label", "split"])
            for name, part in (("train", train), ("valid", valid), ("test", test)):
                for class_id, paths in part.items():
                    for p in paths:
                        writer.writerow([os.path.basename(p), class_id, name])

    #class 별 장수 확인용
    def summary(self, train, valid, test):
        print(f"{'class':<6}{'train':>6}{'valid':>6}{'test':>6}{'total':>7}")
        for class_id in sorted(train):
            a, b, c = len(train[class_id]), len(valid[class_id]), len(test[class_id])
            print(f"{class_id:<6}{a:>6}{b:>6}{c:>6}{a + b + c:>7}")
        n = [sum(len(v) for v in part.values()) for part in (train, valid, test)]
        print(f"{'total':<6}{n[0]:>6}{n[1]:>6}{n[2]:>6}{sum(n):>7}")
