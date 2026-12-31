# ============================================================
# load.py  : "데이터를 읽어서 PyTorch가 먹을 수 있는 형태로 만드는" 파일
#   - 전처리 '규칙'은 preprocessing.py, 여기서는 '파일 읽기/묶기'만 담당
#   - run.py(추론)와 train.py(학습) 둘 다 이 파일을 import 한다
# ============================================================
import csv
import glob
import os

import torch
from torch.utils.data import DataLoader, Dataset

from preprocessing import IMG_SIZE, augment_image_strong, load_image

CLASS_NAMES = ["B01", "B02", "B03", "B04", "B05"]   


#파일명으로 건물 분류
def make_class_images(data_dir):
    class_images = {c: [] for c in CLASS_NAMES}
    for path in sorted(glob.glob(os.path.join(data_dir, "*.jpg"))):
        code = os.path.basename(path).split("_")[0]
        if code in class_images:
            class_images[code].append(path)
    return class_images

#이미지랑 정답 연결
class BuildingDataset(Dataset):
    def __init__(self, class_images, img_size=IMG_SIZE, augment=False):   # augment=True 는 train 에만
        self.augment = augment
        self.paths, self.labels = [], []
        for class_id, paths in sorted(class_images.items()):
            for p in paths:
                self.paths.append(p)
                self.labels.append(CLASS_NAMES.index(class_id))
        
        self.images = [load_image(p, img_size) for p in self.paths]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = self.images[i]
        if self.augment:
            x = augment_image_strong(x)        # 꺼낼 때마다 새로 변형 (원본은 그대로 보관)
        return x, self.labels[i]

#배치로 묶기
def make_dataloader(dataset, batch_size, shuffle):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def load_test_images(test_dir): #run.py 용: 라벨 없이 jpg 경로만 정렬해서 반환
    return sorted(glob.glob(os.path.join(test_dir, "*.jpg")))


def load_split_test_images(split_file, data_dir): #split.csv 에서 split 이 test 인 이미지의 경로만 반환
    with open(split_file, newline="", encoding="utf-8") as f:
        files = [row["file"] for row in csv.DictReader(f) if row["split"] == "test"]
    return [os.path.join(data_dir, name) for name in sorted(files)]

