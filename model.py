# ============================================================
# model.py : 모델 구조(nn.Module) 정의 + 가중치 저장/로드 헬퍼
#   - 사전학습 가중치 금지 -> 처음부터(from scratch) 학습
#   - model.pt 용량 + 소스 합쳐 50MB 이하 -> 파라미터 약 12M(float32) 이하
# ============================================================
import torch
import torch.nn as nn

#모델 구조 정의
class BuildingClassifier(nn.Module):

    def __init__(self, num_classes=5, in_channels=3, img_size=64, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 20, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(20, 50, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
       
        flat_dim = 50 * (img_size // 4) * (img_size // 4)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),           
            nn.Linear(flat_dim, 500),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(500, num_classes),
        )

    def forward(self, x):                 # x: (batch, in_channels, img_size, img_size)
        return self.classifier(self.features(x))


# ---------------- 작은 ResNet (사전학습 X, 처음부터 학습) ----------------
class BasicBlock(nn.Module):

    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:      # 크기/채널이 달라지면 1x1 conv 로 맞춰서 더한다
            self.shortcut = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + self.shortcut(x))


class ResNetSmall(nn.Module):


    def __init__(self, num_classes=5, in_channels=3, base=32, dropout=0.3, blocks=(2, 2, 2, 2), imagenet_stem=False):   # blocks (3,4,6,3) = ResNet-34 구조
        super().__init__()
        if imagenet_stem:    # 원래 ResNet 의 stem: Conv7x7 stride2 + MaxPool (해상도 1/4 로 시작)
            self.stem = nn.Sequential(nn.Conv2d(in_channels, base, 7, 2, 3, bias=False), nn.BatchNorm2d(base), nn.ReLU(),
                                      nn.MaxPool2d(3, 2, 1))
        else:
            self.stem = nn.Sequential(nn.Conv2d(in_channels, base, 3, 1, 1, bias=False), nn.BatchNorm2d(base), nn.ReLU())
        chans, layers, in_ch = [base, base * 2, base * 4, base * 8], [], base
        for i, ch in enumerate(chans):
            stride = 1 if i == 0 else 2          # 2,3,4번째 stage 에서 해상도 1/2, 채널 2배
            layers.append(BasicBlock(in_ch, ch, stride))
            layers += [BasicBlock(ch, ch, 1) for _ in range(blocks[i] - 1)]
            in_ch = ch
        self.layers = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_ch, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.head(self.layers(self.stem(x)))


# ---------------- ResNet-50 (He et al. 2016, ResNet v1 bottleneck [3,4,6,3], 사전학습 X) ----------------
class Bottleneck(nn.Module):

    def __init__(self, in_ch, mid, stride):
        super().__init__()
        out = mid * 4
        self.body = nn.Sequential(nn.Conv2d(in_ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(),
                                  nn.Conv2d(mid, mid, 3, stride, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(),
                                  nn.Conv2d(mid, out, 1, bias=False), nn.BatchNorm2d(out))
        self.short = nn.Identity() if (stride == 1 and in_ch == out) else nn.Sequential(
            nn.Conv2d(in_ch, out, 1, stride, bias=False), nn.BatchNorm2d(out))
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.body(x) + self.short(x))


class ResNet50(nn.Module):

    def __init__(self, num_classes=5, in_channels=3, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(),
                                  nn.MaxPool2d(3, 2, 1))
        layers, in_ch = [], 64
        for i, (mid, n) in enumerate(zip([64, 128, 256, 512], [3, 4, 6, 3])):
            for j in range(n):
                layers.append(Bottleneck(in_ch, mid, 2 if (j == 0 and i > 0) else 1)); in_ch = mid * 4
        self.layers = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_ch, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.head(self.layers(self.stem(x)))


# ---------------- MobileNetV2 (사전학습 X, 처음부터 학습) ----------------
class InvertedResidual(nn.Module):


    def __init__(self, in_ch, out_ch, stride, expand):
        super().__init__()
        mid = in_ch * expand
        layers = []
        if expand != 1:
            layers += [nn.Conv2d(in_ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU6()]
        layers += [nn.Conv2d(mid, mid, 3, stride, 1, groups=mid, bias=False), nn.BatchNorm2d(mid), nn.ReLU6(),   # depthwise
                   nn.Conv2d(mid, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch)]
        self.block = nn.Sequential(*layers)
        self.use_skip = stride == 1 and in_ch == out_ch

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_skip else out


class MobileNetSmall(nn.Module):

    SETTING = [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)]

    def __init__(self, num_classes=5, in_channels=3, dropout=0.3):
        super().__init__()
        layers = [nn.Conv2d(in_channels, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU6()]
        in_ch = 32
        for t, c, n, s in self.SETTING:
            for i in range(n):
                layers.append(InvertedResidual(in_ch, c, s if i == 0 else 1, t))
                in_ch = c
        layers += [nn.Conv2d(in_ch, 1280, 1, bias=False), nn.BatchNorm2d(1280), nn.ReLU6()]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(1280, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")

    def forward(self, x):
        return self.head(self.features(x))


def build_model(cfg):

    if cfg.get("model") == "resnet50":
        return ResNet50(cfg["num_classes"], cfg["in_channels"], cfg["dropout"])
    if cfg.get("model") == "resnet34_orig":    # 원래 ResNet-34: 폭 64 + 7x7 stem + MaxPool (cfg["base"] 는 무시)
        return ResNetSmall(cfg["num_classes"], cfg["in_channels"], 64, cfg["dropout"], blocks=(3, 4, 6, 3), imagenet_stem=True)
    if cfg.get("model") == "resnet34":
        return ResNetSmall(cfg["num_classes"], cfg["in_channels"], cfg["base"], cfg["dropout"], blocks=(3, 4, 6, 3))
    if cfg.get("model") == "mobilenet":
        return MobileNetSmall(cfg["num_classes"], cfg["in_channels"], cfg["dropout"])
    if cfg.get("model") == "resnet":
        return ResNetSmall(cfg["num_classes"], cfg["in_channels"], cfg["base"], cfg["dropout"])
    return BuildingClassifier(cfg["num_classes"], cfg["in_channels"], cfg["img_size"], cfg["dropout"])


def count_parameters(model): #학습 가능한 파라미터 수. float32 기준 용량(MB) = 파라미터 수 * 4 / 1024^2  (50MB 제약 확인용)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(model, path="model.pt", cfg=None): #가중치와 구조 설정(cfg)을 함께 저장
    torch.save({"state_dict": model.state_dict(), "cfg": cfg}, path)


def load_checkpoint(path="model.pt", device="cpu"): #저장된 cfg 로 같은 구조를 만들고 가중치를 넣은 뒤 eval 모드로 반환 (run.py 용)
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["cfg"]
    model = build_model(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, cfg


