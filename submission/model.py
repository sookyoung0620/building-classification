# ============================================================
# model.py : 모델 구조(nn.Module) 정의 + 가중치 로드
#   - ResNet-34 기반 (BasicBlock 3-4-6-3), 채널 폭 32-64-128-256 (50MB 용량 제약에 맞춰 원래 폭 64 의 절반)
#   - 사전학습 가중치 없이 처음부터 학습한 가중치(model.pt)를 불러온다
# ============================================================
import torch
import torch.nn as nn

#ResNet-34 기반 (BasicBlock 3-4-6-3)
class BasicBlock(nn.Module):

    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:      
            self.shortcut = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + self.shortcut(x))


class ResNet34Small(nn.Module):
    def __init__(self, num_classes=5, in_channels=3, base=32, dropout=0.3, blocks=(3, 4, 6, 3)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_channels, base, 3, 1, 1, bias=False), nn.BatchNorm2d(base), nn.ReLU())
        chans, layers, in_ch = [base, base * 2, base * 4, base * 8], [], base
        for i, ch in enumerate(chans):
            stride = 1 if i == 0 else 2          
            layers.append(BasicBlock(in_ch, ch, stride))
            layers += [BasicBlock(ch, ch, 1) for _ in range(blocks[i] - 1)]
            in_ch = ch
        self.layers = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_ch, num_classes))

    def forward(self, x):                     
        return self.head(self.layers(self.stem(x)))

#저장된 cfg(학습 설정)로 같은 구조의 모델 만들기
def build_model(cfg):
    return ResNet34Small(cfg["num_classes"], cfg["in_channels"], cfg["base"], cfg["dropout"])

# model.pt(가중치 + cfg)를 읽어 eval 모드 모델과 cfg 를 반환
def load_checkpoint(path="model.pt", device="cpu"):
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["cfg"]
    model = build_model(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, cfg
