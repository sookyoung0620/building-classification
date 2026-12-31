# 고려대학교 과학캠퍼스 건물 분류 모델 학습 (보완본 초안)
인턴 윤수경

> 모든 수치는 `results_resnet34/r34_622_noes_strong_cosine_bs16/` 와 `submission/` 에서 직접 확인한 값이다. **[확인 필요]** 는 본인이 직접 확인/결정해서 채울 부분이다.
> 제출한 model.pt = valid accuracy 기준으로 저장된 가중치(166 epoch). valid loss 기준 재학습 결과(`results_resnet34_622_loss/`)는 제출물이 아니라 보조 분석이다.

---

## 1. 데이터 전처리

### 1.1 데이터 구성
- 고려대학교 과학캠퍼스 건물 5곳 이미지 총 1,201장 (B01 과학도서관 238, B02 아산이학관 240, B03 미래융합기술관 243, B04 정운오 IT 교양관 242, B05 생명과학관 서관 238). 클래스가 고르게 분포해 클래스 불균형 보정(가중치, 오버샘플링)은 사용하지 않았다.
- 모든 이미지는 512×512 JPG이다. **[확인 필요: EDA에서 낮/밤, 촬영 각도, 이미지 중복·손상 여부를 본 내용을 1~2문장으로]**

### 1.2 입력 변환
- RGB로 변환 → bilinear interpolation으로 128×128로 축소 → 픽셀값을 255.0으로 나누어 [0, 1] 범위로 변환.
- 채널별 평균/표준편차 정규화는 적용하지 않았다.
- 입력을 128×128로 정한 이유: 64×64보다 정확도가 높았고(8:1:1 ResNet 비교 실험), 256×256은 연산량이 4배인 데 비해 이득이 일정하지 않았으며, 전역 평균 풀링 구조라 입력 크기가 모델 용량에 영향을 주지 않는다. **[확인 필요: 위 비교 표를 부록에 첨부]**

### 1.3 Train / Validation / Test 분할
- 클래스별로 seed 42로 섞은 뒤 6:2:2로 나누어 클래스 비율을 유지했다: Train 718장, Validation 241장, Test 242장 (Test는 클래스별 48~49장).
- 원본에 분할이 없고 최종 평가는 비공개 test set으로 이루어지므로, 직접 만든 valid로 모델/하이퍼파라미터를 선택하고 직접 만든 test로 일반화 성능을 점검했다. 모든 실험은 같은 분할(`split.csv`)에서 수행했다.
- 한계: 학습에 쓰는 데이터가 전체의 60%라 전체를 쓰는 것보다 불리할 수 있다.

### 1.4 Train 데이터 증강 (Train에만 적용)
Kumar 등 [1]의 데이터 증강 기법을 참고했다. **[확인 필요: 논문에서 실제 참고한 내용을 본인 문장으로]**
| 변환 | 설정 | 적용 이유 |
|---|---|---|
| 좌우 반전 | 50% | 건물 촬영 방향이 좌우로 달라질 수 있음 |
| 아핀(회전/확대·축소/이동) | 회전 ±10°, 0.8~1.2배, 각 축 ±6% 이동, 빈 영역은 경계 픽셀 반사 | 촬영 거리·각도 차이 |
| 밝기/대비 | 각각 0.75~1.25배, 대비는 이미지 평균 기준 | 낮/밤 등 조명 차이 |
| 채도 | 회색조 기준 0.70~1.30배 | 날씨/시간대에 따른 색 차이 |
| Cutout | 50% 확률, 면적 5~20% 직사각형을 이미지 평균값으로 채움 | 일부가 가려져도 인식하도록 |
- 적용 순서: 좌우 반전 → 아핀 → 밝기/대비 → 채도 → Cutout.

---

## 2. 모델 구조

### 2.1 모델 선택 이유
- 사전학습 가중치 없이 약 700장으로 처음부터 학습하고 소스+모델 50MB, 1장 1초 이하 제약을 만족해야 한다.
- 비교한 모델: 기본 CNN(LeNet 계열), MobileNetV2, ResNet-18 계열, ResNet-34 계열, ResNet-50. 기본 CNN은 Flatten+Dense 때문에 입력을 키우면 용량이 급증(128px 약 98MB)하고 정확도도 낮았으며(64px, test 0.77~0.82), MobileNetV2는 ResNet 계열보다 대체로 낮았다. ResNet-50(폭 64)은 90MB로 50MB를 넘는다. **[확인 필요: 최종 비교 표(모델별 valid/test)를 부록으로]**
- ResNet은 skip connection 덕분에 깊어도 학습이 안정적이고, BatchNorm과 전역 평균 풀링을 써서 처음부터 학습이 가능하며, 채널 폭으로 용량을 조절할 수 있다.

### 2.2 구조
He 등 [2]의 ResNet-34를 기반으로 BasicBlock 배치(3, 4, 6, 3)는 유지했다. 원래 ResNet-34와 다른 점은 두 가지이다.
1. **채널 폭을 절반으로 줄였다(64,128,256,512 → 32,64,128,256).** 원래 폭은 파라미터 약 21.3M, 약 81MB로 50MB 제약을 넘는다.
2. **Stem을 7×7 stride 2 + MaxPool 대신 3×3 stride 1로 바꿨다.** 128×128의 작은 입력에서 초기에 해상도를 1/4로 줄이지 않기 위해서이다. (원래 stem과 직접 비교 실험은 하지 않았다.)

파라미터는 약 5.3M(float32 기준 20.3MB)이다.
| 단계 | Layer | Output (H,W,C) |
|---|---|---|
| Input | RGB | 128,128,3 |
| Stem | 3×3 Conv(stride 1)-BN-ReLU | 128,128,32 |
| Stage 1 | BasicBlock ×3 | 128,128,32 |
| Stage 2 | BasicBlock ×4 (첫 block stride 2) | 64,64,64 |
| Stage 3 | BasicBlock ×6 (첫 block stride 2) | 32,32,128 |
| Stage 4 | BasicBlock ×3 (첫 block stride 2) | 16,16,256 |
| GAP | 채널별 16×16 평균 | 1,1,256 |
| Classifier | Flatten-Dropout(0.3)-Linear(256→5) | 5 (logits) |

BasicBlock: Main = 3×3 Conv-BN-ReLU-3×3 Conv-BN, Shortcut = Identity(Stage 2~4의 첫 block은 1×1 Conv-BN), 두 경로를 더한 뒤 ReLU. 모든 Conv는 bias 없이 BN과 함께 사용, 학습 시 Conv 가중치는 Kaiming normal로 초기화했고 사전학습 가중치는 사용하지 않았다.

---

## 3. 학습 방법

| 항목 | 설정 |
|---|---|
| Optimizer | Adam (lr 1×10⁻³, 나머지 기본값, weight decay 없음) |
| Batch size | 16 |
| Train loss | Cross-Entropy + Label smoothing (ε = 0.1) |
| Validation / Test loss | Cross-Entropy (label smoothing 없음) |
| 스케줄러 | CosineAnnealingLR (T_max = 200, 최소 lr 0, epoch마다 갱신) |
| Epoch | 200, Early stopping 없음 |
| 규제 | Dropout 0.3, 데이터 증강, label smoothing, BatchNorm |
| 모델 선택 | **Validation accuracy가 가장 높은 epoch의 가중치를 저장 (동률이면 가장 이른 epoch)** → 166 epoch |
| 재현성 | 분할과 학습 모두 seed 42 (GPU 연산의 비결정성으로 같은 설정도 결과가 조금 달라질 수 있음) |
| 입력 | 128×128, Train에만 증강 |

- 선택한 이유(한 줄씩): Adam은 처음부터 학습할 때 하이퍼파라미터에 덜 민감하다. Cosine은 후반 학습률을 줄여 valid 곡선의 흔들림을 줄인다. 조기 종료를 쓰지 않은 것은 valid가 초반에 크게 흔들려 조기 종료가 우연한 구간에서 멈추는 경우가 있었고 cosine이 끝까지 진행되어야 하기 때문이다(ResNet-50 비교에서 ES 없음이 대체로 높았다). Label smoothing은 과신을 줄이기 위해 사용했고 단독 효과는 분리해 검증하지 않았다.

### 3.1 하이퍼파라미터 선택 과정
- ResNet-34(폭 32)를 **ES 유무(2) × 증강(기본/강한, 2) × 스케줄러(없음/cosine, 2) × batch size(16/32/64, 3) = 24개 조합**으로 같은 분할에서 학습해 validation 성능으로 비교했다. Test 결과는 선택에 사용하지 않았다.
- 본 모델(ES 없음, 강한 증강, cosine, batch 16)은 24개 중 valid accuracy 4위(0.934), valid loss 4위(0.328)이다. 1위는 기본 증강, cosine, batch 16 조합(valid accuracy 0.950, valid loss 0.308)이었다. 상위 4개 조합의 valid accuracy 차이(0.934~0.950)는 약 4장 이내라 서로 구분하기 어렵다. **[확인 필요: 이 조합을 최종으로 고른 이유를 본인 판단으로 쓸 것. 예: "상위권 조합 중 조명 변화에 강건하도록 강한 증강을 포함한 설정을 선택했다"]**

---

## 4. 실험 결과 및 분석

### 4.1 최종 모델 성능 (선택된 체크포인트, 166 epoch)
| 지표 | Train | Valid | Test |
|---|---|---|---|
| Accuracy | 1.000 | 0.934 | **0.955** (231/242) |
| Macro-F1 | 1.000 | 0.934 | **0.955** |
| Loss (CE) | 0.056 | 0.328 | 0.204 |
- Train 값은 증강 없이 eval 모드로 다시 측정한 값이다(학습 중 기록된 train accuracy는 0.987).
- Test 242장 기준 accuracy의 95% 오차 범위는 약 ±2.6%p이다.
- 제약 확인: 소스+model.pt **20.41MB**(50MB 이하), 1장당 추론 약 60~75ms(CPU, 이미지 읽기 포함)로 1초 이하, 사전학습 가중치 미사용.

### 4.2 클래스별 성능 / Confusion matrix
| 클래스 | Precision | Recall | F1 |
|---|---|---|---|
| B01 | 0.958 | 0.958 | 0.958 |
| B02 | 0.958 | 0.958 | 0.958 |
| B03 | 0.959 | 0.959 | 0.959 |
| B04 | 0.923 | 0.980 | 0.950 |
| B05 | 0.978 | 0.917 | 0.946 |
- 전체 오분류 11장. B05(recall 0.917)와 B04(precision 0.923)가 상대적으로 낮고, B05를 B02/B01/B04로 틀린 경우가 있다. **[확인 필요: 틀린 이미지를 직접 보고 원인을 1~2문장으로. 확인하지 않았다면 "원인은 추정"으로 표기]**
- (confusion_matrix.png 첨부, 제목에 accuracy/macro-F1 표기됨)

### 4.3 학습 곡선 분석 (curves.png)
- 초반(1~50 epoch)에는 학습률이 크고 batch가 작으며 BatchNorm의 통계가 불안정해서 valid loss/accuracy가 크게 흔들렸다(원인은 추정이며 분리해 확인하지는 않았다). cosine으로 학습률이 줄어드는 후반에 안정되어, 마지막 50 epoch의 valid accuracy는 0.900~0.934(평균 0.918)였다.
- Train accuracy는 1.000에 수렴하고 valid는 약 0.93으로, 약 6%p의 일반화 격차가 있다. valid accuracy가 후반에 떨어지지는 않아 심한 과적합은 아니라고 판단한다. 곡선의 train loss가 valid loss보다 높게 보이는 것은 train loss에 증강과 label smoothing이 반영되어 있기 때문이다.
- 선택된 체크포인트의 valid accuracy 0.934는 후반 구간의 최고값이므로 valid 기준으로는 약간 낙관적이다. valid loss가 가장 낮은 epoch는 174(0.324)였다.

### 4.4 비교 실험 요약
- 같은 24개 조합에서 ES 없음(valid 평균 0.915~0.927)이 ES 있음(0.885~0.901)보다 높았고, 기본/강한 증강 차이는 valid 기준 1~2%p로 오차 범위 안이었다.
- 저장 기준을 valid loss로 바꿔 같은 조합 4개를 다시 학습한 결과, test accuracy는 0.942~0.963으로 valid accuracy 기준(0.950~0.967)과 큰 차이가 없었다. 이 조합(강한 증강, cosine, batch 16)은 valid loss 기준에서 test 0.950(valid accuracy 기준 0.955)이었다. 같은 seed로도 학습 궤적이 달라서(GPU 비결정성), 재학습한 두 결과를 한 epoch 단위로 직접 비교할 수는 없다.
- **[확인 필요: 모델 구조 비교(CNN/MobileNet/ResNet-18/34/50) 표를 첨부]**

### 4.5 한계
1. 하나의 seed로 학습했고, 같은 설정을 다시 돌리면 결과가 달라질 수 있다(실제로 ResNet-50의 같은 설정이 epoch 수만 바꿔 test 0.959 → 0.902).
2. Valid/Test가 241/242장이라 1장이 약 0.4%p이며, 조합 간 작은 차이는 구분되지 않는다.
3. 최고 valid 성능의 epoch를 선택하는 방식이라 valid 성능이 약간 낙관적이다.
4. 같은 장소를 연속 촬영한 이미지가 Train/Test에 나뉘어 들어갔을 가능성은 확인하지 못했다. 그렇다면 비공개 Test보다 성능이 높게 나올 수 있다.

### 4.6 결론 및 개선 방향
- ResNet-34 기반(폭 32, 강한 증강, cosine, ES 없음) 모델로 test accuracy 0.955, macro-F1 0.955를 얻었고 용량 20.41MB, 1장당 약 70ms로 제약을 만족한다.
- 개선 방향: 여러 seed 평균/앙상블(+1~2%p 가능, 용량·시간 증가), 오분류 이미지 분석 기반 증강 보강, train+valid 전체 재학습(조기 종료가 없으므로 epoch 고정으로 가능), 평균/표준편차 정규화.

---
[1] S. Kumar, P. Asiamah, O. Jolaoso, and U. Esiowu, "Enhancing image classification with augmentation: Data augmentation techniques for improved image classification," arXiv:2502.18691, 2025.
[2] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 770–778.
