# 고려대 과학캠퍼스 건물 5종 분류 (CNN, from scratch)

건물 사진 1,201장(512x512)을 5개 클래스로 분류하는 모델입니다. 사전학습 가중치 없이 처음부터 학습했습니다.

| 클래스 | 건물 |
|---|---|
| B01 | 과학도서관 |
| B02 | 아산이학관 |
| B03 | 미래융합기술관 |
| B04 | 정운오 IT 교양관 |
| B05 | 생명과학관 서관 |

## 방법 (요약)
- 입력: RGB, 128x128 bilinear resize, [0, 1] 스케일
- 분할: 클래스별 stratified, seed 42, 6:2:2 (`split.csv`). 8:1:1 분할도 비교
- 모델: ResNet 계열 (직접 구현), CNN / MobileNet 계열과 깊이·폭·입력 크기를 비교
- 제약: 사전학습 금지, 제출 용량 50MB 이하, 추론 1장당 1초 이하
- 제출 모델: `submission/model.pt` (약 21MB, valid accuracy 기준으로 저장)

실험 설정, 수치, 오류 분석은 `reports/`를 보세요. (작성 중인 초안이 섞여 있습니다.)

## 구성
| 경로 | 설명 |
|---|---|
| `submission/` | 제출본: `run.py`, `model.py`, `load.py`, `preprocessing.py`, `model.pt` |
| `train.py`, `model.py`, `load.py`, `preprocessing.py` | 학습용 코드 |
| `exp_ls.py`, `summarize_ls.py` | label smoothing 실험과 요약 |
| `run_*.sh`, `final_without_es.sh` | 실험 실행 스크립트 |
| `split.csv` | 파일별 train/valid/test 분할 |
| `results/` | 실험별 `metrics.json`, `train.log`, 요약 CSV (체크포인트와 그림 제외) |
| `reports/` | 보고서 초안과 오류 사례 그림 |

## 실행
```bash
pip install torch torchvision pillow numpy scikit-learn matplotlib
cd submission && python run.py [이미지폴더]   # -> prediction.csv
```
학습(`train.py`)에는 `data/shared/`(이미지 1,201장, 108MB)가 필요하며 비공개 저장소에 포함했습니다.
`run_*.sh`는 개인 환경 경로(`/home/soo/...`, conda `mcl`)가 들어 있어 수정해서 써야 합니다.
