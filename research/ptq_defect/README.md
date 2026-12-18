# 결함 분할 모델의 CPU INT8 배포 실험 (KolektorSDD2)

논문 초안 "Defect-aware INT8 deployment of industrial defect segmentation on CPU"의 실험 코드입니다.
모든 변환은 앱이 실제로 쓰는 경로(`export.quantize_onnx.quantize_segment`, `export.benchmark_ramp.create_candidate`)를 그대로 호출합니다.

```
prepare_ksdd2.py   KolektorSDD2 → 640×232 (축소 없음) 학습/검증/시험 + 보정 조건 4가지
train_models.py    train_builtin으로 학습 → FP32 ONNX + JSON 내보내기
run_ptq.py         quant · ramp · eval · latency · analyze
pipeline.sh        모델 하나에 위 단계를 차례로
```

## 재현

```bash
# 0) 데이터와 가중치 (KolektorSDD2: CC BY-NC-SA 4.0)
curl -L -o KolektorSDD2.zip https://go.vicos.si/kolektorsdd2 && unzip KolektorSDD2.zip -d ksdd2
python -m models.prepare_builtin_assets --output assets --only resnet18,mobilenet_v2   # PYTHONPATH=gui:python
export DVS_BUILTIN_ASSETS_DIR=$PWD/assets

# 1) 분할·보정 폴더
python research/ptq_defect/prepare_ksdd2.py ksdd2 exp/ksdd2

# 2) 모델별 전체 실험 (학습 → INT8 4조건 → RAMP 3조건 → 평가 → 지연)
research/ptq_defect/pipeline.sh python exp/ksdd2 exp/main 40 vmamba_cnn_seg
research/ptq_defect/pipeline.sh python exp/ksdd2 exp/main 25 unet_mobilenetv2 unet_resnet18

# 3) 표
python research/ptq_defect/run_ptq.py analyze --data exp/ksdd2 --models-root exp/main/models --results exp/main/results
```

4코어 CPU 기준 전체 약 5~6시간입니다(ResNet18 학습이 가장 깁니다).

## 조건

| 단계 | 조건 | 뜻 |
|---|---|---|
| INT8 보정 (RQ1) | `normal` | 정상 16장 |
| | `natural` | 결함 2 + 정상 14 (학습 분할의 결함 비율) |
| | `balanced` | 결함 8 + 정상 8 |
| | `defect` | 결함 16장 |
| RAMP 민감도 (RQ2) | `probe-normal` | 정상 영상, 정답 없음 → FP32 예측(거의 배경)으로 층 순위 |
| | `probe-defectpred` | 결함 영상, 정답 없음 → FP32 예측으로 결함 타일 선택 |
| | `probe-defectgt` | 결함 영상 + 정답 마스크 |

RAMP는 `normal` 보정의 범위를 공유합니다(앱의 RAMP와 같은 공통 보정).

## 지표

예측 결함 = argmax 마스크의 8-연결 덩어리 중 32px 이상. 정답 덩어리와 겹치면 찾음, 어느 정답과도 겹치지 않으면 오검출.
FP32 대비로는 영상 판정 뒤집힘, 결함 덩어리 추가·삭제, 픽셀 일치율을 셉니다. 게이트는 검증 분할에서, 결과는 시험 분할에서 봅니다.

## 결과 파일

`exp/main/results/results.json` (모델 × 변형 × 분할별 지표, 지연, RAMP 층별 민감도)와 `predictions/*.npz`(영상별 예측 마스크·결함 확률)입니다.
