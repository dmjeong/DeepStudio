## 게이트 (데이터셋 × 시드)

| Dataset | Seed | Variants | Harmful | Averaged gate accepted harmful | Decision gate accepted harmful | Decision gate false rejections |
|---|---|---|---|---|---|---|
| VisA | 0 | 38 | 29 | 28 | 4 | 8 of 9 |
| VisA | 1 | 38 | 31 | 30 | 0 | 6 of 7 |
| VisA | 2 | 38 | 27 | 24 | 0 | 7 of 11 |

## 모델별 (시드마다)

| Dataset | Model | Seed | FP32 AP | All-INT8 flips | McNemar p<0.05 | RAMP flips | Encoder only | Decoder only | SS2D only | Normal-calib IoU Δ (pt) | Other calib IoU Δ (pt) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| VisA | U-Net ResNet18 | 0 | 0.934 | 10–12 | 0 | 0–4 | 15 | 1 | — | +0.4 | +0.6 to +0.9 |
| VisA | U-Net MobileNetV2 | 0 | 0.879 | 14–18 | 0 | 1 | 46 | 1 | — | +0.7 | +0.3 to +0.5 |
| VisA | CNN + VSS | 0 | 0.641 | 14–22 | 0 | 1–5 | 19 | 11 | 4 | +0.1 | +0.0 to +0.1 |
| VisA | U-Net ResNet18 | 1 | 0.917 | 9–12 | 0 | 8–9 | 14 | 2 | — | +0.5 | +0.1 to +0.9 |
| VisA | U-Net MobileNetV2 | 1 | 0.949 | 16–22 | 0 | 0 | 45 | 3 | — | -0.4 | -0.0 to +0.6 |
| VisA | CNN + VSS | 1 | 0.655 | 5–13 | 0 | 0–3 | 4 | 3 | 0 | -0.4 | -0.2 to +0.2 |
| VisA | U-Net ResNet18 | 2 | 0.941 | 8–12 | 2 | 2–9 | 17 | 6 | — | -0.3 | -0.6 to -0.1 |
| VisA | U-Net MobileNetV2 | 2 | 0.931 | 14–25 | 1 | 0–1 | 44 | 1 | — | +0.1 | +0.1 to +0.6 |
| VisA | CNN + VSS | 2 | 0.626 | 1–4 | 0 | 0 | 2 | 1 | 2 | -0.1 | +0.1 to +0.2 |

## FP32 영상 AP, 시드 간 평균 ± 표준편차

- VisA U-Net ResNet18: 0.931 ± 0.012 (n=3, 표본 표준편차)
- VisA U-Net MobileNetV2: 0.919 ± 0.036 (n=3, 표본 표준편차)
- VisA CNN + VSS: 0.641 ± 0.014 (n=3, 표본 표준편차)

## 판정 게이트가 통과시킨 해로운 변형, 테스트 판정 변화 수별 (실제 / 기대)

| Dataset | Seed | n_val | 3/n_val | 0 flips | 1 flips | 2–4 flips | ≥5 flips |
|---|---|---|---|---|---|---|---|
| VisA | 0 | 300 | 1.0% | 1/1 (exp 1.0) | 3/4 (exp 2.8) | 0/5 (exp 1.4) | 0/19 (exp 0.3) |
| VisA | 1 | 300 | 1.0% | 0/1 (exp 1.0) | 0/0 (exp 0.0) | 0/9 (exp 3.3) | 0/21 (exp 1.0) |
| VisA | 2 | 300 | 1.0% | 0/0 (exp 0.0) | 0/4 (exp 2.8) | 0/6 (exp 2.5) | 0/17 (exp 1.0) |

## 주장 점검 (시드마다 참이면 1)

| Dataset | Seed | non_additive | ss2d_least | avg_blind | decision_catch |
|---|---|---|---|---|---|
| VisA | 0 | 1 | 1 | 1 | 0 |
| VisA | 1 | 1 | 1 | 1 | 1 |
| VisA | 2 | 1 | 0 | 1 | 1 |
