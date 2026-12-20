## 게이트 (데이터셋 × 시드)

| Dataset | Seed | Variants | Harmful | Averaged gate accepted harmful | Decision gate accepted harmful | Decision gate false rejections |
|---|---|---|---|---|---|---|
| MVTec AD | 0 | 38 | 33 | 18 | 0 | 5 of 5 |
| MVTec AD | 1 | 38 | 24 | 9 | 0 | 2 of 14 |
| MVTec AD | 2 | 38 | 20 | 14 | 0 | 8 of 18 |

## 모델별 (시드마다)

| Dataset | Model | Seed | FP32 AP | All-INT8 flips | McNemar p<0.05 | RAMP flips | Encoder only | Decoder only | SS2D only | Normal-calib IoU Δ (pt) | Other calib IoU Δ (pt) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MVTec AD | U-Net ResNet18 | 0 | 0.974 | 5–13 | 0 | 3–4 | 17 | 1 | — | -3.0 | -0.0 to +0.1 |
| MVTec AD | U-Net MobileNetV2 | 0 | 0.975 | 16–26 | 0 | 1 | 45 | 1 | — | -0.5 | -0.8 to -0.6 |
| MVTec AD | CNN + VSS | 0 | 0.828 | 20–24 | 0 | 1–2 | 22 | 11 | 3 | -0.5 | -0.7 to +0.0 |
| MVTec AD | U-Net ResNet18 | 1 | 0.960 | 5–8 | 0 | 4–6 | 13 | 5 | — | -43.1 | -0.4 to +0.0 |
| MVTec AD | U-Net MobileNetV2 | 1 | 0.978 | 31–36 | 0 | 0 | 76 | 0 | — | -1.3 | -1.3 to -1.1 |
| MVTec AD | CNN + VSS | 1 | 0.817 | 23–38 | 0 | 0 | 32 | 11 | 5 | +0.3 | -0.7 to -0.2 |
| MVTec AD | U-Net ResNet18 | 2 | 0.979 | 6–11 | 0 | 0 | 13 | 0 | — | -1.0 | -0.0 to +0.1 |
| MVTec AD | U-Net MobileNetV2 | 2 | 0.975 | 17–20 | 0 | 0 | 32 | 1 | — | +0.3 | -0.3 to +0.0 |
| MVTec AD | CNN + VSS | 2 | 0.841 | 20–27 | 0 | 0 | 21 | 8 | 4 | -0.1 | -0.2 to +0.0 |

## FP32 영상 AP, 시드 간 평균 ± 표준편차

- MVTec AD U-Net ResNet18: 0.971 ± 0.010 (n=3, 표본 표준편차)
- MVTec AD U-Net MobileNetV2: 0.976 ± 0.002 (n=3, 표본 표준편차)
- MVTec AD CNN + VSS: 0.829 ± 0.012 (n=3, 표본 표준편차)

## 판정 게이트가 통과시킨 해로운 변형, 테스트 판정 변화 수별 (실제 / 기대)

| Dataset | Seed | n_val | 3/n_val | 0 flips | 1 flips | 2–4 flips | ≥5 flips |
|---|---|---|---|---|---|---|---|
| MVTec AD | 0 | 338 | 0.9% | 0/0 (exp 0.0) | 0/7 (exp 4.9) | 0/9 (exp 3.3) | 0/17 (exp 0.3) |
| MVTec AD | 1 | 338 | 0.9% | 0/0 (exp 0.0) | 0/0 (exp 0.0) | 0/2 (exp 0.5) | 0/22 (exp 1.2) |
| MVTec AD | 2 | 338 | 0.9% | 0/0 (exp 0.0) | 0/2 (exp 1.4) | 0/1 (exp 0.2) | 0/17 (exp 0.5) |

## 주장 점검 (시드마다 참이면 1)

| Dataset | Seed | non_additive | ss2d_least | avg_blind | decision_catch |
|---|---|---|---|---|---|
| MVTec AD | 0 | 1 | 1 | 1 | 1 |
| MVTec AD | 1 | 1 | 1 | 0 | 1 |
| MVTec AD | 2 | 1 | 1 | 1 | 1 |
