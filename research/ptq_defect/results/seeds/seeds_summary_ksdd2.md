## 게이트 (데이터셋 × 시드)

| Dataset | Seed | Variants | Harmful | Averaged gate accepted harmful | Decision gate accepted harmful | Decision gate false rejections |
|---|---|---|---|---|---|---|
| KolektorSDD2 | 0 | 38 | 19 | 18 | 1 | 8 of 19 |
| KolektorSDD2 | 1 | 38 | 33 | 28 | 13 | 3 of 5 |
| KolektorSDD2 | 2 | 38 | 19 | 17 | 0 | 3 of 19 |

## 모델별 (시드마다)

| Dataset | Model | Seed | FP32 AP | All-INT8 flips | McNemar p<0.05 | RAMP flips | Encoder only | Decoder only | SS2D only | Normal-calib IoU Δ (pt) | Other calib IoU Δ (pt) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KolektorSDD2 | U-Net ResNet18 | 0 | 0.958 | 3–8 | 0 | 2–3 | 4 | 1 | — | +0.2 | +0.1 to +0.4 |
| KolektorSDD2 | U-Net MobileNetV2 | 0 | 0.959 | 5–9 | 0 | 0 | 13 | 0 | — | -0.4 | -0.8 to -0.4 |
| KolektorSDD2 | CNN + VSS | 0 | 0.939 | 5–10 | 1 | 0 | 5 | 6 | 1 | -0.1 | +0.2 to +0.7 |
| KolektorSDD2 | U-Net ResNet18 | 1 | 0.950 | 2–5 | 0 | 1–3 | 2 | 0 | — | -0.2 | -0.5 to -0.1 |
| KolektorSDD2 | U-Net MobileNetV2 | 1 | 0.957 | 7–9 | 0 | 1 | 12 | 0 | — | -0.7 | -0.1 to +0.2 |
| KolektorSDD2 | CNN + VSS | 1 | 0.934 | 7–12 | 1 | 0–1 | 10 | 5 | 2 | -1.0 | -0.5 to +0.9 |
| KolektorSDD2 | U-Net ResNet18 | 2 | 0.940 | 3–5 | 0 | 0–2 | 4 | 0 | — | +0.3 | +0.1 to +0.6 |
| KolektorSDD2 | U-Net MobileNetV2 | 2 | 0.949 | 10–14 | 0 | 0 | 17 | 1 | — | -1.4 | -1.5 to -1.1 |
| KolektorSDD2 | CNN + VSS | 2 | 0.917 | 4–10 | 0 | 0 | 4 | 4 | 0 | -0.1 | +0.3 to +1.0 |

## FP32 영상 AP, 시드 간 평균 ± 표준편차

- KolektorSDD2 U-Net ResNet18: 0.949 ± 0.009 (n=3, 표본 표준편차)
- KolektorSDD2 U-Net MobileNetV2: 0.955 ± 0.005 (n=3, 표본 표준편차)
- KolektorSDD2 CNN + VSS: 0.930 ± 0.011 (n=3, 표본 표준편차)

## 판정 게이트가 통과시킨 해로운 변형, 테스트 판정 변화 수별 (실제 / 기대)

| Dataset | Seed | n_val | 3/n_val | 0 flips | 1 flips | 2–4 flips | ≥5 flips |
|---|---|---|---|---|---|---|---|
| KolektorSDD2 | 0 | 169 | 1.8% | 0/0 (exp 0.0) | 1/1 (exp 0.8) | 0/5 (exp 3.0) | 0/13 (exp 4.3) |
| KolektorSDD2 | 1 | 169 | 1.8% | 0/0 (exp 0.0) | 9/9 (exp 7.6) | 3/11 (exp 6.7) | 1/13 (exp 3.2) |
| KolektorSDD2 | 2 | 169 | 1.8% | 0/0 (exp 0.0) | 0/1 (exp 0.8) | 0/9 (exp 5.3) | 0/9 (exp 1.8) |

## 주장 점검 (시드마다 참이면 1)

| Dataset | Seed | non_additive | ss2d_least | avg_blind | decision_catch |
|---|---|---|---|---|---|
| KolektorSDD2 | 0 | 1 | 1 | 1 | 1 |
| KolektorSDD2 | 1 | 1 | 1 | 1 | 0 |
| KolektorSDD2 | 2 | 1 | 1 | 1 | 1 |
