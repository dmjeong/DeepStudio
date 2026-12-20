## 게이트 (데이터셋 × 시드)

| Dataset | Seed | Variants | Harmful | Averaged gate accepted harmful | Decision gate accepted harmful | Decision gate false rejections |
|---|---|---|---|---|---|---|
| KolektorSDD2 | 0 | 38 | 19 | 18 | 1 | 8 of 19 |
| KolektorSDD2 | 1 | 38 | 33 | 28 | 13 | 3 of 5 |
| KolektorSDD2 | 2 | 38 | 19 | 17 | 0 | 3 of 19 |
| VisA | 0 | 38 | 29 | 28 | 4 | 8 of 9 |
| VisA | 1 | 38 | 31 | 30 | 0 | 6 of 7 |
| VisA | 2 | 38 | 27 | 24 | 0 | 7 of 11 |
| MVTec AD | 0 | 38 | 33 | 18 | 0 | 5 of 5 |
| MVTec AD | 1 | 38 | 24 | 9 | 0 | 2 of 14 |
| MVTec AD | 2 | 38 | 20 | 14 | 0 | 8 of 18 |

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
| VisA | U-Net ResNet18 | 0 | 0.934 | 10–12 | 0 | 0–4 | 15 | 1 | — | +0.4 | +0.6 to +0.9 |
| VisA | U-Net MobileNetV2 | 0 | 0.879 | 14–18 | 0 | 1 | 46 | 1 | — | +0.7 | +0.3 to +0.5 |
| VisA | CNN + VSS | 0 | 0.641 | 14–22 | 0 | 1–5 | 19 | 11 | 4 | +0.1 | +0.0 to +0.1 |
| VisA | U-Net ResNet18 | 1 | 0.917 | 9–12 | 0 | 8–9 | 14 | 2 | — | +0.5 | +0.1 to +0.9 |
| VisA | U-Net MobileNetV2 | 1 | 0.949 | 16–22 | 0 | 0 | 45 | 3 | — | -0.4 | -0.0 to +0.6 |
| VisA | CNN + VSS | 1 | 0.655 | 5–13 | 0 | 0–3 | 4 | 3 | 0 | -0.4 | -0.2 to +0.2 |
| VisA | U-Net ResNet18 | 2 | 0.941 | 8–12 | 2 | 2–9 | 17 | 6 | — | -0.3 | -0.6 to -0.1 |
| VisA | U-Net MobileNetV2 | 2 | 0.931 | 14–25 | 1 | 0–1 | 44 | 1 | — | +0.1 | +0.1 to +0.6 |
| VisA | CNN + VSS | 2 | 0.626 | 1–4 | 0 | 0 | 2 | 1 | 2 | -0.1 | +0.1 to +0.2 |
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

- KolektorSDD2 U-Net ResNet18: 0.949 ± 0.009 (n=3, 표본 표준편차)
- KolektorSDD2 U-Net MobileNetV2: 0.955 ± 0.005 (n=3, 표본 표준편차)
- KolektorSDD2 CNN + VSS: 0.930 ± 0.011 (n=3, 표본 표준편차)
- VisA U-Net ResNet18: 0.931 ± 0.012 (n=3, 표본 표준편차)
- VisA U-Net MobileNetV2: 0.919 ± 0.036 (n=3, 표본 표준편차)
- VisA CNN + VSS: 0.641 ± 0.014 (n=3, 표본 표준편차)
- MVTec AD U-Net ResNet18: 0.971 ± 0.010 (n=3, 표본 표준편차)
- MVTec AD U-Net MobileNetV2: 0.976 ± 0.002 (n=3, 표본 표준편차)
- MVTec AD CNN + VSS: 0.829 ± 0.012 (n=3, 표본 표준편차)

## 판정 게이트가 통과시킨 해로운 변형, 테스트 판정 변화 수별 (실제 / 기대)

| Dataset | Seed | n_val | 3/n_val | 0 flips | 1 flips | 2–4 flips | ≥5 flips |
|---|---|---|---|---|---|---|---|
| KolektorSDD2 | 0 | 169 | 1.8% | 0/0 (exp 0.0) | 1/1 (exp 0.8) | 0/5 (exp 3.0) | 0/13 (exp 4.3) |
| KolektorSDD2 | 1 | 169 | 1.8% | 0/0 (exp 0.0) | 9/9 (exp 7.6) | 3/11 (exp 6.7) | 1/13 (exp 3.2) |
| KolektorSDD2 | 2 | 169 | 1.8% | 0/0 (exp 0.0) | 0/1 (exp 0.8) | 0/9 (exp 5.3) | 0/9 (exp 1.8) |
| VisA | 0 | 300 | 1.0% | 1/1 (exp 1.0) | 3/4 (exp 2.8) | 0/5 (exp 1.4) | 0/19 (exp 0.3) |
| VisA | 1 | 300 | 1.0% | 0/1 (exp 1.0) | 0/0 (exp 0.0) | 0/9 (exp 3.3) | 0/21 (exp 1.0) |
| VisA | 2 | 300 | 1.0% | 0/0 (exp 0.0) | 0/4 (exp 2.8) | 0/6 (exp 2.5) | 0/17 (exp 1.0) |
| MVTec AD | 0 | 338 | 0.9% | 0/0 (exp 0.0) | 0/7 (exp 4.9) | 0/9 (exp 3.3) | 0/17 (exp 0.3) |
| MVTec AD | 1 | 338 | 0.9% | 0/0 (exp 0.0) | 0/0 (exp 0.0) | 0/2 (exp 0.5) | 0/22 (exp 1.2) |
| MVTec AD | 2 | 338 | 0.9% | 0/0 (exp 0.0) | 0/2 (exp 1.4) | 0/1 (exp 0.2) | 0/17 (exp 0.5) |

## 주장 점검 (시드마다 참이면 1)

| Dataset | Seed | non_additive | ss2d_least | avg_blind | decision_catch |
|---|---|---|---|---|---|
| KolektorSDD2 | 0 | 1 | 1 | 1 | 1 |
| KolektorSDD2 | 1 | 1 | 1 | 1 | 0 |
| KolektorSDD2 | 2 | 1 | 1 | 1 | 1 |
| VisA | 0 | 1 | 1 | 1 | 0 |
| VisA | 1 | 1 | 1 | 1 | 1 |
| VisA | 2 | 1 | 0 | 1 | 1 |
| MVTec AD | 0 | 1 | 1 | 1 | 1 |
| MVTec AD | 1 | 1 | 1 | 0 | 1 |
| MVTec AD | 2 | 1 | 1 | 1 | 1 |
