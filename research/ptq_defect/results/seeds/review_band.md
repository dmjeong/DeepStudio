판정 게이트가 통과시킨 해로운 변형: 18개

| 데이터셋 | 시드 | 모델 | 변형 | 해로운 영상 (종류: INT8 가장 큰 덩어리 px) |
|---|---|---|---|---|
| KolektorSDD2 | 0 | vmamba_cnn_seg | scope_normal_ss2d_only | alarm_added:39 |
| KolektorSDD2 | 1 | unet_mobilenetv2 | int8_normal | alarm_added:33, alarm_added:54, alarm_added:39 |
| KolektorSDD2 | 1 | unet_mobilenetv2 | ramp_normal_probe-defectgt | alarm_added:32 |
| KolektorSDD2 | 1 | unet_mobilenetv2 | ramp_normal_probe-defectpred | alarm_added:32 |
| KolektorSDD2 | 1 | unet_mobilenetv2 | ramp_normal_probe-normal | alarm_added:32 |
| KolektorSDD2 | 1 | unet_mobilenetv2 | ramp_xb_normal_probe-defectgt | alarm_added:47, alarm_added:33 |
| KolektorSDD2 | 1 | unet_resnet18 | ramp_normal_probe-defectgt | alarm_added:42, alarm_added:33, alarm_added:66 |
| KolektorSDD2 | 1 | unet_resnet18 | ramp_normal_probe-defectpred | alarm_added:32 |
| KolektorSDD2 | 1 | unet_resnet18 | ramp_xb_normal_probe-defectgt | alarm_added:32 |
| KolektorSDD2 | 1 | unet_resnet18 | ramp_xb_normal_probe-defectpred | alarm_added:32 |
| KolektorSDD2 | 1 | vmamba_cnn_seg | ramp_normal_probe-defectgt | alarm_added:35 |
| KolektorSDD2 | 1 | vmamba_cnn_seg | ramp_normal_probe-defectpred | alarm_added:35 |
| KolektorSDD2 | 1 | vmamba_cnn_seg | ramp_xb_normal_probe-defectpred | alarm_added:35 |
| KolektorSDD2 | 1 | vmamba_cnn_seg | scope_normal_ss2d_only | alarm_added:36 |
| VisA | 0 | unet_mobilenetv2 | ramp_normal_probe-defectgt | alarm_added:9, component_lost:298 |
| VisA | 0 | unet_mobilenetv2 | ramp_normal_probe-defectpred | alarm_added:9, component_lost:298 |
| VisA | 0 | unet_mobilenetv2 | ramp_normal_probe-normal | alarm_added:9, component_lost:298 |
| VisA | 0 | unet_resnet18 | ramp_xb_normal_probe-normal | component_lost:3380 |

| 재검사 구간 | 잡힌 변형 (해로운 영상이 모두 재검사) | 잡힌 해로운 영상 | 데이터셋별 잡힌 변형 |
|---|---|---|---|
| ±2 px | 6/18 | 12/26 | KolektorSDD2 6/14 · VisA 0/4 |
| ±4 px | 9/18 | 15/26 | KolektorSDD2 9/14 · VisA 0/4 |
| ±8 px | 11/18 | 18/26 | KolektorSDD2 11/14 · VisA 0/4 |

재검사로 가는 테스트 영상 비율 (변형마다 비율을 구해 평균, [최소–최대])

| 데이터셋 | 구간 | 재검사 범위 (px) | FP32 | 전부-INT8 | RAMP·부분 INT8 |
|---|---|---|---|---|---|
| KolektorSDD2 | ±2 | [30, 34) | 0.2% [0.0–0.4] | 0.1% [0.0–0.4] | 0.1% [0.0–0.4] |
| KolektorSDD2 | ±4 | [28, 36) | 0.3% [0.0–0.7] | 0.2% [0.0–0.7] | 0.3% [0.0–0.9] |
| KolektorSDD2 | ±8 | [24, 40) | 0.5% [0.1–1.2] | 0.5% [0.1–1.2] | 0.5% [0.0–1.3] |
| VisA | ±2 | [6, 10) | 1.0% [0.4–2.3] | 0.9% [0.1–1.9] | 0.9% [0.1–2.4] |
| VisA | ±4 | [4, 12) | 1.9% [1.0–4.0] | 1.8% [0.7–3.9] | 1.8% [0.5–4.0] |
| VisA | ±8 | [1, 16) | 3.4% [1.7–7.4] | 3.4% [1.3–7.0] | 3.4% [1.4–7.4] |
| MVTec AD | ±2 | [30, 34) | 0.2% [0.0–0.4] | 0.2% [0.0–0.8] | 0.2% [0.0–0.7] |
| MVTec AD | ±4 | [28, 36) | 0.4% [0.0–0.9] | 0.4% [0.0–1.4] | 0.4% [0.0–1.0] |
| MVTec AD | ±8 | [24, 40) | 0.7% [0.1–1.7] | 0.8% [0.1–2.1] | 0.8% [0.0–2.1] |
