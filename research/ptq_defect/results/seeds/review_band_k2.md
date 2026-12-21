판정 게이트(허용치 k = 2)가 통과시킨 해로운 변형: 37개

| 데이터셋 | 시드 | 모델 | 변형 | 해로운 영상 (종류: INT8 가장 큰 덩어리 px) |
|---|---|---|---|---|
| KolektorSDD2 | 0 | unet_mobilenetv2 | int8_balanced | alarm_added:91, alarm_added:125, alarm_added:57, alarm_added:53 |
| KolektorSDD2 | 0 | unet_mobilenetv2 | ramp_xb_normal_probe-defectgt | alarm_added:36 |
| KolektorSDD2 | 0 | vmamba_cnn_seg | scope_normal_decoder_only | alarm_added:32, alarm_added:46 |
| KolektorSDD2 | 0 | vmamba_cnn_seg | scope_normal_ss2d_only | alarm_added:39 |
| KolektorSDD2 | 1 | unet_mobilenetv2 | int8_normal | alarm_added:33, alarm_added:54, alarm_added:39 |
| KolektorSDD2 | 1 | unet_mobilenetv2 | ramp_normal_probe-defectgt | alarm_added:32 |
| KolektorSDD2 | 1 | unet_mobilenetv2 | ramp_normal_probe-defectpred | alarm_added:32 |
| KolektorSDD2 | 1 | unet_mobilenetv2 | ramp_normal_probe-normal | alarm_added:32 |
| KolektorSDD2 | 1 | unet_mobilenetv2 | ramp_xb_normal_probe-defectgt | alarm_added:47, alarm_added:33 |
| KolektorSDD2 | 1 | unet_mobilenetv2 | ramp_xb_normal_probe-defectpred | alarm_added:32 |
| KolektorSDD2 | 1 | unet_mobilenetv2 | ramp_xb_normal_probe-normal | alarm_added:47 |
| KolektorSDD2 | 1 | unet_resnet18 | int8_defect | alarm_added:33, alarm_added:121 |
| KolektorSDD2 | 1 | unet_resnet18 | int8_natural | alarm_added:93, alarm_added:38, alarm_added:153 |
| KolektorSDD2 | 1 | unet_resnet18 | int8_normal | alarm_added:104, alarm_added:48 |
| KolektorSDD2 | 1 | unet_resnet18 | ramp_normal_probe-defectgt | alarm_added:42, alarm_added:33, alarm_added:66 |
| KolektorSDD2 | 1 | unet_resnet18 | ramp_normal_probe-defectpred | alarm_added:32 |
| KolektorSDD2 | 1 | unet_resnet18 | ramp_xb_normal_probe-defectgt | alarm_added:32 |
| KolektorSDD2 | 1 | unet_resnet18 | ramp_xb_normal_probe-defectpred | alarm_added:32 |
| KolektorSDD2 | 1 | vmamba_cnn_seg | ramp_normal_probe-defectgt | alarm_added:35 |
| KolektorSDD2 | 1 | vmamba_cnn_seg | ramp_normal_probe-defectpred | alarm_added:35 |
| KolektorSDD2 | 1 | vmamba_cnn_seg | ramp_xb_normal_probe-defectpred | alarm_added:35 |
| KolektorSDD2 | 1 | vmamba_cnn_seg | scope_normal_ss2d_only | alarm_added:36 |
| KolektorSDD2 | 2 | unet_mobilenetv2 | ramp_xb_normal_probe-defectgt | alarm_added:33, alarm_added:63 |
| KolektorSDD2 | 2 | unet_mobilenetv2 | ramp_xb_normal_probe-normal | detection_lost:13, alarm_added:96 |
| KolektorSDD2 | 2 | unet_resnet18 | ramp_normal_probe-defectgt | detection_lost:15 |
| VisA | 0 | unet_mobilenetv2 | ramp_normal_probe-defectgt | alarm_added:9, component_lost:298 |
| VisA | 0 | unet_mobilenetv2 | ramp_normal_probe-defectpred | alarm_added:9, component_lost:298 |
| VisA | 0 | unet_mobilenetv2 | ramp_normal_probe-normal | alarm_added:9, component_lost:298 |
| VisA | 0 | unet_resnet18 | ramp_xb_normal_probe-normal | component_lost:3380 |
| VisA | 1 | unet_resnet18 | scope_normal_decoder_only | detection_lost:6, component_lost:341 |
| VisA | 2 | unet_resnet18 | ramp_normal_probe-normal | detection_lost:7, alarm_added:8 |
| VisA | 2 | unet_resnet18 | ramp_xb_normal_probe-normal | detection_lost:7, alarm_added:8 |
| MVTec AD | 0 | unet_mobilenetv2 | ramp_xb_normal_probe-normal | detection_lost:27, detection_lost:11, component_lost:4084 |
| MVTec AD | 0 | unet_resnet18 | scope_normal_decoder_only | detection_lost:26 |
| MVTec AD | 1 | unet_resnet18 | ramp_normal_probe-defectpred | component_lost:358, detection_lost:30, alarm_added:59 |
| MVTec AD | 1 | unet_resnet18 | ramp_xb_normal_probe-defectpred | component_lost:358, detection_lost:30, alarm_added:59 |
| MVTec AD | 2 | unet_mobilenetv2 | scope_normal_decoder_only | alarm_added:35 |

| 재검사 구간 | 잡힌 변형 (해로운 영상이 모두 재검사) | 잡힌 해로운 영상 | 데이터셋별 잡힌 변형 |
|---|---|---|---|
| ±2 px | 9/37 | 23/64 | KolektorSDD2 7/25 · VisA 2/7 · MVTec AD 0/5 |
| ±4 px | 13/37 | 27/64 | KolektorSDD2 10/25 · VisA 2/7 · MVTec AD 1/5 |
| ±8 px | 17/37 | 34/64 | KolektorSDD2 13/25 · VisA 2/7 · MVTec AD 2/5 |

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
