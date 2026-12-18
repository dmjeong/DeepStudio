| Model | Variant | Recall | False defects | Image AP | Defect IoU | Pixel agreement | Flips | Comp. +/- | 4-thread ms | 1-thread ms |
|---|---|---|---|---|---|---|---|---|---|---|
| U-Net MobileNetV2 | fp32 | 108/119 (0.908) | 26 | 0.9588 | 0.6727 | — | — | — | 9.8 | 29.1 |
| U-Net MobileNetV2 | int8_balanced | 111/119 (0.933) | 28 | 0.9616 | 0.6673 | 0.99981 | 9 | +13 / −4 | 6.6 | 15.7 |
| U-Net MobileNetV2 | int8_defect | 109/119 (0.916) | 31 | 0.9585 | 0.6683 | 0.99982 | 8 | +13 / −5 | 6.7 | 15.8 |
| U-Net MobileNetV2 | int8_natural | 109/119 (0.916) | 29 | 0.9605 | 0.6647 | 0.99980 | 5 | +9 / −5 | 6.7 | 15.4 |
| U-Net MobileNetV2 | int8_normal | 109/119 (0.916) | 31 | 0.9613 | 0.6686 | 0.99981 | 6 | +10 / −5 | 6.6 | 15.5 |
| U-Net MobileNetV2 | ramp_normal_probe-defectgt | 108/119 (0.908) | 26 | 0.9587 | 0.6726 | 1.00000 | 0 | +0 / −0 | 10.2 | 29.6 |
| U-Net MobileNetV2 | ramp_normal_probe-defectpred | 108/119 (0.908) | 26 | 0.9587 | 0.6726 | 1.00000 | 0 | +0 / −0 | 10.0 | 29.4 |
| U-Net MobileNetV2 | ramp_normal_probe-normal | 108/119 (0.908) | 26 | 0.9589 | 0.6727 | 1.00000 | 0 | +0 / −0 | 9.9 | 28.7 |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectgt | 109/119 (0.916) | 24 | 0.9582 | 0.6751 | 0.99991 | 2 | +2 / −3 | 9.2 | 25.2 |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectpred | 108/119 (0.908) | 26 | 0.9589 | 0.6727 | 1.00000 | 0 | +0 / −0 | 9.9 | 28.8 |
| U-Net MobileNetV2 | ramp_xb_normal_probe-normal | 108/119 (0.908) | 24 | 0.9587 | 0.6731 | 0.99995 | 0 | +0 / −1 | 9.8 | 27.1 |
| U-Net MobileNetV2 | scope_normal_decoder_only | 108/119 (0.908) | 26 | 0.9589 | 0.6727 | 0.99999 | 0 | +0 / −0 | 11.3 | 26.8 |
| U-Net MobileNetV2 | scope_normal_encoder_only | 107/119 (0.899) | 17 | 0.9566 | 0.6437 | 0.99959 | 13 | +8 / −17 | 16.8 | 29.1 |
| U-Net ResNet18 | fp32 | 111/119 (0.933) | 24 | 0.9576 | 0.6868 | — | — | — | 49.7 | 189.9 |
| U-Net ResNet18 | int8_balanced | 111/119 (0.933) | 21 | 0.9550 | 0.6884 | 0.99987 | 3 | +4 / −8 | 23.7 | 69.0 |
| U-Net ResNet18 | int8_defect | 110/119 (0.924) | 21 | 0.9573 | 0.6905 | 0.99989 | 5 | +3 / −8 | 24.1 | 68.0 |
| U-Net ResNet18 | int8_natural | 110/119 (0.924) | 23 | 0.9574 | 0.6883 | 0.99988 | 8 | +8 / −8 | 23.5 | 69.3 |
| U-Net ResNet18 | int8_normal | 111/119 (0.933) | 23 | 0.9583 | 0.6890 | 0.99986 | 3 | +2 / −4 | 24.0 | 69.7 |
| U-Net ResNet18 | ramp_normal_probe-defectgt | 111/119 (0.933) | 22 | 0.9578 | 0.6874 | 0.99997 | 2 | +0 / −3 | 48.1 | 183.3 |
| U-Net ResNet18 | ramp_normal_probe-defectpred | 112/119 (0.941) | 28 | 0.9581 | 0.6831 | 0.99990 | 3 | +8 / −1 | 40.7 | 146.7 |
| U-Net ResNet18 | ramp_normal_probe-normal | 112/119 (0.941) | 28 | 0.9581 | 0.6831 | 0.99990 | 3 | +8 / −1 | 40.9 | 147.1 |
| U-Net ResNet18 | ramp_xb_normal_probe-defectgt | 111/119 (0.933) | 24 | 0.9580 | 0.6875 | 0.99996 | 0 | +1 / −2 | 46.5 | 175.3 |
| U-Net ResNet18 | ramp_xb_normal_probe-defectpred | 112/119 (0.941) | 28 | 0.9581 | 0.6831 | 0.99990 | 3 | +8 / −1 | 40.1 | 149.1 |
| U-Net ResNet18 | ramp_xb_normal_probe-normal | 111/119 (0.933) | 24 | 0.9576 | 0.6868 | 1.00000 | 0 | +0 / −0 | 47.7 | 181.2 |
| U-Net ResNet18 | scope_normal_decoder_only | 111/119 (0.933) | 24 | 0.9576 | 0.6869 | 0.99999 | 1 | +0 / −1 | 37.8 | 140.7 |
| U-Net ResNet18 | scope_normal_encoder_only | 111/119 (0.933) | 23 | 0.9573 | 0.6893 | 0.99983 | 4 | +4 / −5 | 44.5 | 159.3 |
| CNN + VSS | fp32 | 108/119 (0.908) | 78 | 0.9386 | 0.5616 | — | — | — | 34.1 | 70.9 |
| CNN + VSS | int8_balanced | 108/119 (0.908) | 78 | 0.9393 | 0.5632 | 0.99985 | 5 | +9 / −7 | 31.4 | 52.0 |
| CNN + VSS | int8_defect | 108/119 (0.908) | 65 | 0.9404 | 0.5688 | 0.99982 | 10 | +5 / −19 | 30.4 | 51.2 |
| CNN + VSS | int8_natural | 108/119 (0.908) | 74 | 0.9393 | 0.5648 | 0.99984 | 8 | +7 / −14 | 26.6 | 50.8 |
| CNN + VSS | int8_normal | 108/119 (0.908) | 74 | 0.9400 | 0.5607 | 0.99981 | 6 | +8 / −10 | 30.8 | 50.8 |
| CNN + VSS | ramp_normal_probe-defectgt | 108/119 (0.908) | 78 | 0.9386 | 0.5616 | 1.00000 | 0 | +0 / −0 | 31.1 | 77.7 |
| CNN + VSS | ramp_normal_probe-defectpred | 108/119 (0.908) | 79 | 0.9386 | 0.5617 | 0.99998 | 0 | +1 / −0 | 30.7 | 72.3 |
| CNN + VSS | ramp_normal_probe-normal | 108/119 (0.908) | 78 | 0.9386 | 0.5616 | 1.00000 | 0 | +0 / −0 | 31.5 | 73.8 |
| CNN + VSS | ramp_xb_normal_probe-defectgt | 108/119 (0.908) | 78 | 0.9386 | 0.5616 | 1.00000 | 0 | +0 / −0 | 30.6 | 70.8 |
| CNN + VSS | ramp_xb_normal_probe-defectpred | 108/119 (0.908) | 79 | 0.9386 | 0.5617 | 0.99998 | 0 | +1 / −0 | 31.0 | 71.0 |
| CNN + VSS | ramp_xb_normal_probe-normal | 108/119 (0.908) | 78 | 0.9386 | 0.5616 | 1.00000 | 0 | +0 / −0 | 32.0 | 70.6 |
| CNN + VSS | scope_normal_decoder_only | 108/119 (0.908) | 76 | 0.9391 | 0.5632 | 0.99987 | 6 | +5 / −10 | 27.1 | 53.2 |
| CNN + VSS | scope_normal_encoder_only | 108/119 (0.908) | 79 | 0.9393 | 0.5622 | 0.99985 | 5 | +10 / −8 | 33.1 | 73.7 |
| CNN + VSS | scope_normal_no_ss2d | 108/119 (0.908) | 76 | 0.9399 | 0.5611 | 0.99981 | 6 | +11 / −11 | 29.7 | 56.4 |
| CNN + VSS | scope_normal_ss2d_only | 108/119 (0.908) | 80 | 0.9384 | 0.5616 | 0.99999 | 1 | +2 / −1 | 32.0 | 80.7 |

## unet_mobilenetv2 gates
  int8_balanced                    avg=accept decision=reject test lost=-3 flips=9 changed=17 | alarm +4/-2 detection -0/+3  HARM
  int8_defect                      avg=accept decision=reject test lost=-1 flips=8 changed=18 | alarm +5/-2 detection -0/+1  HARM
  int8_natural                     avg=accept decision=reject test lost=-1 flips=5 changed=14 | alarm +3/-1 detection -0/+1  HARM
  int8_normal                      avg=accept decision=reject test lost=-1 flips=6 changed=15 | alarm +5/-0 detection -0/+1  HARM
  ramp_normal_probe-defectgt       avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-defectpred     avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-normal         avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=-1 flips=2 changed=5 | alarm +1/-0 detection -0/+1  HARM
  ramp_xb_normal_probe-defectpred  avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-normal      avg=accept decision=reject test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  scope_normal_decoder_only        avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  scope_normal_encoder_only        avg=reject decision=reject test lost=+1 flips=13 changed=25 | alarm +3/-9 detection -1/+0  HARM
## unet_resnet18 gates
  int8_balanced                    avg=accept decision=reject test lost=+0 flips=3 changed=12 | alarm +0/-3 detection -0/+0
  int8_defect                      avg=accept decision=reject test lost=+1 flips=5 changed=11 | alarm +0/-4 detection -1/+0  HARM
  int8_natural                     avg=accept decision=reject test lost=+1 flips=8 changed=16 | alarm +1/-5 detection -1/+1  HARM
  int8_normal                      avg=accept decision=reject test lost=+0 flips=3 changed=6 | alarm +0/-3 detection -0/+0
  ramp_normal_probe-defectgt       avg=accept decision=reject test lost=+0 flips=2 changed=3 | alarm +0/-2 detection -0/+0
  ramp_normal_probe-defectpred     avg=accept decision=reject test lost=-1 flips=3 changed=9 | alarm +2/-0 detection -0/+1  HARM
  ramp_normal_probe-normal         avg=accept decision=reject test lost=-1 flips=3 changed=9 | alarm +2/-0 detection -0/+1  HARM
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=+0 flips=0 changed=3 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=-1 flips=3 changed=9 | alarm +2/-0 detection -0/+1  HARM
  ramp_xb_normal_probe-normal      avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  scope_normal_decoder_only        avg=accept decision=accept test lost=+0 flips=1 changed=1 | alarm +0/-1 detection -0/+0
  scope_normal_encoder_only        avg=accept decision=reject test lost=+0 flips=4 changed=9 | alarm +1/-3 detection -0/+0  HARM
## vmamba_cnn_seg gates
  int8_balanced                    avg=accept decision=reject test lost=+0 flips=5 changed=16 | alarm +2/-3 detection -0/+0  HARM
  int8_defect                      avg=accept decision=reject test lost=+0 flips=10 changed=24 | alarm +0/-10 detection -0/+0
  int8_natural                     avg=accept decision=reject test lost=+0 flips=8 changed=21 | alarm +3/-5 detection -0/+0  HARM
  int8_normal                      avg=accept decision=reject test lost=+0 flips=6 changed=18 | alarm +2/-4 detection -0/+0  HARM
  ramp_normal_probe-defectgt       avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-defectpred     avg=accept decision=reject test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-normal         avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectgt    avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-normal      avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  scope_normal_decoder_only        avg=accept decision=reject test lost=+0 flips=6 changed=15 | alarm +2/-4 detection -0/+0  HARM
  scope_normal_encoder_only        avg=accept decision=reject test lost=+0 flips=5 changed=18 | alarm +2/-3 detection -0/+0  HARM
  scope_normal_no_ss2d             avg=accept decision=reject test lost=+0 flips=6 changed=22 | alarm +2/-4 detection -0/+0  HARM
  scope_normal_ss2d_only           avg=accept decision=accept test lost=+0 flips=1 changed=3 | alarm +1/-0 detection -0/+0  HARM
