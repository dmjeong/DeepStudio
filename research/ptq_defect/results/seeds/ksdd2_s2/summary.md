| Model | Variant | Recall | False defects | Image AP | Defect IoU | Pixel agreement | Flips | Comp. +/- | 4-thread ms | 1-thread ms |
|---|---|---|---|---|---|---|---|---|---|---|
| U-Net MobileNetV2 | fp32 | 110/119 (0.924) | 47 | 0.9492 | 0.6653 | — | — | — | — | — |
| U-Net MobileNetV2 | int8_balanced | 110/119 (0.924) | 40 | 0.9471 | 0.6505 | 0.99978 | 11 | +6 / −13 | — | — |
| U-Net MobileNetV2 | int8_defect | 108/119 (0.908) | 37 | 0.9450 | 0.6538 | 0.99981 | 14 | +7 / −18 | — | — |
| U-Net MobileNetV2 | int8_natural | 109/119 (0.916) | 39 | 0.9423 | 0.6508 | 0.99980 | 12 | +7 / −18 | — | — |
| U-Net MobileNetV2 | int8_normal | 110/119 (0.924) | 44 | 0.9484 | 0.6508 | 0.99979 | 10 | +5 / −10 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-defectgt | 110/119 (0.924) | 47 | 0.9488 | 0.6653 | 1.00000 | 0 | +0 / −0 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-defectpred | 110/119 (0.924) | 47 | 0.9491 | 0.6652 | 1.00000 | 0 | +0 / −0 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-normal | 110/119 (0.924) | 48 | 0.9491 | 0.6651 | 0.99999 | 0 | +0 / −0 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectgt | 110/119 (0.924) | 47 | 0.9511 | 0.6652 | 0.99994 | 4 | +5 / −5 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectpred | 110/119 (0.924) | 47 | 0.9489 | 0.6661 | 0.99992 | 2 | +4 / −4 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-normal | 109/119 (0.916) | 45 | 0.9521 | 0.6648 | 0.99991 | 3 | +4 / −5 | — | — |
| U-Net MobileNetV2 | scope_normal_decoder_only | 110/119 (0.924) | 46 | 0.9493 | 0.6652 | 0.99999 | 1 | +2 / −3 | — | — |
| U-Net MobileNetV2 | scope_normal_encoder_only | 107/119 (0.899) | 29 | 0.9425 | 0.6154 | 0.99950 | 17 | +5 / −27 | — | — |
| U-Net ResNet18 | fp32 | 107/119 (0.899) | 13 | 0.9402 | 0.6850 | — | — | — | — | — |
| U-Net ResNet18 | int8_balanced | 106/119 (0.891) | 14 | 0.9424 | 0.6907 | 0.99990 | 4 | +3 / −4 | — | — |
| U-Net ResNet18 | int8_defect | 106/119 (0.891) | 15 | 0.9387 | 0.6857 | 0.99992 | 3 | +3 / −3 | — | — |
| U-Net ResNet18 | int8_natural | 106/119 (0.891) | 13 | 0.9396 | 0.6913 | 0.99991 | 3 | +4 / −4 | — | — |
| U-Net ResNet18 | int8_normal | 105/119 (0.882) | 13 | 0.9367 | 0.6877 | 0.99991 | 5 | +5 / −5 | — | — |
| U-Net ResNet18 | ramp_normal_probe-defectgt | 106/119 (0.891) | 11 | 0.9396 | 0.6843 | 0.99998 | 1 | +0 / −3 | — | — |
| U-Net ResNet18 | ramp_normal_probe-defectpred | 107/119 (0.899) | 13 | 0.9402 | 0.6850 | 1.00000 | 0 | +0 / −0 | — | — |
| U-Net ResNet18 | ramp_normal_probe-normal | 105/119 (0.882) | 11 | 0.9406 | 0.6826 | 0.99993 | 2 | +0 / −4 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-defectgt | 107/119 (0.899) | 13 | 0.9402 | 0.6850 | 1.00000 | 0 | +0 / −0 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-defectpred | 107/119 (0.899) | 13 | 0.9402 | 0.6850 | 1.00000 | 0 | +0 / −0 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-normal | 107/119 (0.899) | 13 | 0.9402 | 0.6850 | 1.00000 | 0 | +0 / −0 | — | — |
| U-Net ResNet18 | scope_normal_decoder_only | 107/119 (0.899) | 12 | 0.9401 | 0.6848 | 0.99999 | 0 | +0 / −1 | — | — |
| U-Net ResNet18 | scope_normal_encoder_only | 105/119 (0.882) | 11 | 0.9376 | 0.6858 | 0.99989 | 4 | +2 / −5 | — | — |
| CNN + VSS | fp32 | 109/119 (0.916) | 109 | 0.9174 | 0.5158 | — | — | — | — | — |
| CNN + VSS | int8_balanced | 109/119 (0.916) | 106 | 0.9171 | 0.5185 | 0.99987 | 6 | +2 / −10 | — | — |
| CNN + VSS | int8_defect | 110/119 (0.924) | 114 | 0.9170 | 0.5192 | 0.99985 | 10 | +15 / −13 | — | — |
| CNN + VSS | int8_natural | 108/119 (0.908) | 104 | 0.9153 | 0.5260 | 0.99981 | 10 | +6 / −18 | — | — |
| CNN + VSS | int8_normal | 109/119 (0.916) | 108 | 0.9179 | 0.5148 | 0.99984 | 4 | +3 / −9 | — | — |
| CNN + VSS | ramp_normal_probe-defectgt | 109/119 (0.916) | 109 | 0.9174 | 0.5158 | 1.00000 | 0 | +0 / −0 | — | — |
| CNN + VSS | ramp_normal_probe-defectpred | 109/119 (0.916) | 109 | 0.9174 | 0.5158 | 1.00000 | 0 | +0 / −0 | — | — |
| CNN + VSS | ramp_normal_probe-normal | 109/119 (0.916) | 108 | 0.9174 | 0.5158 | 1.00000 | 0 | +0 / −1 | — | — |
| CNN + VSS | ramp_xb_normal_probe-defectgt | 109/119 (0.916) | 109 | 0.9174 | 0.5158 | 1.00000 | 0 | +0 / −0 | — | — |
| CNN + VSS | ramp_xb_normal_probe-defectpred | 109/119 (0.916) | 108 | 0.9174 | 0.5158 | 1.00000 | 0 | +0 / −1 | — | — |
| CNN + VSS | ramp_xb_normal_probe-normal | 109/119 (0.916) | 109 | 0.9174 | 0.5158 | 1.00000 | 0 | +0 / −0 | — | — |
| CNN + VSS | scope_normal_decoder_only | 109/119 (0.916) | 115 | 0.9170 | 0.5143 | 0.99989 | 4 | +7 / −3 | — | — |
| CNN + VSS | scope_normal_encoder_only | 109/119 (0.916) | 107 | 0.9182 | 0.5171 | 0.99987 | 4 | +3 / −9 | — | — |
| CNN + VSS | scope_normal_no_ss2d | 109/119 (0.916) | 107 | 0.9179 | 0.5148 | 0.99983 | 4 | +3 / −10 | — | — |
| CNN + VSS | scope_normal_ss2d_only | 109/119 (0.916) | 108 | 0.9174 | 0.5159 | 1.00000 | 0 | +0 / −1 | — | — |

## unet_mobilenetv2 gates
  int8_balanced                    avg=accept decision=reject test lost=+0 flips=11 changed=19 | alarm +2/-7 detection -1/+1  HARM
  int8_defect                      avg=accept decision=reject test lost=+2 flips=14 changed=25 | alarm +4/-7 detection -2/+1  HARM
  int8_natural                     avg=accept decision=reject test lost=+1 flips=12 changed=25 | alarm +2/-7 detection -2/+1  HARM
  int8_normal                      avg=accept decision=reject test lost=+0 flips=10 changed=15 | alarm +2/-6 detection -1/+1  HARM
  ramp_normal_probe-defectgt       avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-defectpred     avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-normal         avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=+0 flips=4 changed=10 | alarm +2/-2 detection -0/+0  HARM
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=+0 flips=2 changed=8 | alarm +1/-1 detection -0/+0  HARM
  ramp_xb_normal_probe-normal      avg=accept decision=reject test lost=+1 flips=3 changed=9 | alarm +1/-1 detection -1/+0  HARM
  scope_normal_decoder_only        avg=accept decision=accept test lost=+0 flips=1 changed=5 | alarm +0/-1 detection -0/+0
  scope_normal_encoder_only        avg=reject decision=reject test lost=+3 flips=17 changed=32 | alarm +4/-11 detection -2/+0  HARM
## unet_resnet18 gates
  int8_balanced                    avg=reject decision=reject test lost=+1 flips=4 changed=7 | alarm +2/-1 detection -1/+0  HARM
  int8_defect                      avg=accept decision=reject test lost=+1 flips=3 changed=6 | alarm +2/-0 detection -1/+0  HARM
  int8_natural                     avg=accept decision=reject test lost=+1 flips=3 changed=8 | alarm +1/-1 detection -1/+0  HARM
  int8_normal                      avg=accept decision=reject test lost=+2 flips=5 changed=10 | alarm +2/-1 detection -2/+0  HARM
  ramp_normal_probe-defectgt       avg=accept decision=reject test lost=+1 flips=1 changed=3 | alarm +0/-0 detection -1/+0  HARM
  ramp_normal_probe-defectpred     avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-normal         avg=accept decision=reject test lost=+2 flips=2 changed=4 | alarm +0/-0 detection -2/+0  HARM
  ramp_xb_normal_probe-defectgt    avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectpred  avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-normal      avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  scope_normal_decoder_only        avg=accept decision=accept test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  scope_normal_encoder_only        avg=accept decision=reject test lost=+2 flips=4 changed=7 | alarm +1/-1 detection -2/+0  HARM
## vmamba_cnn_seg gates
  int8_balanced                    avg=accept decision=reject test lost=+0 flips=6 changed=12 | alarm +1/-5 detection -0/+0  HARM
  int8_defect                      avg=accept decision=reject test lost=-1 flips=10 changed=28 | alarm +4/-4 detection -0/+2  HARM
  int8_natural                     avg=accept decision=reject test lost=+1 flips=10 changed=24 | alarm +2/-8 detection -0/+0  HARM
  int8_normal                      avg=accept decision=reject test lost=+0 flips=4 changed=12 | alarm +0/-3 detection -0/+1
  ramp_normal_probe-defectgt       avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-defectpred     avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-normal         avg=accept decision=accept test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectgt    avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectpred  avg=accept decision=accept test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-normal      avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  scope_normal_decoder_only        avg=accept decision=reject test lost=+0 flips=4 changed=10 | alarm +3/-1 detection -0/+0  HARM
  scope_normal_encoder_only        avg=accept decision=reject test lost=+0 flips=4 changed=12 | alarm +0/-3 detection -0/+1
  scope_normal_no_ss2d             avg=accept decision=reject test lost=+0 flips=4 changed=13 | alarm +0/-3 detection -0/+1
  scope_normal_ss2d_only           avg=accept decision=accept test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
