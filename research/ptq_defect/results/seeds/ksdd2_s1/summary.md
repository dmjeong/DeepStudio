| Model | Variant | Recall | False defects | Image AP | Defect IoU | Pixel agreement | Flips | Comp. +/- | 4-thread ms | 1-thread ms |
|---|---|---|---|---|---|---|---|---|---|---|
| U-Net MobileNetV2 | fp32 | 110/119 (0.924) | 27 | 0.9568 | 0.6638 | — | — | — | — | — |
| U-Net MobileNetV2 | int8_balanced | 112/119 (0.941) | 24 | 0.9653 | 0.6624 | 0.99985 | 8 | +6 / −11 | — | — |
| U-Net MobileNetV2 | int8_defect | 109/119 (0.916) | 31 | 0.9577 | 0.6641 | 0.99985 | 7 | +8 / −8 | — | — |
| U-Net MobileNetV2 | int8_natural | 110/119 (0.924) | 32 | 0.9577 | 0.6653 | 0.99986 | 8 | +7 / −5 | — | — |
| U-Net MobileNetV2 | int8_normal | 112/119 (0.941) | 24 | 0.9651 | 0.6571 | 0.99984 | 9 | +7 / −8 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-defectgt | 110/119 (0.924) | 28 | 0.9568 | 0.6638 | 0.99999 | 1 | +1 / −0 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-defectpred | 110/119 (0.924) | 28 | 0.9568 | 0.6638 | 0.99999 | 1 | +1 / −0 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-normal | 110/119 (0.924) | 28 | 0.9568 | 0.6638 | 0.99999 | 1 | +1 / −0 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectgt | 111/119 (0.933) | 26 | 0.9585 | 0.6655 | 0.99991 | 4 | +4 / −2 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectpred | 111/119 (0.933) | 28 | 0.9571 | 0.6646 | 0.99995 | 3 | +3 / −1 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-normal | 111/119 (0.933) | 24 | 0.9566 | 0.6651 | 0.99990 | 4 | +3 / −3 | — | — |
| U-Net MobileNetV2 | scope_normal_decoder_only | 110/119 (0.924) | 26 | 0.9573 | 0.6638 | 0.99999 | 0 | +0 / −0 | — | — |
| U-Net MobileNetV2 | scope_normal_encoder_only | 108/119 (0.908) | 20 | 0.9554 | 0.6509 | 0.99965 | 12 | +6 / −19 | — | — |
| U-Net ResNet18 | fp32 | 109/119 (0.916) | 41 | 0.9497 | 0.6737 | — | — | — | — | — |
| U-Net ResNet18 | int8_balanced | 109/119 (0.916) | 40 | 0.9467 | 0.6714 | 0.99987 | 5 | +7 / −7 | — | — |
| U-Net ResNet18 | int8_defect | 111/119 (0.933) | 41 | 0.9523 | 0.6692 | 0.99989 | 4 | +7 / −3 | — | — |
| U-Net ResNet18 | int8_natural | 110/119 (0.924) | 42 | 0.9500 | 0.6730 | 0.99991 | 4 | +5 / −3 | — | — |
| U-Net ResNet18 | int8_normal | 109/119 (0.916) | 44 | 0.9491 | 0.6720 | 0.99990 | 2 | +9 / −4 | — | — |
| U-Net ResNet18 | ramp_normal_probe-defectgt | 109/119 (0.916) | 42 | 0.9488 | 0.6748 | 0.99997 | 3 | +3 / −2 | — | — |
| U-Net ResNet18 | ramp_normal_probe-defectpred | 109/119 (0.916) | 42 | 0.9497 | 0.6738 | 1.00000 | 1 | +1 / −0 | — | — |
| U-Net ResNet18 | ramp_normal_probe-normal | 109/119 (0.916) | 39 | 0.9499 | 0.6781 | 0.99991 | 2 | +2 / −3 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-defectgt | 109/119 (0.916) | 42 | 0.9497 | 0.6738 | 1.00000 | 1 | +1 / −0 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-defectpred | 109/119 (0.916) | 42 | 0.9497 | 0.6738 | 1.00000 | 1 | +1 / −0 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-normal | 109/119 (0.916) | 41 | 0.9497 | 0.6738 | 1.00000 | 0 | +0 / −0 | — | — |
| U-Net ResNet18 | scope_normal_decoder_only | 109/119 (0.916) | 40 | 0.9497 | 0.6738 | 0.99999 | 0 | +0 / −1 | — | — |
| U-Net ResNet18 | scope_normal_encoder_only | 109/119 (0.916) | 39 | 0.9510 | 0.6697 | 0.99987 | 2 | +5 / −5 | — | — |
| CNN + VSS | fp32 | 108/119 (0.908) | 56 | 0.9336 | 0.5873 | — | — | — | — | — |
| CNN + VSS | int8_balanced | 107/119 (0.899) | 60 | 0.9323 | 0.5867 | 0.99987 | 7 | +9 / −6 | — | — |
| CNN + VSS | int8_defect | 109/119 (0.916) | 73 | 0.9345 | 0.5819 | 0.99984 | 12 | +22 / −1 | — | — |
| CNN + VSS | int8_natural | 107/119 (0.899) | 56 | 0.9349 | 0.5965 | 0.99986 | 9 | +7 / −8 | — | — |
| CNN + VSS | int8_normal | 107/119 (0.899) | 50 | 0.9356 | 0.5771 | 0.99949 | 10 | +6 / −22 | — | — |
| CNN + VSS | ramp_normal_probe-defectgt | 108/119 (0.908) | 57 | 0.9336 | 0.5871 | 1.00000 | 1 | +1 / −0 | — | — |
| CNN + VSS | ramp_normal_probe-defectpred | 108/119 (0.908) | 57 | 0.9336 | 0.5871 | 1.00000 | 1 | +1 / −0 | — | — |
| CNN + VSS | ramp_normal_probe-normal | 108/119 (0.908) | 56 | 0.9336 | 0.5874 | 1.00000 | 0 | +0 / −0 | — | — |
| CNN + VSS | ramp_xb_normal_probe-defectgt | 108/119 (0.908) | 56 | 0.9336 | 0.5874 | 1.00000 | 0 | +0 / −0 | — | — |
| CNN + VSS | ramp_xb_normal_probe-defectpred | 108/119 (0.908) | 57 | 0.9336 | 0.5871 | 1.00000 | 1 | +1 / −0 | — | — |
| CNN + VSS | ramp_xb_normal_probe-normal | 108/119 (0.908) | 56 | 0.9334 | 0.5850 | 0.99961 | 3 | +2 / −5 | — | — |
| CNN + VSS | scope_normal_decoder_only | 107/119 (0.899) | 57 | 0.9350 | 0.5870 | 0.99987 | 5 | +7 / −6 | — | — |
| CNN + VSS | scope_normal_encoder_only | 107/119 (0.899) | 50 | 0.9347 | 0.5795 | 0.99951 | 10 | +6 / −18 | — | — |
| CNN + VSS | scope_normal_no_ss2d | 107/119 (0.899) | 49 | 0.9356 | 0.5761 | 0.99949 | 11 | +6 / −22 | — | — |
| CNN + VSS | scope_normal_ss2d_only | 108/119 (0.908) | 56 | 0.9334 | 0.5877 | 0.99999 | 2 | +1 / −1 | — | — |

## unet_mobilenetv2 gates
  int8_balanced                    avg=accept decision=reject test lost=-2 flips=8 changed=17 | alarm +2/-4 detection -0/+2  HARM
  int8_defect                      avg=accept decision=reject test lost=+1 flips=7 changed=16 | alarm +3/-2 detection -1/+1  HARM
  int8_natural                     avg=accept decision=reject test lost=+0 flips=8 changed=12 | alarm +3/-3 detection -1/+1  HARM
  int8_normal                      avg=accept decision=accept test lost=-2 flips=9 changed=15 | alarm +3/-4 detection -0/+2  HARM
  ramp_normal_probe-defectgt       avg=accept decision=accept test lost=+0 flips=1 changed=1 | alarm +1/-0 detection -0/+0  HARM
  ramp_normal_probe-defectpred     avg=accept decision=accept test lost=+0 flips=1 changed=1 | alarm +1/-0 detection -0/+0  HARM
  ramp_normal_probe-normal         avg=accept decision=accept test lost=+0 flips=1 changed=1 | alarm +1/-0 detection -0/+0  HARM
  ramp_xb_normal_probe-defectgt    avg=accept decision=accept test lost=-1 flips=4 changed=6 | alarm +2/-1 detection -0/+1  HARM
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=-1 flips=3 changed=4 | alarm +1/-1 detection -0/+1  HARM
  ramp_xb_normal_probe-normal      avg=accept decision=reject test lost=-1 flips=4 changed=6 | alarm +1/-2 detection -0/+1  HARM
  scope_normal_decoder_only        avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  scope_normal_encoder_only        avg=reject decision=reject test lost=+2 flips=12 changed=25 | alarm +1/-8 detection -2/+1  HARM
## unet_resnet18 gates
  int8_balanced                    avg=accept decision=reject test lost=+0 flips=5 changed=14 | alarm +2/-1 detection -1/+1  HARM
  int8_defect                      avg=accept decision=reject test lost=-2 flips=4 changed=10 | alarm +2/-0 detection -0/+2  HARM
  int8_natural                     avg=accept decision=reject test lost=-1 flips=4 changed=8 | alarm +3/-0 detection -0/+1  HARM
  int8_normal                      avg=accept decision=reject test lost=+0 flips=2 changed=13 | alarm +2/-0 detection -0/+0  HARM
  ramp_normal_probe-defectgt       avg=accept decision=accept test lost=+0 flips=3 changed=5 | alarm +3/-0 detection -0/+0  HARM
  ramp_normal_probe-defectpred     avg=accept decision=accept test lost=+0 flips=1 changed=1 | alarm +1/-0 detection -0/+0  HARM
  ramp_normal_probe-normal         avg=accept decision=reject test lost=+0 flips=2 changed=5 | alarm +1/-1 detection -0/+0  HARM
  ramp_xb_normal_probe-defectgt    avg=accept decision=accept test lost=+0 flips=1 changed=1 | alarm +1/-0 detection -0/+0  HARM
  ramp_xb_normal_probe-defectpred  avg=accept decision=accept test lost=+0 flips=1 changed=1 | alarm +1/-0 detection -0/+0  HARM
  ramp_xb_normal_probe-normal      avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  scope_normal_decoder_only        avg=accept decision=reject test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  scope_normal_encoder_only        avg=accept decision=reject test lost=+0 flips=2 changed=10 | alarm +1/-1 detection -0/+0  HARM
## vmamba_cnn_seg gates
  int8_balanced                    avg=accept decision=reject test lost=+1 flips=7 changed=15 | alarm +3/-3 detection -1/+0  HARM
  int8_defect                      avg=accept decision=reject test lost=-1 flips=12 changed=23 | alarm +10/-0 detection -0/+2  HARM
  int8_natural                     avg=accept decision=reject test lost=+1 flips=9 changed=15 | alarm +5/-3 detection -1/+0  HARM
  int8_normal                      avg=reject decision=reject test lost=+1 flips=10 changed=28 | alarm +3/-6 detection -1/+0  HARM
  ramp_normal_probe-defectgt       avg=accept decision=accept test lost=+0 flips=1 changed=1 | alarm +1/-0 detection -0/+0  HARM
  ramp_normal_probe-defectpred     avg=accept decision=accept test lost=+0 flips=1 changed=1 | alarm +1/-0 detection -0/+0  HARM
  ramp_normal_probe-normal         avg=accept decision=reject test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectpred  avg=accept decision=accept test lost=+0 flips=1 changed=1 | alarm +1/-0 detection -0/+0  HARM
  ramp_xb_normal_probe-normal      avg=reject decision=reject test lost=+0 flips=3 changed=7 | alarm +2/-1 detection -0/+0  HARM
  scope_normal_decoder_only        avg=accept decision=reject test lost=+1 flips=5 changed=13 | alarm +3/-1 detection -1/+0  HARM
  scope_normal_encoder_only        avg=reject decision=reject test lost=+1 flips=10 changed=24 | alarm +4/-5 detection -1/+0  HARM
  scope_normal_no_ss2d             avg=reject decision=reject test lost=+1 flips=11 changed=28 | alarm +3/-7 detection -1/+0  HARM
  scope_normal_ss2d_only           avg=accept decision=accept test lost=+0 flips=2 changed=2 | alarm +1/-1 detection -0/+0  HARM
