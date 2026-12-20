| Model | Variant | Recall | False defects | Image AP | Defect IoU | Pixel agreement | Flips | Comp. +/- | 4-thread ms | 1-thread ms |
|---|---|---|---|---|---|---|---|---|---|---|
| U-Net MobileNetV2 | fp32 | 519/659 (0.788) | 31 | 0.9783 | 0.7095 | — | — | — | — | — |
| U-Net MobileNetV2 | int8_balanced | 530/659 (0.804) | 85 | 0.9692 | 0.6978 | 0.99810 | 36 | +84 / −18 | — | — |
| U-Net MobileNetV2 | int8_defect | 536/659 (0.813) | 86 | 0.9655 | 0.6965 | 0.99809 | 31 | +80 / −15 | — | — |
| U-Net MobileNetV2 | int8_natural | 534/659 (0.810) | 85 | 0.9663 | 0.6981 | 0.99812 | 32 | +89 / −18 | — | — |
| U-Net MobileNetV2 | int8_normal | 529/659 (0.803) | 81 | 0.9596 | 0.6961 | 0.99803 | 31 | +77 / −17 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-defectgt | 521/659 (0.791) | 32 | 0.9784 | 0.7091 | 0.99991 | 0 | +4 / −2 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-defectpred | 520/659 (0.789) | 32 | 0.9784 | 0.7092 | 0.99978 | 0 | +1 / −0 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-normal | 520/659 (0.789) | 32 | 0.9784 | 0.7092 | 0.99978 | 0 | +1 / −0 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectgt | 520/659 (0.789) | 29 | 0.9782 | 0.7100 | 0.99990 | 1 | +2 / −3 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectpred | 524/659 (0.795) | 33 | 0.9784 | 0.7099 | 0.99979 | 2 | +5 / −4 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-normal | 521/659 (0.791) | 32 | 0.9772 | 0.7101 | 0.99965 | 1 | +7 / −8 | — | — |
| U-Net MobileNetV2 | scope_normal_decoder_only | 519/659 (0.788) | 29 | 0.9718 | 0.7092 | 0.99965 | 0 | +0 / −1 | — | — |
| U-Net MobileNetV2 | scope_normal_encoder_only | 524/659 (0.795) | 178 | 0.9529 | 0.6441 | 0.99617 | 76 | +184 / −36 | — | — |
| U-Net ResNet18 | fp32 | 495/659 (0.751) | 27 | 0.9596 | 0.6941 | — | — | — | — | — |
| U-Net ResNet18 | int8_balanced | 492/659 (0.747) | 28 | 0.9598 | 0.6943 | 0.99957 | 5 | +8 / −9 | — | — |
| U-Net ResNet18 | int8_defect | 487/659 (0.739) | 17 | 0.9578 | 0.6902 | 0.99958 | 8 | +1 / −23 | — | — |
| U-Net ResNet18 | int8_natural | 492/659 (0.747) | 20 | 0.9585 | 0.6923 | 0.99961 | 5 | +4 / −13 | — | — |
| U-Net ResNet18 | int8_normal | 490/659 (0.744) | 60 | 0.9571 | 0.2629 | 0.98987 | 7 | +18 / −10 | — | — |
| U-Net ResNet18 | ramp_normal_probe-defectgt | 497/659 (0.754) | 24 | 0.9580 | 0.6945 | 0.99958 | 6 | +9 / −7 | — | — |
| U-Net ResNet18 | ramp_normal_probe-defectpred | 493/659 (0.748) | 26 | 0.9596 | 0.6944 | 0.99991 | 4 | +2 / −4 | — | — |
| U-Net ResNet18 | ramp_normal_probe-normal | 497/659 (0.754) | 24 | 0.9580 | 0.6945 | 0.99958 | 6 | +9 / −7 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-defectgt | 497/659 (0.754) | 24 | 0.9580 | 0.6945 | 0.99958 | 6 | +9 / −7 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-defectpred | 493/659 (0.748) | 26 | 0.9596 | 0.6944 | 0.99991 | 4 | +2 / −4 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-normal | 495/659 (0.751) | 26 | 0.9596 | 0.6919 | 0.99938 | 0 | +2 / −1 | — | — |
| U-Net ResNet18 | scope_normal_decoder_only | 487/659 (0.739) | 62 | 0.9574 | 0.2583 | 0.98984 | 5 | +10 / −10 | — | — |
| U-Net ResNet18 | scope_normal_encoder_only | 498/659 (0.756) | 29 | 0.9593 | 0.6924 | 0.99933 | 13 | +16 / −17 | — | — |
| CNN + VSS | fp32 | 387/659 (0.587) | 412 | 0.8174 | 0.4588 | — | — | — | — | — |
| CNN + VSS | int8_balanced | 390/659 (0.592) | 400 | 0.8183 | 0.4516 | 0.99885 | 33 | +50 / −73 | — | — |
| CNN + VSS | int8_defect | 383/659 (0.581) | 412 | 0.8172 | 0.4563 | 0.99887 | 28 | +52 / −76 | — | — |
| CNN + VSS | int8_natural | 390/659 (0.592) | 390 | 0.8186 | 0.4540 | 0.99895 | 23 | +42 / −72 | — | — |
| CNN + VSS | int8_normal | 374/659 (0.568) | 352 | 0.8169 | 0.4618 | 0.99807 | 38 | +40 / −143 | — | — |
| CNN + VSS | ramp_normal_probe-defectgt | 387/659 (0.587) | 409 | 0.8175 | 0.4588 | 0.99999 | 0 | +0 / −3 | — | — |
| CNN + VSS | ramp_normal_probe-defectpred | 387/659 (0.587) | 409 | 0.8175 | 0.4588 | 0.99999 | 0 | +0 / −3 | — | — |
| CNN + VSS | ramp_normal_probe-normal | 387/659 (0.587) | 409 | 0.8175 | 0.4588 | 0.99999 | 0 | +0 / −3 | — | — |
| CNN + VSS | ramp_xb_normal_probe-defectgt | 387/659 (0.587) | 409 | 0.8175 | 0.4588 | 0.99999 | 0 | +0 / −3 | — | — |
| CNN + VSS | ramp_xb_normal_probe-defectpred | 387/659 (0.587) | 409 | 0.8175 | 0.4588 | 0.99999 | 0 | +0 / −3 | — | — |
| CNN + VSS | ramp_xb_normal_probe-normal | 387/659 (0.587) | 409 | 0.8175 | 0.4588 | 0.99999 | 0 | +0 / −3 | — | — |
| CNN + VSS | scope_normal_decoder_only | 388/659 (0.589) | 380 | 0.8166 | 0.4603 | 0.99919 | 11 | +16 / −62 | — | — |
| CNN + VSS | scope_normal_encoder_only | 374/659 (0.568) | 357 | 0.8169 | 0.4609 | 0.99825 | 32 | +31 / −130 | — | — |
| CNN + VSS | scope_normal_no_ss2d | 373/659 (0.566) | 353 | 0.8161 | 0.4616 | 0.99810 | 35 | +36 / −141 | — | — |
| CNN + VSS | scope_normal_ss2d_only | 389/659 (0.590) | 402 | 0.8179 | 0.4586 | 0.99983 | 5 | +10 / −20 | — | — |

## unet_mobilenetv2 gates
  int8_balanced                    avg=reject decision=reject test lost=-11 flips=36 changed=102 | alarm +18/-2 detection -3/+13  HARM
  int8_defect                      avg=reject decision=reject test lost=-17 flips=31 changed=95 | alarm +15/-1 detection -3/+12  HARM
  int8_natural                     avg=reject decision=reject test lost=-15 flips=32 changed=107 | alarm +18/-1 detection -2/+11  HARM
  int8_normal                      avg=reject decision=reject test lost=-10 flips=31 changed=94 | alarm +19/-0 detection -2/+10  HARM
  ramp_normal_probe-defectgt       avg=accept decision=accept test lost=-2 flips=0 changed=6 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-defectpred     avg=accept decision=accept test lost=-1 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-normal         avg=accept decision=accept test lost=-1 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectgt    avg=accept decision=accept test lost=-1 flips=1 changed=5 | alarm +0/-0 detection -0/+1
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=-5 flips=2 changed=9 | alarm +0/-0 detection -0/+2
  ramp_xb_normal_probe-normal      avg=accept decision=reject test lost=-2 flips=1 changed=15 | alarm +0/-0 detection -0/+1
  scope_normal_decoder_only        avg=accept decision=accept test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  scope_normal_encoder_only        avg=reject decision=reject test lost=-5 flips=76 changed=220 | alarm +45/-2 detection -8/+21  HARM
## unet_resnet18 gates
  int8_balanced                    avg=accept decision=reject test lost=+3 flips=5 changed=17 | alarm +0/-2 detection -1/+2  HARM
  int8_defect                      avg=accept decision=reject test lost=+8 flips=8 changed=24 | alarm +0/-4 detection -4/+0  HARM
  int8_natural                     avg=accept decision=reject test lost=+3 flips=5 changed=17 | alarm +0/-2 detection -2/+1  HARM
  int8_normal                      avg=reject decision=reject test lost=+5 flips=7 changed=28 | alarm +1/-2 detection -3/+1  HARM
  ramp_normal_probe-defectgt       avg=accept decision=reject test lost=-2 flips=6 changed=16 | alarm +1/-1 detection -1/+3  HARM
  ramp_normal_probe-defectpred     avg=accept decision=reject test lost=+2 flips=4 changed=6 | alarm +1/-2 detection -1/+0  HARM
  ramp_normal_probe-normal         avg=accept decision=reject test lost=-2 flips=6 changed=16 | alarm +1/-1 detection -1/+3  HARM
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=-2 flips=6 changed=16 | alarm +1/-1 detection -1/+3  HARM
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=+2 flips=4 changed=6 | alarm +1/-2 detection -1/+0  HARM
  ramp_xb_normal_probe-normal      avg=accept decision=accept test lost=+0 flips=0 changed=3 | alarm +0/-0 detection -0/+0
  scope_normal_decoder_only        avg=reject decision=reject test lost=+8 flips=5 changed=20 | alarm +0/-1 detection -4/+0  HARM
  scope_normal_encoder_only        avg=reject decision=reject test lost=-3 flips=13 changed=33 | alarm +1/-3 detection -4/+5  HARM
## vmamba_cnn_seg gates
  int8_balanced                    avg=reject decision=reject test lost=-3 flips=33 changed=123 | alarm +17/-6 detection -4/+6  HARM
  int8_defect                      avg=reject decision=reject test lost=+4 flips=28 changed=128 | alarm +9/-10 detection -7/+2  HARM
  int8_natural                     avg=reject decision=reject test lost=-3 flips=23 changed=114 | alarm +6/-10 detection -4/+3  HARM
  int8_normal                      avg=reject decision=reject test lost=+13 flips=38 changed=183 | alarm +9/-17 detection -10/+2  HARM
  ramp_normal_probe-defectgt       avg=accept decision=accept test lost=+0 flips=0 changed=3 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-defectpred     avg=accept decision=accept test lost=+0 flips=0 changed=3 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-normal         avg=accept decision=accept test lost=+0 flips=0 changed=3 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectgt    avg=accept decision=accept test lost=+0 flips=0 changed=3 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectpred  avg=accept decision=accept test lost=+0 flips=0 changed=3 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-normal      avg=accept decision=accept test lost=+0 flips=0 changed=3 | alarm +0/-0 detection -0/+0
  scope_normal_decoder_only        avg=reject decision=reject test lost=-1 flips=11 changed=78 | alarm +1/-5 detection -4/+1  HARM
  scope_normal_encoder_only        avg=reject decision=reject test lost=+13 flips=32 changed=161 | alarm +6/-16 detection -9/+1  HARM
  scope_normal_no_ss2d             avg=reject decision=reject test lost=+14 flips=35 changed=177 | alarm +6/-18 detection -10/+1  HARM
  scope_normal_ss2d_only           avg=accept decision=reject test lost=-2 flips=5 changed=30 | alarm +0/-3 detection -1/+1  HARM
