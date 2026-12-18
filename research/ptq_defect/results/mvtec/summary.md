| Model | Variant | Recall | False defects | Image AP | Defect IoU | Pixel agreement | Flips | Comp. +/- | 4-thread ms | 1-thread ms |
|---|---|---|---|---|---|---|---|---|---|---|
| U-Net MobileNetV2 | fp32 | 530/659 (0.804) | 29 | 0.9749 | 0.7267 | — | — | — | 11.3 | 34.4 |
| U-Net MobileNetV2 | int8_balanced | 529/659 (0.803) | 40 | 0.9750 | 0.7186 | 0.99887 | 26 | +27 / −26 | 7.1 | 18.3 |
| U-Net MobileNetV2 | int8_defect | 534/659 (0.810) | 36 | 0.9738 | 0.7194 | 0.99868 | 25 | +26 / −23 | 7.1 | 18.8 |
| U-Net MobileNetV2 | int8_natural | 530/659 (0.804) | 48 | 0.9737 | 0.7206 | 0.99866 | 21 | +40 / −23 | 7.2 | 18.7 |
| U-Net MobileNetV2 | int8_normal | 539/659 (0.818) | 36 | 0.9780 | 0.7218 | 0.99877 | 16 | +31 / −20 | 6.7 | 18.4 |
| U-Net MobileNetV2 | ramp_normal_probe-defectgt | 530/659 (0.804) | 28 | 0.9749 | 0.7267 | 0.99994 | 1 | +0 / −3 | 10.4 | 33.1 |
| U-Net MobileNetV2 | ramp_normal_probe-defectpred | 530/659 (0.804) | 28 | 0.9749 | 0.7266 | 0.99997 | 1 | +1 / −1 | 11.0 | 32.9 |
| U-Net MobileNetV2 | ramp_normal_probe-normal | 530/659 (0.804) | 28 | 0.9748 | 0.7268 | 0.99989 | 1 | +1 / −4 | 11.3 | 34.0 |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectgt | 530/659 (0.804) | 31 | 0.9746 | 0.7263 | 0.99980 | 1 | +4 / −5 | 11.4 | 32.8 |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectpred | 526/659 (0.798) | 30 | 0.9751 | 0.7263 | 0.99967 | 4 | +4 / −6 | 11.1 | 30.6 |
| U-Net MobileNetV2 | ramp_xb_normal_probe-normal | 528/659 (0.801) | 29 | 0.9749 | 0.7267 | 0.99991 | 2 | +1 / −4 | 11.1 | 32.7 |
| U-Net MobileNetV2 | scope_normal_decoder_only | 530/659 (0.804) | 27 | 0.9747 | 0.7251 | 0.99974 | 1 | +1 / −1 | 12.9 | 33.5 |
| U-Net MobileNetV2 | scope_normal_encoder_only | 533/659 (0.809) | 83 | 0.9687 | 0.6969 | 0.99764 | 45 | +78 / −38 | 19.6 | 33.2 |
| U-Net ResNet18 | fp32 | 502/659 (0.762) | 30 | 0.9736 | 0.7065 | — | — | — | 57.0 | 215.0 |
| U-Net ResNet18 | int8_balanced | 503/659 (0.763) | 34 | 0.9736 | 0.7064 | 0.99954 | 5 | +13 / −4 | 26.7 | 78.8 |
| U-Net ResNet18 | int8_defect | 499/659 (0.757) | 33 | 0.9740 | 0.7068 | 0.99958 | 13 | +18 / −10 | 27.0 | 83.3 |
| U-Net ResNet18 | int8_natural | 504/659 (0.765) | 38 | 0.9751 | 0.7076 | 0.99957 | 9 | +20 / −5 | 26.7 | 84.7 |
| U-Net ResNet18 | int8_normal | 504/659 (0.765) | 31 | 0.9608 | 0.6764 | 0.99774 | 12 | +18 / −12 | 26.3 | 80.2 |
| U-Net ResNet18 | ramp_normal_probe-defectgt | 501/659 (0.760) | 33 | 0.9736 | 0.7066 | 0.99984 | 3 | +7 / −2 | 51.3 | 187.7 |
| U-Net ResNet18 | ramp_normal_probe-defectpred | 501/659 (0.760) | 33 | 0.9736 | 0.7066 | 0.99984 | 3 | +7 / −2 | 50.5 | 184.5 |
| U-Net ResNet18 | ramp_normal_probe-normal | 505/659 (0.766) | 30 | 0.9722 | 0.7064 | 0.99960 | 4 | +10 / −6 | 46.3 | 163.4 |
| U-Net ResNet18 | ramp_xb_normal_probe-defectgt | 502/659 (0.762) | 32 | 0.9736 | 0.7067 | 0.99986 | 2 | +6 / −1 | 51.3 | 190.4 |
| U-Net ResNet18 | ramp_xb_normal_probe-defectpred | 501/659 (0.760) | 33 | 0.9736 | 0.7066 | 0.99984 | 3 | +7 / −2 | 51.6 | 188.2 |
| U-Net ResNet18 | ramp_xb_normal_probe-normal | 503/659 (0.763) | 30 | 0.9717 | 0.6702 | 0.99782 | 1 | +4 / −1 | 54.7 | 205.3 |
| U-Net ResNet18 | scope_normal_decoder_only | 503/659 (0.763) | 29 | 0.9608 | 0.6764 | 0.99791 | 1 | +3 / −2 | 43.6 | 159.2 |
| U-Net ResNet18 | scope_normal_encoder_only | 507/659 (0.769) | 35 | 0.9720 | 0.7048 | 0.99923 | 17 | +27 / −9 | 50.1 | 185.3 |
| CNN + VSS | fp32 | 379/659 (0.575) | 282 | 0.8276 | 0.4695 | — | — | — | 38.0 | 84.3 |
| CNN + VSS | int8_balanced | 381/659 (0.578) | 290 | 0.8275 | 0.4621 | 0.99917 | 20 | +47 / −38 | 33.6 | 64.5 |
| CNN + VSS | int8_defect | 384/659 (0.583) | 305 | 0.8281 | 0.4630 | 0.99909 | 24 | +68 / −38 | 33.4 | 63.2 |
| CNN + VSS | int8_natural | 379/659 (0.575) | 283 | 0.8255 | 0.4698 | 0.99938 | 24 | +44 / −36 | 34.4 | 63.4 |
| CNN + VSS | int8_normal | 379/659 (0.575) | 285 | 0.8270 | 0.4649 | 0.99925 | 22 | +44 / −50 | 33.8 | 65.6 |
| CNN + VSS | ramp_normal_probe-defectgt | 377/659 (0.572) | 276 | 0.8279 | 0.4697 | 0.99990 | 2 | +4 / −8 | 38.9 | 84.6 |
| CNN + VSS | ramp_normal_probe-defectpred | 379/659 (0.575) | 278 | 0.8274 | 0.4695 | 0.99996 | 1 | +2 / −2 | 38.3 | 83.6 |
| CNN + VSS | ramp_normal_probe-normal | 379/659 (0.575) | 281 | 0.8276 | 0.4695 | 0.99998 | 1 | +1 / −0 | 39.3 | 85.7 |
| CNN + VSS | ramp_xb_normal_probe-defectgt | 379/659 (0.575) | 281 | 0.8276 | 0.4695 | 0.99998 | 1 | +1 / −0 | 37.6 | 78.0 |
| CNN + VSS | ramp_xb_normal_probe-defectpred | 379/659 (0.575) | 281 | 0.8276 | 0.4695 | 0.99998 | 1 | +1 / −0 | 36.3 | 87.1 |
| CNN + VSS | ramp_xb_normal_probe-normal | 379/659 (0.575) | 281 | 0.8276 | 0.4695 | 0.99998 | 1 | +1 / −0 | 36.7 | 86.0 |
| CNN + VSS | scope_normal_decoder_only | 379/659 (0.575) | 282 | 0.8268 | 0.4635 | 0.99946 | 11 | +24 / −27 | 32.6 | 66.5 |
| CNN + VSS | scope_normal_encoder_only | 376/659 (0.571) | 282 | 0.8275 | 0.4652 | 0.99928 | 22 | +37 / −49 | 38.5 | 81.7 |
| CNN + VSS | scope_normal_no_ss2d | 380/659 (0.577) | 283 | 0.8273 | 0.4652 | 0.99926 | 20 | +41 / −52 | 32.4 | 64.2 |
| CNN + VSS | scope_normal_ss2d_only | 379/659 (0.575) | 280 | 0.8274 | 0.4694 | 0.99992 | 3 | +5 / −6 | 38.1 | 90.2 |

## unet_mobilenetv2 gates
  int8_balanced                    avg=reject decision=reject test lost=+1 flips=26 changed=53 | alarm +7/-3 detection -10/+6  HARM
  int8_defect                      avg=reject decision=reject test lost=-4 flips=25 changed=49 | alarm +7/-2 detection -9/+7  HARM
  int8_natural                     avg=reject decision=reject test lost=+0 flips=21 changed=63 | alarm +7/-1 detection -8/+5  HARM
  int8_normal                      avg=reject decision=reject test lost=-9 flips=16 changed=51 | alarm +2/-0 detection -6/+8  HARM
  ramp_normal_probe-defectgt       avg=accept decision=reject test lost=+0 flips=1 changed=3 | alarm +0/-1 detection -0/+0
  ramp_normal_probe-defectpred     avg=accept decision=reject test lost=+0 flips=1 changed=2 | alarm +0/-1 detection -0/+0
  ramp_normal_probe-normal         avg=accept decision=reject test lost=+0 flips=1 changed=5 | alarm +0/-1 detection -0/+0
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=+0 flips=1 changed=9 | alarm +1/-0 detection -0/+0  HARM
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=+4 flips=4 changed=10 | alarm +0/-1 detection -2/+1  HARM
  ramp_xb_normal_probe-normal      avg=accept decision=reject test lost=+2 flips=2 changed=5 | alarm +0/-0 detection -2/+0  HARM
  scope_normal_decoder_only        avg=accept decision=reject test lost=+0 flips=1 changed=2 | alarm +0/-1 detection -0/+0
  scope_normal_encoder_only        avg=reject decision=reject test lost=-3 flips=45 changed=116 | alarm +20/-1 detection -9/+15  HARM
## unet_resnet18 gates
  int8_balanced                    avg=accept decision=reject test lost=-1 flips=5 changed=17 | alarm +0/-0 detection -1/+4  HARM
  int8_defect                      avg=accept decision=reject test lost=+3 flips=13 changed=28 | alarm +2/-1 detection -3/+7  HARM
  int8_natural                     avg=accept decision=reject test lost=-2 flips=9 changed=25 | alarm +1/-1 detection -1/+6  HARM
  int8_normal                      avg=reject decision=reject test lost=-2 flips=12 changed=30 | alarm +1/-1 detection -5/+5  HARM
  ramp_normal_probe-defectgt       avg=accept decision=reject test lost=+1 flips=3 changed=9 | alarm +1/-0 detection -0/+2  HARM
  ramp_normal_probe-defectpred     avg=accept decision=reject test lost=+1 flips=3 changed=9 | alarm +1/-0 detection -0/+2  HARM
  ramp_normal_probe-normal         avg=accept decision=reject test lost=-3 flips=4 changed=16 | alarm +2/-0 detection -1/+1  HARM
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=+0 flips=2 changed=7 | alarm +1/-0 detection -0/+1  HARM
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=+1 flips=3 changed=9 | alarm +1/-0 detection -0/+2  HARM
  ramp_xb_normal_probe-normal      avg=reject decision=reject test lost=-1 flips=1 changed=5 | alarm +0/-0 detection -1/+0  HARM
  scope_normal_decoder_only        avg=reject decision=reject test lost=-1 flips=1 changed=5 | alarm +0/-0 detection -1/+0  HARM
  scope_normal_encoder_only        avg=reject decision=reject test lost=-5 flips=17 changed=36 | alarm +4/-1 detection -4/+8  HARM
## vmamba_cnn_seg gates
  int8_balanced                    avg=reject decision=reject test lost=-2 flips=20 changed=85 | alarm +10/-3 detection -1/+6  HARM
  int8_defect                      avg=reject decision=reject test lost=-5 flips=24 changed=106 | alarm +12/-4 detection -1/+7  HARM
  int8_natural                     avg=reject decision=reject test lost=+0 flips=24 changed=80 | alarm +11/-6 detection -1/+6  HARM
  int8_normal                      avg=reject decision=reject test lost=+0 flips=22 changed=94 | alarm +9/-5 detection -1/+7  HARM
  ramp_normal_probe-defectgt       avg=accept decision=reject test lost=+2 flips=2 changed=12 | alarm +1/-1 detection -0/+0  HARM
  ramp_normal_probe-defectpred     avg=accept decision=reject test lost=+0 flips=1 changed=4 | alarm +0/-1 detection -0/+0
  ramp_normal_probe-normal         avg=accept decision=reject test lost=+0 flips=1 changed=1 | alarm +1/-0 detection -0/+0  HARM
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=+0 flips=1 changed=1 | alarm +1/-0 detection -0/+0  HARM
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=+0 flips=1 changed=1 | alarm +1/-0 detection -0/+0  HARM
  ramp_xb_normal_probe-normal      avg=accept decision=reject test lost=+0 flips=1 changed=1 | alarm +1/-0 detection -0/+0  HARM
  scope_normal_decoder_only        avg=accept decision=reject test lost=+0 flips=11 changed=51 | alarm +7/-2 detection -0/+2  HARM
  scope_normal_encoder_only        avg=reject decision=reject test lost=+3 flips=22 changed=86 | alarm +10/-6 detection -1/+5  HARM
  scope_normal_no_ss2d             avg=reject decision=reject test lost=-1 flips=20 changed=93 | alarm +8/-5 detection -0/+7  HARM
  scope_normal_ss2d_only           avg=accept decision=reject test lost=+0 flips=3 changed=11 | alarm +3/-0 detection -0/+0  HARM
