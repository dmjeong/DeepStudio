| Model | Variant | Recall | False defects | Image AP | Defect IoU | Pixel agreement | Flips | Comp. +/- | 4-thread ms | 1-thread ms |
|---|---|---|---|---|---|---|---|---|---|---|
| U-Net MobileNetV2 | fp32 | 383/1112 (0.344) | 53 | 0.9312 | 0.5232 | — | — | — | — | — |
| U-Net MobileNetV2 | int8_balanced | 376/1112 (0.338) | 52 | 0.9310 | 0.5247 | 0.99980 | 20 | +22 / −26 | — | — |
| U-Net MobileNetV2 | int8_defect | 390/1112 (0.351) | 55 | 0.9291 | 0.5288 | 0.99979 | 25 | +26 / −25 | — | — |
| U-Net MobileNetV2 | int8_natural | 378/1112 (0.340) | 45 | 0.9316 | 0.5282 | 0.99979 | 14 | +21 / −21 | — | — |
| U-Net MobileNetV2 | int8_normal | 376/1112 (0.338) | 55 | 0.9305 | 0.5240 | 0.99980 | 24 | +24 / −30 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-defectgt | 384/1112 (0.345) | 53 | 0.9312 | 0.5233 | 0.99999 | 1 | +1 / −0 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-defectpred | 384/1112 (0.345) | 50 | 0.9308 | 0.5223 | 0.99997 | 1 | +1 / −3 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-normal | 384/1112 (0.345) | 53 | 0.9312 | 0.5233 | 0.99999 | 0 | +0 / −0 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectgt | 389/1112 (0.350) | 51 | 0.9307 | 0.5261 | 0.99991 | 5 | +11 / −6 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectpred | 389/1112 (0.350) | 51 | 0.9307 | 0.5261 | 0.99991 | 5 | +11 / −6 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-normal | 384/1112 (0.345) | 52 | 0.9310 | 0.5228 | 0.99999 | 2 | +1 / −2 | — | — |
| U-Net MobileNetV2 | scope_normal_decoder_only | 384/1112 (0.345) | 53 | 0.9316 | 0.5234 | 0.99998 | 1 | +1 / −1 | — | — |
| U-Net MobileNetV2 | scope_normal_encoder_only | 391/1112 (0.352) | 77 | 0.9244 | 0.5296 | 0.99953 | 44 | +71 / −26 | — | — |
| U-Net ResNet18 | fp32 | 421/1112 (0.379) | 102 | 0.9406 | 0.5800 | — | — | — | — | — |
| U-Net ResNet18 | int8_balanced | 413/1112 (0.371) | 101 | 0.9399 | 0.5767 | 0.99987 | 12 | +5 / −17 | — | — |
| U-Net ResNet18 | int8_defect | 414/1112 (0.372) | 98 | 0.9404 | 0.5743 | 0.99987 | 11 | +8 / −19 | — | — |
| U-Net ResNet18 | int8_natural | 413/1112 (0.371) | 98 | 0.9390 | 0.5789 | 0.99987 | 11 | +7 / −24 | — | — |
| U-Net ResNet18 | int8_normal | 418/1112 (0.376) | 103 | 0.9392 | 0.5774 | 0.99986 | 8 | +10 / −17 | — | — |
| U-Net ResNet18 | ramp_normal_probe-defectgt | 418/1112 (0.376) | 107 | 0.9404 | 0.5807 | 0.99989 | 9 | +14 / −15 | — | — |
| U-Net ResNet18 | ramp_normal_probe-defectpred | 426/1112 (0.383) | 107 | 0.9404 | 0.5838 | 0.99993 | 5 | +17 / −1 | — | — |
| U-Net ResNet18 | ramp_normal_probe-normal | 422/1112 (0.379) | 100 | 0.9405 | 0.5809 | 0.99997 | 2 | +2 / −5 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-defectgt | 418/1112 (0.376) | 107 | 0.9404 | 0.5807 | 0.99989 | 9 | +14 / −15 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-defectpred | 426/1112 (0.383) | 107 | 0.9404 | 0.5838 | 0.99993 | 5 | +17 / −1 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-normal | 422/1112 (0.379) | 100 | 0.9405 | 0.5809 | 0.99997 | 2 | +2 / −5 | — | — |
| U-Net ResNet18 | scope_normal_decoder_only | 424/1112 (0.381) | 105 | 0.9406 | 0.5807 | 0.99995 | 6 | +10 / −6 | — | — |
| U-Net ResNet18 | scope_normal_encoder_only | 424/1112 (0.381) | 107 | 0.9392 | 0.5806 | 0.99985 | 17 | +22 / −22 | — | — |
| CNN + VSS | fp32 | 167/1112 (0.150) | 474 | 0.6265 | 0.3475 | — | — | — | — | — |
| CNN + VSS | int8_balanced | 168/1112 (0.151) | 451 | 0.6260 | 0.3483 | 0.99981 | 4 | +12 / −38 | — | — |
| CNN + VSS | int8_defect | 168/1112 (0.151) | 450 | 0.6272 | 0.3499 | 0.99980 | 3 | +10 / −39 | — | — |
| CNN + VSS | int8_natural | 168/1112 (0.151) | 462 | 0.6248 | 0.3480 | 0.99981 | 1 | +14 / −21 | — | — |
| CNN + VSS | int8_normal | 167/1112 (0.150) | 460 | 0.6259 | 0.3467 | 0.99980 | 1 | +10 / −22 | — | — |
| CNN + VSS | ramp_normal_probe-defectgt | 167/1112 (0.150) | 474 | 0.6265 | 0.3475 | 1.00000 | 0 | +0 / −0 | — | — |
| CNN + VSS | ramp_normal_probe-defectpred | 167/1112 (0.150) | 474 | 0.6265 | 0.3475 | 1.00000 | 0 | +0 / −0 | — | — |
| CNN + VSS | ramp_normal_probe-normal | 167/1112 (0.150) | 473 | 0.6264 | 0.3474 | 0.99999 | 0 | +0 / −1 | — | — |
| CNN + VSS | ramp_xb_normal_probe-defectgt | 167/1112 (0.150) | 474 | 0.6265 | 0.3475 | 1.00000 | 0 | +0 / −0 | — | — |
| CNN + VSS | ramp_xb_normal_probe-defectpred | 167/1112 (0.150) | 473 | 0.6264 | 0.3474 | 0.99999 | 0 | +0 / −1 | — | — |
| CNN + VSS | ramp_xb_normal_probe-normal | 167/1112 (0.150) | 473 | 0.6264 | 0.3474 | 0.99999 | 0 | +0 / −1 | — | — |
| CNN + VSS | scope_normal_decoder_only | 168/1112 (0.151) | 483 | 0.6259 | 0.3455 | 0.99988 | 1 | +14 / −3 | — | — |
| CNN + VSS | scope_normal_encoder_only | 166/1112 (0.149) | 461 | 0.6263 | 0.3480 | 0.99983 | 2 | +6 / −25 | — | — |
| CNN + VSS | scope_normal_no_ss2d | 168/1112 (0.151) | 466 | 0.6257 | 0.3469 | 0.99980 | 1 | +13 / −20 | — | — |
| CNN + VSS | scope_normal_ss2d_only | 168/1112 (0.151) | 473 | 0.6265 | 0.3475 | 0.99999 | 2 | +1 / −3 | — | — |

## unet_mobilenetv2 gates
  int8_balanced                    avg=accept decision=reject test lost=+7 flips=20 changed=48 | alarm +2/-0 detection -10/+8  HARM
  int8_defect                      avg=accept decision=reject test lost=-7 flips=25 changed=51 | alarm +1/-1 detection -6/+17  HARM
  int8_natural                     avg=accept decision=reject test lost=+5 flips=14 changed=42 | alarm +1/-0 detection -5/+8  HARM
  int8_normal                      avg=accept decision=reject test lost=+7 flips=24 changed=54 | alarm +3/-0 detection -10/+11  HARM
  ramp_normal_probe-defectgt       avg=accept decision=accept test lost=-1 flips=1 changed=1 | alarm +0/-0 detection -0/+1
  ramp_normal_probe-defectpred     avg=accept decision=reject test lost=-1 flips=1 changed=4 | alarm +0/-0 detection -0/+1
  ramp_normal_probe-normal         avg=accept decision=reject test lost=-1 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=-6 flips=5 changed=17 | alarm +0/-0 detection -1/+4  HARM
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=-6 flips=5 changed=17 | alarm +0/-0 detection -1/+4  HARM
  ramp_xb_normal_probe-normal      avg=accept decision=reject test lost=-1 flips=2 changed=3 | alarm +0/-1 detection -0/+1
  scope_normal_decoder_only        avg=accept decision=reject test lost=-1 flips=1 changed=2 | alarm +0/-0 detection -0/+1
  scope_normal_encoder_only        avg=accept decision=reject test lost=-8 flips=44 changed=97 | alarm +8/-1 detection -14/+21  HARM
## unet_resnet18 gates
  int8_balanced                    avg=reject decision=reject test lost=+8 flips=12 changed=22 | alarm +4/-1 detection -7/+0  HARM
  int8_defect                      avg=accept decision=reject test lost=+7 flips=11 changed=27 | alarm +2/-1 detection -8/+0  HARM
  int8_natural                     avg=accept decision=reject test lost=+8 flips=11 changed=31 | alarm +3/-1 detection -6/+1  HARM
  int8_normal                      avg=accept decision=reject test lost=+3 flips=8 changed=27 | alarm +1/-1 detection -4/+2  HARM
  ramp_normal_probe-defectgt       avg=reject decision=reject test lost=+3 flips=9 changed=29 | alarm +2/-1 detection -4/+2  HARM
  ramp_normal_probe-defectpred     avg=accept decision=reject test lost=-5 flips=5 changed=18 | alarm +2/-0 detection -1/+2  HARM
  ramp_normal_probe-normal         avg=accept decision=reject test lost=-1 flips=2 changed=7 | alarm +1/-0 detection -1/+0  HARM
  ramp_xb_normal_probe-defectgt    avg=reject decision=reject test lost=+3 flips=9 changed=29 | alarm +2/-1 detection -4/+2  HARM
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=-5 flips=5 changed=18 | alarm +2/-0 detection -1/+2  HARM
  ramp_xb_normal_probe-normal      avg=accept decision=reject test lost=-1 flips=2 changed=7 | alarm +1/-0 detection -1/+0  HARM
  scope_normal_decoder_only        avg=accept decision=reject test lost=-3 flips=6 changed=16 | alarm +4/-0 detection -2/+0  HARM
  scope_normal_encoder_only        avg=accept decision=reject test lost=-3 flips=17 changed=44 | alarm +5/-1 detection -4/+7  HARM
## vmamba_cnn_seg gates
  int8_balanced                    avg=accept decision=reject test lost=-1 flips=4 changed=50 | alarm +0/-1 detection -3/+0  HARM
  int8_defect                      avg=accept decision=reject test lost=-1 flips=3 changed=49 | alarm +0/-1 detection -2/+0  HARM
  int8_natural                     avg=accept decision=reject test lost=-1 flips=1 changed=35 | alarm +0/-0 detection -1/+0  HARM
  int8_normal                      avg=accept decision=reject test lost=+0 flips=1 changed=32 | alarm +0/-0 detection -1/+0  HARM
  ramp_normal_probe-defectgt       avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-defectpred     avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-normal         avg=accept decision=reject test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectgt    avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-normal      avg=accept decision=reject test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  scope_normal_decoder_only        avg=accept decision=reject test lost=-1 flips=1 changed=17 | alarm +1/-0 detection -0/+0  HARM
  scope_normal_encoder_only        avg=accept decision=reject test lost=+1 flips=2 changed=31 | alarm +0/-1 detection -1/+0  HARM
  scope_normal_no_ss2d             avg=accept decision=reject test lost=-1 flips=1 changed=33 | alarm +0/-0 detection -1/+0  HARM
  scope_normal_ss2d_only           avg=accept decision=reject test lost=-1 flips=2 changed=4 | alarm +0/-0 detection -1/+1  HARM
