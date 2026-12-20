| Model | Variant | Recall | False defects | Image AP | Defect IoU | Pixel agreement | Flips | Comp. +/- | 4-thread ms | 1-thread ms |
|---|---|---|---|---|---|---|---|---|---|---|
| U-Net MobileNetV2 | fp32 | 502/659 (0.762) | 27 | 0.9750 | 0.7188 | — | — | — | — | — |
| U-Net MobileNetV2 | int8_balanced | 507/659 (0.769) | 33 | 0.9712 | 0.7155 | 0.99882 | 18 | +26 / −16 | — | — |
| U-Net MobileNetV2 | int8_defect | 513/659 (0.778) | 45 | 0.9731 | 0.7187 | 0.99875 | 20 | +46 / −15 | — | — |
| U-Net MobileNetV2 | int8_natural | 515/659 (0.781) | 34 | 0.9732 | 0.7190 | 0.99882 | 17 | +28 / −13 | — | — |
| U-Net MobileNetV2 | int8_normal | 504/659 (0.765) | 36 | 0.9721 | 0.7217 | 0.99876 | 17 | +36 / −16 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-defectgt | 502/659 (0.762) | 28 | 0.9751 | 0.7188 | 0.99997 | 0 | +0 / −0 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-defectpred | 502/659 (0.762) | 27 | 0.9752 | 0.7187 | 0.99994 | 0 | +3 / −1 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-normal | 502/659 (0.762) | 27 | 0.9750 | 0.7188 | 0.99998 | 0 | +0 / −0 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectgt | 501/659 (0.760) | 25 | 0.9751 | 0.7189 | 0.99978 | 1 | +4 / −6 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectpred | 502/659 (0.762) | 28 | 0.9749 | 0.7188 | 0.99997 | 0 | +0 / −1 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-normal | 502/659 (0.762) | 27 | 0.9750 | 0.7188 | 0.99998 | 0 | +0 / −0 | — | — |
| U-Net MobileNetV2 | scope_normal_decoder_only | 502/659 (0.762) | 30 | 0.9752 | 0.7188 | 0.99990 | 1 | +6 / −0 | — | — |
| U-Net MobileNetV2 | scope_normal_encoder_only | 511/659 (0.775) | 61 | 0.9698 | 0.7112 | 0.99795 | 32 | +68 / −25 | — | — |
| U-Net ResNet18 | fp32 | 530/659 (0.804) | 47 | 0.9788 | 0.7014 | — | — | — | — | — |
| U-Net ResNet18 | int8_balanced | 526/659 (0.798) | 40 | 0.9787 | 0.7012 | 0.99951 | 6 | +7 / −24 | — | — |
| U-Net ResNet18 | int8_defect | 524/659 (0.795) | 41 | 0.9791 | 0.7011 | 0.99954 | 6 | +6 / −25 | — | — |
| U-Net ResNet18 | int8_natural | 520/659 (0.789) | 42 | 0.9793 | 0.7024 | 0.99952 | 11 | +5 / −22 | — | — |
| U-Net ResNet18 | int8_normal | 525/659 (0.797) | 46 | 0.9760 | 0.6917 | 0.99865 | 6 | +6 / −12 | — | — |
| U-Net ResNet18 | ramp_normal_probe-defectgt | 531/659 (0.806) | 50 | 0.9786 | 0.7015 | 0.99989 | 0 | +5 / −2 | — | — |
| U-Net ResNet18 | ramp_normal_probe-defectpred | 530/659 (0.804) | 47 | 0.9788 | 0.7015 | 0.99997 | 0 | +0 / −1 | — | — |
| U-Net ResNet18 | ramp_normal_probe-normal | 530/659 (0.804) | 46 | 0.9787 | 0.7014 | 0.99986 | 0 | +0 / −3 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-defectgt | 531/659 (0.806) | 47 | 0.9789 | 0.7016 | 0.99987 | 0 | +5 / −2 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-defectpred | 530/659 (0.804) | 47 | 0.9788 | 0.7015 | 0.99997 | 0 | +0 / −1 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-normal | 530/659 (0.804) | 46 | 0.9771 | 0.7015 | 0.99998 | 0 | +0 / −1 | — | — |
| U-Net ResNet18 | scope_normal_decoder_only | 530/659 (0.804) | 44 | 0.9768 | 0.6915 | 0.99890 | 0 | +3 / −2 | — | — |
| U-Net ResNet18 | scope_normal_encoder_only | 520/659 (0.789) | 49 | 0.9777 | 0.7003 | 0.99928 | 13 | +16 / −20 | — | — |
| CNN + VSS | fp32 | 389/659 (0.590) | 276 | 0.8409 | 0.5094 | — | — | — | — | — |
| CNN + VSS | int8_balanced | 390/659 (0.592) | 284 | 0.8416 | 0.5099 | 0.99941 | 24 | +44 / −36 | — | — |
| CNN + VSS | int8_defect | 389/659 (0.590) | 293 | 0.8420 | 0.5086 | 0.99947 | 27 | +45 / −32 | — | — |
| CNN + VSS | int8_natural | 391/659 (0.593) | 299 | 0.8380 | 0.5070 | 0.99948 | 24 | +45 / −25 | — | — |
| CNN + VSS | int8_normal | 387/659 (0.587) | 265 | 0.8365 | 0.5087 | 0.99935 | 20 | +29 / −45 | — | — |
| CNN + VSS | ramp_normal_probe-defectgt | 389/659 (0.590) | 272 | 0.8411 | 0.5093 | 0.99996 | 0 | +0 / −4 | — | — |
| CNN + VSS | ramp_normal_probe-defectpred | 389/659 (0.590) | 272 | 0.8411 | 0.5093 | 0.99996 | 0 | +0 / −4 | — | — |
| CNN + VSS | ramp_normal_probe-normal | 389/659 (0.590) | 272 | 0.8411 | 0.5093 | 0.99996 | 0 | +0 / −4 | — | — |
| CNN + VSS | ramp_xb_normal_probe-defectgt | 389/659 (0.590) | 275 | 0.8409 | 0.5095 | 0.99997 | 0 | +1 / −3 | — | — |
| CNN + VSS | ramp_xb_normal_probe-defectpred | 389/659 (0.590) | 275 | 0.8409 | 0.5095 | 0.99997 | 0 | +1 / −3 | — | — |
| CNN + VSS | ramp_xb_normal_probe-normal | 389/659 (0.590) | 272 | 0.8411 | 0.5093 | 0.99996 | 0 | +0 / −4 | — | — |
| CNN + VSS | scope_normal_decoder_only | 389/659 (0.590) | 266 | 0.8366 | 0.5093 | 0.99969 | 8 | +13 / −22 | — | — |
| CNN + VSS | scope_normal_encoder_only | 388/659 (0.589) | 262 | 0.8421 | 0.5085 | 0.99933 | 21 | +27 / −47 | — | — |
| CNN + VSS | scope_normal_no_ss2d | 387/659 (0.587) | 267 | 0.8362 | 0.5087 | 0.99938 | 19 | +23 / −41 | — | — |
| CNN + VSS | scope_normal_ss2d_only | 389/659 (0.590) | 282 | 0.8410 | 0.5094 | 0.99990 | 4 | +12 / −6 | — | — |

## unet_mobilenetv2 gates
  int8_balanced                    avg=reject decision=reject test lost=-5 flips=18 changed=42 | alarm +5/-1 detection -5/+7  HARM
  int8_defect                      avg=reject decision=reject test lost=-11 flips=20 changed=61 | alarm +7/-0 detection -3/+10  HARM
  int8_natural                     avg=reject decision=reject test lost=-13 flips=17 changed=41 | alarm +4/-0 detection -4/+9  HARM
  int8_normal                      avg=reject decision=reject test lost=-2 flips=17 changed=52 | alarm +3/-2 detection -6/+6  HARM
  ramp_normal_probe-defectgt       avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-defectpred     avg=accept decision=reject test lost=+0 flips=0 changed=4 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-normal         avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=+1 flips=1 changed=10 | alarm +0/-0 detection -1/+0  HARM
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-normal      avg=accept decision=accept test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  scope_normal_decoder_only        avg=accept decision=reject test lost=+0 flips=1 changed=6 | alarm +1/-0 detection -0/+0  HARM
  scope_normal_encoder_only        avg=reject decision=reject test lost=-9 flips=32 changed=93 | alarm +12/-1 detection -7/+12  HARM
## unet_resnet18 gates
  int8_balanced                    avg=accept decision=reject test lost=+4 flips=6 changed=31 | alarm +0/-2 detection -2/+2  HARM
  int8_defect                      avg=accept decision=reject test lost=+6 flips=6 changed=31 | alarm +0/-2 detection -2/+2  HARM
  int8_natural                     avg=accept decision=reject test lost=+10 flips=11 changed=27 | alarm +0/-4 detection -6/+1  HARM
  int8_normal                      avg=reject decision=reject test lost=+5 flips=6 changed=18 | alarm +0/-1 detection -3/+2  HARM
  ramp_normal_probe-defectgt       avg=accept decision=reject test lost=-1 flips=0 changed=7 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-defectpred     avg=accept decision=reject test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-normal         avg=accept decision=accept test lost=+0 flips=0 changed=3 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=-1 flips=0 changed=7 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-normal      avg=accept decision=reject test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  scope_normal_decoder_only        avg=reject decision=reject test lost=+0 flips=0 changed=5 | alarm +0/-0 detection -0/+0
  scope_normal_encoder_only        avg=accept decision=reject test lost=+10 flips=13 changed=36 | alarm +1/-2 detection -6/+4  HARM
## vmamba_cnn_seg gates
  int8_balanced                    avg=accept decision=reject test lost=-1 flips=24 changed=80 | alarm +11/-6 detection -2/+5  HARM
  int8_defect                      avg=accept decision=reject test lost=+0 flips=27 changed=77 | alarm +11/-9 detection -1/+6  HARM
  int8_natural                     avg=accept decision=reject test lost=-2 flips=24 changed=70 | alarm +12/-7 detection -1/+4  HARM
  int8_normal                      avg=accept decision=reject test lost=+2 flips=20 changed=74 | alarm +4/-11 detection -3/+2  HARM
  ramp_normal_probe-defectgt       avg=accept decision=accept test lost=+0 flips=0 changed=4 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-defectpred     avg=accept decision=accept test lost=+0 flips=0 changed=4 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-normal         avg=accept decision=accept test lost=+0 flips=0 changed=4 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectgt    avg=accept decision=accept test lost=+0 flips=0 changed=4 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectpred  avg=accept decision=accept test lost=+0 flips=0 changed=4 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-normal      avg=accept decision=accept test lost=+0 flips=0 changed=4 | alarm +0/-0 detection -0/+0
  scope_normal_decoder_only        avg=accept decision=reject test lost=+0 flips=8 changed=35 | alarm +0/-7 detection -1/+0  HARM
  scope_normal_encoder_only        avg=accept decision=reject test lost=+1 flips=21 changed=74 | alarm +4/-11 detection -4/+2  HARM
  scope_normal_no_ss2d             avg=accept decision=reject test lost=+2 flips=19 changed=64 | alarm +3/-12 detection -2/+2  HARM
  scope_normal_ss2d_only           avg=accept decision=reject test lost=+0 flips=4 changed=18 | alarm +3/-1 detection -0/+0  HARM
