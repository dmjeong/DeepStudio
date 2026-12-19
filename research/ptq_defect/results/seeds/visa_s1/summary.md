| Model | Variant | Recall | False defects | Image AP | Defect IoU | Pixel agreement | Flips | Comp. +/- | 4-thread ms | 1-thread ms |
|---|---|---|---|---|---|---|---|---|---|---|
| U-Net MobileNetV2 | fp32 | 460/1112 (0.414) | 66 | 0.9485 | 0.5708 | — | — | — | — | — |
| U-Net MobileNetV2 | int8_balanced | 465/1112 (0.418) | 70 | 0.9474 | 0.5730 | 0.99970 | 20 | +27 / −22 | — | — |
| U-Net MobileNetV2 | int8_defect | 461/1112 (0.415) | 77 | 0.9473 | 0.5768 | 0.99972 | 22 | +32 / −18 | — | — |
| U-Net MobileNetV2 | int8_natural | 466/1112 (0.419) | 67 | 0.9483 | 0.5706 | 0.99971 | 16 | +29 / −18 | — | — |
| U-Net MobileNetV2 | int8_normal | 464/1112 (0.417) | 77 | 0.9476 | 0.5669 | 0.99968 | 19 | +34 / −17 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-defectgt | 460/1112 (0.414) | 66 | 0.9484 | 0.5708 | 0.99999 | 0 | +1 / −0 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-defectpred | 463/1112 (0.416) | 65 | 0.9480 | 0.5718 | 0.99995 | 0 | +2 / −3 | — | — |
| U-Net MobileNetV2 | ramp_normal_probe-normal | 460/1112 (0.414) | 66 | 0.9484 | 0.5708 | 0.99999 | 0 | +1 / −0 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectgt | 458/1112 (0.412) | 65 | 0.9469 | 0.5679 | 0.99988 | 6 | +10 / −15 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectpred | 456/1112 (0.410) | 67 | 0.9487 | 0.5685 | 0.99996 | 0 | +1 / −2 | — | — |
| U-Net MobileNetV2 | ramp_xb_normal_probe-normal | 458/1112 (0.412) | 65 | 0.9469 | 0.5679 | 0.99988 | 6 | +10 / −15 | — | — |
| U-Net MobileNetV2 | scope_normal_decoder_only | 460/1112 (0.414) | 63 | 0.9485 | 0.5691 | 0.99993 | 3 | +2 / −5 | — | — |
| U-Net MobileNetV2 | scope_normal_encoder_only | 456/1112 (0.410) | 105 | 0.9329 | 0.5696 | 0.99942 | 45 | +87 / −39 | — | — |
| U-Net ResNet18 | fp32 | 367/1112 (0.330) | 100 | 0.9172 | 0.5988 | — | — | — | — | — |
| U-Net ResNet18 | int8_balanced | 360/1112 (0.324) | 99 | 0.9162 | 0.6077 | 0.99979 | 12 | +7 / −19 | — | — |
| U-Net ResNet18 | int8_defect | 370/1112 (0.333) | 92 | 0.9165 | 0.5997 | 0.99988 | 12 | +8 / −18 | — | — |
| U-Net ResNet18 | int8_natural | 362/1112 (0.326) | 93 | 0.9171 | 0.6068 | 0.99975 | 11 | +7 / −23 | — | — |
| U-Net ResNet18 | int8_normal | 368/1112 (0.331) | 100 | 0.9166 | 0.6035 | 0.99968 | 9 | +10 / −13 | — | — |
| U-Net ResNet18 | ramp_normal_probe-defectgt | 364/1112 (0.327) | 92 | 0.9162 | 0.6059 | 0.99981 | 9 | +5 / −18 | — | — |
| U-Net ResNet18 | ramp_normal_probe-defectpred | 366/1112 (0.329) | 93 | 0.9168 | 0.6000 | 0.99989 | 8 | +3 / −13 | — | — |
| U-Net ResNet18 | ramp_normal_probe-normal | 364/1112 (0.327) | 92 | 0.9162 | 0.6059 | 0.99981 | 9 | +5 / −18 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-defectgt | 364/1112 (0.327) | 92 | 0.9162 | 0.6059 | 0.99981 | 9 | +5 / −18 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-defectpred | 368/1112 (0.331) | 98 | 0.9174 | 0.6012 | 0.99992 | 2 | +3 / −4 | — | — |
| U-Net ResNet18 | ramp_xb_normal_probe-normal | 367/1112 (0.330) | 100 | 0.9171 | 0.5981 | 0.99997 | 0 | +0 / −2 | — | — |
| U-Net ResNet18 | scope_normal_decoder_only | 367/1112 (0.330) | 99 | 0.9168 | 0.6013 | 0.99982 | 2 | +1 / −11 | — | — |
| U-Net ResNet18 | scope_normal_encoder_only | 359/1112 (0.323) | 103 | 0.9131 | 0.6036 | 0.99975 | 14 | +13 / −23 | — | — |
| CNN + VSS | fp32 | 232/1112 (0.209) | 635 | 0.6549 | 0.3476 | — | — | — | — | — |
| CNN + VSS | int8_balanced | 237/1112 (0.213) | 653 | 0.6563 | 0.3495 | 0.99978 | 13 | +51 / −20 | — | — |
| CNN + VSS | int8_defect | 232/1112 (0.209) | 633 | 0.6560 | 0.3464 | 0.99973 | 7 | +45 / −28 | — | — |
| CNN + VSS | int8_natural | 231/1112 (0.208) | 620 | 0.6538 | 0.3458 | 0.99981 | 5 | +22 / −32 | — | — |
| CNN + VSS | int8_normal | 230/1112 (0.207) | 619 | 0.6557 | 0.3438 | 0.99971 | 5 | +15 / −45 | — | — |
| CNN + VSS | ramp_normal_probe-defectgt | 232/1112 (0.209) | 632 | 0.6540 | 0.3463 | 0.99992 | 3 | +0 / −17 | — | — |
| CNN + VSS | ramp_normal_probe-defectpred | 232/1112 (0.209) | 632 | 0.6540 | 0.3463 | 0.99992 | 3 | +0 / −17 | — | — |
| CNN + VSS | ramp_normal_probe-normal | 232/1112 (0.209) | 635 | 0.6550 | 0.3476 | 1.00000 | 0 | +0 / −0 | — | — |
| CNN + VSS | ramp_xb_normal_probe-defectgt | 232/1112 (0.209) | 632 | 0.6540 | 0.3463 | 0.99992 | 3 | +0 / −17 | — | — |
| CNN + VSS | ramp_xb_normal_probe-defectpred | 232/1112 (0.209) | 632 | 0.6540 | 0.3463 | 0.99992 | 3 | +0 / −17 | — | — |
| CNN + VSS | ramp_xb_normal_probe-normal | 232/1112 (0.209) | 635 | 0.6550 | 0.3476 | 1.00000 | 0 | +0 / −0 | — | — |
| CNN + VSS | scope_normal_decoder_only | 233/1112 (0.210) | 642 | 0.6553 | 0.3444 | 0.99983 | 3 | +20 / −18 | — | — |
| CNN + VSS | scope_normal_encoder_only | 229/1112 (0.206) | 630 | 0.6547 | 0.3467 | 0.99979 | 4 | +12 / −40 | — | — |
| CNN + VSS | scope_normal_no_ss2d | 230/1112 (0.207) | 623 | 0.6553 | 0.3440 | 0.99971 | 6 | +19 / −44 | — | — |
| CNN + VSS | scope_normal_ss2d_only | 233/1112 (0.210) | 633 | 0.6540 | 0.3474 | 0.99996 | 0 | +5 / −2 | — | — |

## unet_mobilenetv2 gates
  int8_balanced                    avg=accept decision=reject test lost=-5 flips=20 changed=49 | alarm +1/-4 detection -9/+6  HARM
  int8_defect                      avg=accept decision=reject test lost=-1 flips=22 changed=50 | alarm +5/-4 detection -6/+7  HARM
  int8_natural                     avg=accept decision=reject test lost=-6 flips=16 changed=47 | alarm +0/-4 detection -7/+5  HARM
  int8_normal                      avg=accept decision=reject test lost=-4 flips=19 changed=51 | alarm +3/-3 detection -7/+6  HARM
  ramp_normal_probe-defectgt       avg=accept decision=reject test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-defectpred     avg=accept decision=reject test lost=-3 flips=0 changed=5 | alarm +0/-0 detection -0/+0
  ramp_normal_probe-normal         avg=accept decision=reject test lost=+0 flips=0 changed=1 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=+2 flips=6 changed=25 | alarm +1/-2 detection -3/+0  HARM
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=+4 flips=0 changed=3 | alarm +0/-0 detection -0/+0  HARM
  ramp_xb_normal_probe-normal      avg=accept decision=reject test lost=+2 flips=6 changed=25 | alarm +1/-2 detection -3/+0  HARM
  scope_normal_decoder_only        avg=accept decision=reject test lost=+0 flips=3 changed=7 | alarm +0/-1 detection -2/+0  HARM
  scope_normal_encoder_only        avg=reject decision=reject test lost=+4 flips=45 changed=126 | alarm +15/-1 detection -13/+16  HARM
## unet_resnet18 gates
  int8_balanced                    avg=accept decision=reject test lost=+7 flips=12 changed=26 | alarm +0/-2 detection -9/+1  HARM
  int8_defect                      avg=accept decision=reject test lost=-3 flips=12 changed=26 | alarm +1/-2 detection -6/+3  HARM
  int8_natural                     avg=accept decision=reject test lost=+5 flips=11 changed=30 | alarm +1/-2 detection -8/+0  HARM
  int8_normal                      avg=accept decision=reject test lost=-1 flips=9 changed=23 | alarm +1/-1 detection -5/+2  HARM
  ramp_normal_probe-defectgt       avg=accept decision=reject test lost=+3 flips=9 changed=23 | alarm +0/-1 detection -6/+2  HARM
  ramp_normal_probe-defectpred     avg=accept decision=reject test lost=+1 flips=8 changed=16 | alarm +0/-1 detection -5/+2  HARM
  ramp_normal_probe-normal         avg=accept decision=reject test lost=+3 flips=9 changed=23 | alarm +0/-1 detection -6/+2  HARM
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=+3 flips=9 changed=23 | alarm +0/-1 detection -6/+2  HARM
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=-1 flips=2 changed=7 | alarm +0/-0 detection -1/+1  HARM
  ramp_xb_normal_probe-normal      avg=accept decision=accept test lost=+0 flips=0 changed=2 | alarm +0/-0 detection -0/+0
  scope_normal_decoder_only        avg=accept decision=reject test lost=+0 flips=2 changed=12 | alarm +0/-1 detection -1/+0  HARM
  scope_normal_encoder_only        avg=accept decision=reject test lost=+8 flips=14 changed=36 | alarm +4/-2 detection -7/+1  HARM
## vmamba_cnn_seg gates
  int8_balanced                    avg=accept decision=reject test lost=-5 flips=13 changed=71 | alarm +5/-2 detection -0/+6  HARM
  int8_defect                      avg=accept decision=reject test lost=+0 flips=7 changed=73 | alarm +2/-1 detection -1/+3  HARM
  int8_natural                     avg=accept decision=reject test lost=+1 flips=5 changed=54 | alarm +2/-0 detection -1/+2  HARM
  int8_normal                      avg=accept decision=reject test lost=+2 flips=5 changed=60 | alarm +0/-2 detection -0/+3  HARM
  ramp_normal_probe-defectgt       avg=accept decision=reject test lost=+0 flips=3 changed=17 | alarm +0/-2 detection -1/+0  HARM
  ramp_normal_probe-defectpred     avg=accept decision=reject test lost=+0 flips=3 changed=17 | alarm +0/-2 detection -1/+0  HARM
  ramp_normal_probe-normal         avg=accept decision=reject test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=+0 flips=3 changed=17 | alarm +0/-2 detection -1/+0  HARM
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=+0 flips=3 changed=17 | alarm +0/-2 detection -1/+0  HARM
  ramp_xb_normal_probe-normal      avg=accept decision=reject test lost=+0 flips=0 changed=0 | alarm +0/-0 detection -0/+0
  scope_normal_decoder_only        avg=accept decision=reject test lost=-1 flips=3 changed=38 | alarm +1/-1 detection -0/+1  HARM
  scope_normal_encoder_only        avg=accept decision=reject test lost=+3 flips=4 changed=52 | alarm +0/-2 detection -1/+1  HARM
  scope_normal_no_ss2d             avg=accept decision=reject test lost=+2 flips=6 changed=63 | alarm +1/-2 detection -1/+2  HARM
  scope_normal_ss2d_only           avg=accept decision=reject test lost=-1 flips=0 changed=7 | alarm +0/-0 detection -0/+0
