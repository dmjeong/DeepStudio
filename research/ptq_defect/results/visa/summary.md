| Model | Variant | Recall | False defects | Image AP | Defect IoU | Pixel agreement | Flips | Comp. +/- | 4-thread ms | 1-thread ms |
|---|---|---|---|---|---|---|---|---|---|---|
| U-Net MobileNetV2 | fp32 | 375/1112 (0.337) | 107 | 0.8788 | 0.5281 | — | — | — | 6.4 | 19.0 |
| U-Net MobileNetV2 | int8_balanced | 386/1112 (0.347) | 117 | 0.8733 | 0.5334 | 0.99965 | 15 | +40 / −26 | 4.4 | 10.9 |
| U-Net MobileNetV2 | int8_defect | 376/1112 (0.338) | 107 | 0.8745 | 0.5331 | 0.99968 | 18 | +36 / −36 | 4.8 | 10.9 |
| U-Net MobileNetV2 | int8_natural | 375/1112 (0.337) | 96 | 0.8775 | 0.5309 | 0.99972 | 14 | +29 / −37 | 4.6 | 10.6 |
| U-Net MobileNetV2 | int8_normal | 375/1112 (0.337) | 111 | 0.8750 | 0.5354 | 0.99965 | 15 | +36 / −30 | 4.4 | 10.5 |
| U-Net MobileNetV2 | ramp_normal_probe-defectgt | 374/1112 (0.336) | 109 | 0.8786 | 0.5271 | 0.99996 | 1 | +2 / −3 | 7.0 | 19.1 |
| U-Net MobileNetV2 | ramp_normal_probe-defectpred | 374/1112 (0.336) | 109 | 0.8786 | 0.5271 | 0.99996 | 1 | +2 / −3 | 6.7 | 19.2 |
| U-Net MobileNetV2 | ramp_normal_probe-normal | 374/1112 (0.336) | 109 | 0.8786 | 0.5271 | 0.99996 | 1 | +2 / −3 | 6.5 | 18.9 |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectgt | 379/1112 (0.341) | 109 | 0.8808 | 0.5299 | 0.99989 | 1 | +8 / −10 | 5.9 | 16.8 |
| U-Net MobileNetV2 | ramp_xb_normal_probe-defectpred | 375/1112 (0.337) | 103 | 0.8795 | 0.5292 | 0.99994 | 4 | +2 / −7 | 6.2 | 18.7 |
| U-Net MobileNetV2 | ramp_xb_normal_probe-normal | 375/1112 (0.337) | 108 | 0.8787 | 0.5279 | 0.99998 | 0 | +1 / −1 | 6.3 | 19.3 |
| U-Net MobileNetV2 | scope_normal_decoder_only | 375/1112 (0.337) | 107 | 0.8788 | 0.5281 | 0.99997 | 1 | +2 / −1 | 8.1 | 20.1 |
| U-Net MobileNetV2 | scope_normal_encoder_only | 377/1112 (0.339) | 162 | 0.8616 | 0.5337 | 0.99935 | 46 | +104 / −45 | 10.3 | 20.8 |
| U-Net ResNet18 | fp32 | 387/1112 (0.348) | 73 | 0.9345 | 0.5567 | — | — | — | 36.0 | 136.3 |
| U-Net ResNet18 | int8_balanced | 397/1112 (0.357) | 80 | 0.9360 | 0.5630 | 0.99986 | 10 | +21 / −6 | 15.4 | 50.5 |
| U-Net ResNet18 | int8_defect | 399/1112 (0.359) | 69 | 0.9359 | 0.5661 | 0.99987 | 12 | +20 / −12 | 14.8 | 50.9 |
| U-Net ResNet18 | int8_natural | 393/1112 (0.353) | 74 | 0.9357 | 0.5652 | 0.99987 | 11 | +17 / −8 | 15.4 | 51.2 |
| U-Net ResNet18 | int8_normal | 394/1112 (0.354) | 78 | 0.9358 | 0.5607 | 0.99965 | 10 | +17 / −7 | 14.9 | 49.5 |
| U-Net ResNet18 | ramp_normal_probe-defectgt | 394/1112 (0.354) | 74 | 0.9348 | 0.5608 | 0.99993 | 4 | +13 / −1 | 33.5 | 116.1 |
| U-Net ResNet18 | ramp_normal_probe-defectpred | 389/1112 (0.350) | 74 | 0.9342 | 0.5572 | 0.99996 | 2 | +5 / −1 | 32.3 | 119.2 |
| U-Net ResNet18 | ramp_normal_probe-normal | 387/1112 (0.348) | 75 | 0.9346 | 0.5564 | 0.99998 | 0 | +2 / −1 | 33.2 | 125.4 |
| U-Net ResNet18 | ramp_xb_normal_probe-defectgt | 395/1112 (0.355) | 75 | 0.9357 | 0.5604 | 0.99990 | 9 | +16 / −9 | 27.7 | 103.6 |
| U-Net ResNet18 | ramp_xb_normal_probe-defectpred | 394/1112 (0.354) | 74 | 0.9348 | 0.5608 | 0.99993 | 4 | +13 / −1 | 30.8 | 115.8 |
| U-Net ResNet18 | ramp_xb_normal_probe-normal | 386/1112 (0.347) | 77 | 0.9344 | 0.5578 | 0.99996 | 0 | +2 / −0 | 32.4 | 127.2 |
| U-Net ResNet18 | scope_normal_decoder_only | 383/1112 (0.344) | 75 | 0.9344 | 0.5499 | 0.99976 | 1 | +0 / −7 | 24.9 | 94.6 |
| U-Net ResNet18 | scope_normal_encoder_only | 400/1112 (0.360) | 83 | 0.9353 | 0.5672 | 0.99982 | 15 | +26 / −13 | 30.3 | 111.7 |
| CNN + VSS | fp32 | 295/1112 (0.265) | 867 | 0.6405 | 0.2292 | — | — | — | 24.1 | 58.7 |
| CNN + VSS | int8_balanced | 294/1112 (0.264) | 845 | 0.6424 | 0.2301 | 0.99966 | 14 | +36 / −65 | 22.7 | 46.0 |
| CNN + VSS | int8_defect | 291/1112 (0.262) | 851 | 0.6401 | 0.2296 | 0.99962 | 16 | +39 / −70 | 24.0 | 47.3 |
| CNN + VSS | int8_natural | 294/1112 (0.264) | 846 | 0.6432 | 0.2305 | 0.99963 | 19 | +36 / −67 | 23.6 | 42.0 |
| CNN + VSS | int8_normal | 296/1112 (0.266) | 861 | 0.6452 | 0.2300 | 0.99963 | 22 | +37 / −52 | 24.0 | 42.1 |
| CNN + VSS | ramp_normal_probe-defectgt | 295/1112 (0.265) | 868 | 0.6405 | 0.2292 | 0.99999 | 1 | +3 / −2 | 28.9 | 55.3 |
| CNN + VSS | ramp_normal_probe-defectpred | 295/1112 (0.265) | 868 | 0.6405 | 0.2292 | 0.99999 | 1 | +3 / −2 | 27.6 | 56.1 |
| CNN + VSS | ramp_normal_probe-normal | 294/1112 (0.264) | 866 | 0.6405 | 0.2293 | 0.99993 | 5 | +7 / −10 | 26.6 | 54.9 |
| CNN + VSS | ramp_xb_normal_probe-defectgt | 295/1112 (0.265) | 868 | 0.6405 | 0.2292 | 0.99999 | 1 | +3 / −2 | 26.1 | 54.4 |
| CNN + VSS | ramp_xb_normal_probe-defectpred | 295/1112 (0.265) | 868 | 0.6405 | 0.2292 | 0.99999 | 1 | +3 / −2 | 26.9 | 55.2 |
| CNN + VSS | ramp_xb_normal_probe-normal | 295/1112 (0.265) | 868 | 0.6405 | 0.2292 | 0.99999 | 1 | +3 / −2 | 29.6 | 54.2 |
| CNN + VSS | scope_normal_decoder_only | 295/1112 (0.265) | 874 | 0.6478 | 0.2293 | 0.99976 | 11 | +34 / −23 | 24.4 | 42.7 |
| CNN + VSS | scope_normal_encoder_only | 295/1112 (0.265) | 861 | 0.6361 | 0.2305 | 0.99971 | 19 | +28 / −47 | 27.8 | 59.7 |
| CNN + VSS | scope_normal_no_ss2d | 297/1112 (0.267) | 869 | 0.6457 | 0.2302 | 0.99964 | 18 | +45 / −44 | 23.7 | 40.8 |
| CNN + VSS | scope_normal_ss2d_only | 296/1112 (0.266) | 859 | 0.6406 | 0.2291 | 0.99993 | 4 | +12 / −18 | 28.9 | 57.8 |

## unet_mobilenetv2 gates
  int8_balanced                    avg=accept decision=reject test lost=-11 flips=15 changed=66 | alarm +4/-3 detection -3/+5  HARM
  int8_defect                      avg=accept decision=reject test lost=-1 flips=18 changed=72 | alarm +5/-6 detection -5/+2  HARM
  int8_natural                     avg=accept decision=reject test lost=+0 flips=14 changed=66 | alarm +2/-5 detection -5/+2  HARM
  int8_normal                      avg=accept decision=reject test lost=+0 flips=15 changed=66 | alarm +5/-4 detection -4/+2  HARM
  ramp_normal_probe-defectgt       avg=accept decision=accept test lost=+1 flips=1 changed=5 | alarm +1/-0 detection -0/+0  HARM
  ramp_normal_probe-defectpred     avg=accept decision=accept test lost=+1 flips=1 changed=5 | alarm +1/-0 detection -0/+0  HARM
  ramp_normal_probe-normal         avg=accept decision=accept test lost=+1 flips=1 changed=5 | alarm +1/-0 detection -0/+0  HARM
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=-4 flips=1 changed=18 | alarm +0/-0 detection -0/+1
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=+0 flips=4 changed=9 | alarm +1/-1 detection -2/+0  HARM
  ramp_xb_normal_probe-normal      avg=accept decision=reject test lost=+0 flips=0 changed=2 | alarm +0/-0 detection -0/+0
  scope_normal_decoder_only        avg=accept decision=accept test lost=+0 flips=1 changed=3 | alarm +0/-0 detection -0/+1
  scope_normal_encoder_only        avg=reject decision=reject test lost=-2 flips=46 changed=149 | alarm +20/-6 detection -9/+11  HARM
## unet_resnet18 gates
  int8_balanced                    avg=accept decision=reject test lost=-10 flips=10 changed=27 | alarm +1/-0 detection -2/+7  HARM
  int8_defect                      avg=accept decision=reject test lost=-12 flips=12 changed=32 | alarm +0/-0 detection -3/+9  HARM
  int8_natural                     avg=accept decision=reject test lost=-6 flips=11 changed=25 | alarm +2/-0 detection -4/+5  HARM
  int8_normal                      avg=accept decision=reject test lost=-7 flips=10 changed=24 | alarm +3/-0 detection -1/+6  HARM
  ramp_normal_probe-defectgt       avg=accept decision=reject test lost=-7 flips=4 changed=14 | alarm +1/-0 detection -0/+3  HARM
  ramp_normal_probe-defectpred     avg=accept decision=reject test lost=-2 flips=2 changed=6 | alarm +1/-0 detection -1/+0  HARM
  ramp_normal_probe-normal         avg=accept decision=reject test lost=+0 flips=0 changed=3 | alarm +0/-0 detection -0/+0
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=-8 flips=9 changed=25 | alarm +0/-0 detection -3/+6  HARM
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=-7 flips=4 changed=14 | alarm +1/-0 detection -0/+3  HARM
  ramp_xb_normal_probe-normal      avg=accept decision=accept test lost=+1 flips=0 changed=2 | alarm +0/-0 detection -0/+0  HARM
  scope_normal_decoder_only        avg=accept decision=reject test lost=+4 flips=1 changed=7 | alarm +0/-0 detection -1/+0  HARM
  scope_normal_encoder_only        avg=accept decision=reject test lost=-13 flips=15 changed=39 | alarm +6/-1 detection -3/+5  HARM
## vmamba_cnn_seg gates
  int8_balanced                    avg=accept decision=reject test lost=+1 flips=14 changed=101 | alarm +2/-8 detection -4/+0  HARM
  int8_defect                      avg=accept decision=reject test lost=+4 flips=16 changed=109 | alarm +1/-9 detection -5/+1  HARM
  int8_natural                     avg=accept decision=reject test lost=+1 flips=19 changed=103 | alarm +3/-9 detection -5/+2  HARM
  int8_normal                      avg=accept decision=reject test lost=-1 flips=22 changed=89 | alarm +4/-11 detection -5/+2  HARM
  ramp_normal_probe-defectgt       avg=accept decision=reject test lost=+0 flips=1 changed=5 | alarm +0/-1 detection -0/+0
  ramp_normal_probe-defectpred     avg=accept decision=reject test lost=+0 flips=1 changed=5 | alarm +0/-1 detection -0/+0
  ramp_normal_probe-normal         avg=accept decision=reject test lost=+1 flips=5 changed=17 | alarm +0/-4 detection -1/+0  HARM
  ramp_xb_normal_probe-defectgt    avg=accept decision=reject test lost=+0 flips=1 changed=5 | alarm +0/-1 detection -0/+0
  ramp_xb_normal_probe-defectpred  avg=accept decision=reject test lost=+0 flips=1 changed=5 | alarm +0/-1 detection -0/+0
  ramp_xb_normal_probe-normal      avg=accept decision=reject test lost=+0 flips=1 changed=5 | alarm +0/-1 detection -0/+0
  scope_normal_decoder_only        avg=accept decision=reject test lost=+0 flips=11 changed=57 | alarm +2/-5 detection -1/+3  HARM
  scope_normal_encoder_only        avg=accept decision=reject test lost=+0 flips=19 changed=75 | alarm +4/-10 detection -3/+2  HARM
  scope_normal_no_ss2d             avg=accept decision=reject test lost=-2 flips=18 changed=89 | alarm +3/-9 detection -5/+1  HARM
  scope_normal_ss2d_only           avg=accept decision=reject test lost=-1 flips=4 changed=30 | alarm +0/-2 detection -1/+1  HARM
