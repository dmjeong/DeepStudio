# 39.18 · WPF 모델 실행 검증

macOS arm64 CPU에서 데스크톱 카탈로그의 **44개 모델 모두**를 WPF 요청과 실제 Python 작업 프로세스로 실행했습니다. 각 모델에서 등록된 모델 ID로 학습 또는 이상검출 메모리 뱅크를 구성하고, 저장한 Best 체크포인트를 읽어 시험 이미지 2장을 검사했습니다. 이어 FP32 ONNX로 내보내고, 생성된 배포 JSON과 그래프를 ONNX Runtime에서 다시 열어 두 이미지를 검사했습니다.

- 환경은 macOS 26.5 arm64, Python 3.11, PyTorch 2.14.0, Torchvision 0.29.0, ONNX 1.22.0, ONNX Runtime 1.29.0, LibreYOLO 1.5.0입니다.
- 합성 데이터만 사용했습니다. 신경망 학습은 CPU 1에폭과 배치 2를 사용했습니다. 무거운 DINOv2-L과 SigLIP2는 백본을 고정했습니다. PatchCore와 Dinomaly는 실제 가중치와 정상 표본으로 뱅크를 구성했습니다. SAM2.1 네 모델은 공식 가중치 위에 프롬프트·마스크 디코더를 미세 조정했습니다.
- DINOv3는 초기화 상태에서 학습했습니다. 사전학습 모드는 사용자가 라이선스에 맞게 확보한 가중치를 등록해야 합니다.
- ResNet18, U-Net ResNet18, DINOv2-S 분류·분할 및 기존 분할 모델은 공식 가중치를 사용한 전이학습 경로에서 내보내기와 재추론을 추가로 통과했습니다.
- 이 검증은 작은 입력에서 학습·저장·로드·배포가 이어지는지 확인합니다. 검사 데이터의 정확도, 현장 카메라 지연, CUDA, FP16·INT8 전체 조합은 별도 검증 항목입니다.
- 검증에서 발견한 SAM2 배포 오류는 단일 프롬프트 마스크의 클래스 수를 WPF 배경·결함 라벨 수로 읽은 것이 원인이었습니다. 기존 배포 파일도 열 수 있게 표시와 결함 분석을 수정한 뒤, 네 변형을 전부 처음부터 다시 실행했습니다.

| 태스크 | 모델 | 입력 | 학습 | 체크포인트 검사 | ONNX export | ONNX 검사 |
|---|---|---:|---|---|---|---|
| anomaly | `dinomaly_vits14` | 112×112 | 통과 | 통과 | 통과 | 통과 |
| anomaly | `patchcore_resnet18` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| anomaly | `patchcore_wide_resnet50_2` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| classify | `convnext_v1_tiny` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| classify | `dinov2_vitb14_cls` | 112×112 | 통과 | 통과 | 통과 | 통과 |
| classify | `dinov2_vitl14_cls` | 112×112 | 통과 | 통과 | 통과 | 통과 |
| classify | `dinov2_vits14_cls` | 112×112 | 통과 | 통과 | 통과 | 통과 |
| classify | `efficientnet_b0` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| classify | `efficientnet_b1` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| classify | `libreyolo_classify_mobilenetv4_medium` | 224×224 | 통과 | 통과 | 통과 | 통과 |
| classify | `libreyolo_classify_mobilenetv4_small` | 224×224 | 통과 | 통과 | 통과 | 통과 |
| classify | `resnet18` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| classify | `resnet50` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| classify | `siglip2_so400m_cls` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| detect | `libreyolo_detect_9t` | 640×640 | 통과 | 통과 | 통과 | 통과 |
| detect | `libreyolo_detect_dfine_nano` | 640×640 | 통과 | 통과 | 통과 | 통과 |
| detect | `re_detr_v4_large` | 640×640 | 통과 | 통과 | 통과 | 통과 |
| detect | `re_detr_v4_medium` | 640×640 | 통과 | 통과 | 통과 | 통과 |
| detect | `re_detr_v4_small` | 640×640 | 통과 | 통과 | 통과 | 통과 |
| segment | `bisenetv2` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| segment | `cracksegnet` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| segment | `deeplabv3plus_resnet34` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| segment | `dinov2_vitb14_reg_seg` | 112×112 | 통과 | 통과 | 통과 | 통과 |
| segment | `dinov2_vitb14_seg` | 112×112 | 통과 | 통과 | 통과 | 통과 |
| segment | `dinov2_vits14` | 112×112 | 통과 | 통과 | 통과 | 통과 |
| segment | `dinov2_vits14_seg` | 112×112 | 통과 | 통과 | 통과 | 통과 |
| segment | `dinov3_vitb16_seg` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| segment | `efficientvit_b0_seg` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| segment | `efficientvit_b1_seg` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| segment | `eomt_dinov2_small` | 112×112 | 통과 | 통과 | 통과 | 통과 |
| segment | `mask2former_swin_small` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| segment | `sam2_hiera_base_plus` | 128×128 | 통과 | 통과 | 통과 | 통과 |
| segment | `sam2_hiera_large` | 128×128 | 통과 | 통과 | 통과 | 통과 |
| segment | `sam2_hiera_small` | 128×128 | 통과 | 통과 | 통과 | 통과 |
| segment | `sam2_hiera_tiny` | 128×128 | 통과 | 통과 | 통과 | 통과 |
| segment | `sctnet_s` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| segment | `segformer_b2` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| segment | `stdc1` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| segment | `unet_efficientnet_b1` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| segment | `unet_lite` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| segment | `unet_mobilenetv2` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| segment | `unet_mobilenetv4_small` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| segment | `unet_resnet18` | 64×64 | 통과 | 통과 | 통과 | 통과 |
| segment | `unet_shufflenetv2` | 64×64 | 통과 | 통과 | 통과 | 통과 |

입력은 검증 때 설정한 모델의 기본 전처리 크기입니다. 일부 내보내기 엔진은 모델 규격에 맞게 패딩합니다. 입력 원본은 최대 128×128입니다.

## 재현

공식 SAM2.1·PatchCore·Dinomaly 필수 가중치는 검증용 폴더에 준비할 수 있습니다. Windows 워크플로는 모델 그룹별로 필요한 파일만 내려받습니다. 완료 뒤 모델·체크포인트·시험 이미지를 삭제하고 결과 JSON을 보관합니다. [Windows 모델 검증 워크플로](../.github/workflows/wpf-model-matrix.yml)

개발 환경에서 특정 모델을 다시 검증하려면 저장소 루트에서 실행합니다.

```bat
python tools/verify_wpf_models.py --model unet_lite --model efficientnet_b0 --report model-acceptance.json
```

모델 수준 검증과 별도로 Windows WPF 실행, 암호화 분할 모델, C++/C# 로드, 설치 직후 오프라인 동작을 확인하는 테스트가 있습니다. [WPF Windows 실행](../.github/workflows/wpf.yml) · [설치판 검사](../.github/workflows/wpf-installer.yml)
