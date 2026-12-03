# 34.60 · DINOv2 ViT-B/14 + Registers 분할

1. 업데이트 후 `gui\update_segmentation_models.bat`을 실행합니다. 처음 설치하는 PC에서는 `gui\build.bat`이 공식 Registers 백본(약 346 MB)을 받습니다.
   이 모델의 가중치만 받으려면 저장소 루트에서 `python python\prepare_builtin_assets.py --only dinov2_vitb14_reg --strict`를 실행합니다.
2. 데스크톱 분할 프로젝트의 학습 화면에서 **DINOv2 ViT-B/14 + Registers**와 **선택 모델의 사전학습 가중치로 시작**을 선택합니다. 기존 이미지와 클래스 마스크로 새 학습을 시작합니다. 일반 Base로 학습한 체크포인트는 **DINOv2 ViT-B/14**에서 계속 사용합니다.
3. 기본 입력은 448×448이고 흑백과 RGB를 지원합니다. 패치 학습과 교사·학생 증류 설정은 기존 Base와 같습니다. 학습한 체크포인트를 ONNX로 내보낸 뒤 JSON과 ONNX를 함께 배포합니다. C++에서는 기존 `Deepstudio::seg` 로더에 새 JSON 경로를 넘깁니다. [C++ 적용 예](../example/cpp/dinov2_openvino/README.ko.md)

448×448에서 32×32개의 이미지 패치와 CLS 토큰, register 토큰 4개가 attention에 들어갑니다. 분할 디코더는 각 층의 32×32 패치 특징만 받아 입력 크기의 마스크를 만듭니다. [Meta 공식 백본](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8)

공식 가중치로 448×448, 98×140, 518×518 RGB 입력에서 분할에 사용하는 네 층을 대조했습니다. 세 입력 모두 Meta 구현과 특징값이 일치했습니다. 합성 흑백 검사 영상 한 장(448×448)에서 FP32 ONNX와 C++ OpenVINO CPU 마스크가 PyTorch 판정과 200,704픽셀 모두 일치했습니다. 실제 크랙의 검출 성능은 현장 시험 마스크로 평가해야 합니다.
