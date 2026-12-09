# Deep Vision Studio 구조

## 실행 계층

Qt 데스크톱과 React 웹은 같은 프로젝트 및 학습/추론 계약을 사용합니다.
GUI는 화면·입력·상태 표시를 담당하고, webapp 작업 프로세스가 모델을 로드하여
학습·추론·내보내기를 실행합니다. Qt 없는 CLI도 공통 계산 엔진을 사용합니다. 계산 엔진의 데이터셋, 학습, 모델, 생성, VLM, 내보내기, 추론 폴더와 실행 명령은 [Python 구조 안내](../python/README.md)에서 찾을 수 있습니다.

## 태스크별 모델

| 태스크 | 기본 모델 예시 | 출력 |
|---|---|---|
| 분류 | EfficientNet, ResNet, ConvNeXt, LibreYOLO | 클래스 점수 |
| 시맨틱 분할 | U-Net, DeepLab, DINOv2, Mask2Former | 픽셀별 클래스 점수 |
| 프롬프트 분할 | SAM2 | 프롬프트에 대응하는 마스크 |
| 박스 탐지 | Re-DETR v4, LibreYOLO | 객체 박스·클래스 점수 |
| 재구성 이상 탐지 | CustomCSP | 복원 이미지 |
| 특징 기반 이상 탐지 | PatchCore, Dinomaly | 이상 점수와 위치 맵 |

모델 ID, 입력 채널, 학습 방식과 제공 범위는 [카탈로그](../gui/core/model_registry.py)와 [학습 옵션](../gui/core/training_modes.py)에서 확인합니다. 앱에 추가할 모델과 사용자가 설치하는 Docker 팩은 [신규 모델 추가 안내](ADDING_A_MODEL.ko.md)를 따릅니다.

회전 박스는 편집·데이터 검증만 지원하며 실행 엔진은 제공하지 않습니다.
학습 모드의 단일 정의는 gui/core/training_modes.py입니다. 미지원 모드는 새 엔진으로
임의 전환하지 않고 거부합니다.

## 저장과 배포

프로젝트 JSON 확장자는 .dvproj입니다. 모델 state_dict와 전처리 메타데이터를 함께
저장합니다. 기존 체크포인트의 모델/채널/정규화/입력 크기 계약을 추측하여 변경하지 않습니다.

CPU EfficientNet의 auto 경로는 ONNX 수치 검증 후 실행합니다. 준비 실패 시 PyTorch로
복구하며 결과에 실제 엔진과 원래 실패 사유를 보존합니다. 사용자 모델/이미지 전송은
이 경로에 포함되지 않습니다.

C++17 SDK는 `VisionInference`, SAM2 프롬프트 API, 분류용 `ClassificationWorker`를 제공합니다. C#은 `VisionSession`으로 같은 네이티브 런타임을 호출합니다. DINOv2 분할의 전용 C++ 예제는 OpenVINO C API와 Intel DLL로 직접 실행할 수 있습니다. 태스크별 API, 모델 파일과 로더의 조합은 [ONNX 예제 안내](../example/onnx/README.md)에서 확인하세요.
