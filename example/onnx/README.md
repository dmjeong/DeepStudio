# ONNX 내보내기와 배포 예제

## 내 모델을 처음 실행할 때

1. Deep Vision Studio의 **ONNX 내보내기**에서 학습한 체크포인트를 선택합니다. 첫 비교는 FP32와 출력 검증을 켜고 진행합니다. 분류 출력 검증 폴더에는 실제 입력을 대표하는 원본 이미지를 넣습니다.
2. 앱이 만든 JSON과 JSON이 가리키는 ONNX 파일을 같은 배치로 복사합니다. 클래스 순서, 전처리, 크롭·패치 설정과 판정 기준도 JSON에 들어 있습니다. SAM2는 인코더·디코더 그래프가 함께 필요합니다. 여러 파일을 한 번에 전달하려면 내보낸 `.dvdeploy` 디렉터리를 통째로 복사합니다.
3. 검사 프로그램 시작 시 모델을 한 번 열고 대표 영상으로 준비 추론을 합니다. 검사 중에는 같은 세션에 새 영상 버퍼를 전달합니다. 입력의 가로·세로와 한 행의 실제 바이트 수를 확인하세요. eVision ROI에서는 행 간격이 ROI 너비보다 클 수 있습니다.

소스 저장소에서는 다음 두 명령으로 내장 모델의 FP32 내보내기 옵션을 확인하고 체크포인트를 변환할 수 있습니다. `best.pt`는 실제 파일 경로로 바꾸세요. 설치된 EXE에서는 같은 작업을 내보내기 화면에서 합니다.

```bat
python python/export_onnx.py --help
python python/export_onnx.py --checkpoint best.pt --output model.onnx --precision float32 --verify
```

분류·분할 모델의 FP16과 INT8 지원 범위는 모델·내보내기 경로에 따라 다릅니다. 정밀도 비교에는 같은 검증 영상과 타일 설정을 사용하고, INT8 보정에는 학습 데이터에서 대표 이미지를 고릅니다. 검사 PC에서 FP32와 불량 유형별 결과 및 지연시간을 비교하세요.

## 태스크별로 시작할 예제

| 태스크와 입력 | C++에서 시작할 코드 | C# 세션에서 호출할 메서드 |
|---|---|---|
| 분류 + 시맨틱 분할 · 같은 eVision ROI | [공통 헤더와 OpenMP 검사 예제](../cpp/dinov2_openvino/README.ko.md) | — |
| 분류 · eVision `EROIBW8` / BW8 포인터 | [VS2017 분류 예제](../cpp/with_evision/README.md) | `InferClassification` |
| 분류 · OpenCV / 파일 | [OpenCV 분류 예제](../cpp/with_opencv/README.md) | [분류 실행·자체 테스트](../csharp/Program.cs) |
| 객체 탐지 · 원본 영상 | `VisionInference::Detect`로 클래스, 점수, 원본 좌표 박스를 반환합니다. [패치 분류·검출 예제 · 소스 저장소](https://github.com/dmjeong/DeepStudio/tree/main/example/cpp/native_patches) | `InferDetection` |
| 시맨틱 분할 · ONNX Runtime | [마스크 생성](../cpp/dense_models/README.ko.md) · [정답 대비 IoU/Dice와 원본 오버레이 평가](../cpp/segmentation_eval/README.ko.md) | `InferSegmentation` |
| DINOv2 시맨틱 분할 · OpenVINO CPU/GPU | [기존 VS2017 프로젝트에서 로드하고 eVision ROI 검사](../cpp/dinov2_openvino/README.ko.md) | C++ 헤더와 Intel DLL을 사용하는 전용 예제 |
| 이상 탐지 · PatchCore / Dinomaly | `VisionInference::Anomaly`로 점수와 이상 맵을 반환합니다. [영상과 결과 저장 예제](../cpp/dense_models/main.cpp) | `InferAnomaly` |
| SAM2 · 이미지와 점 또는 박스 | `Sam2Inference`로 인코딩한 뒤 프롬프트로 마스크를 얻습니다. [SAM2 포함 C++ 호출 예제](../cpp/encrypted.cpp) | `EncodeSam` 후 `SegmentSam` 또는 `AutomaticSam` |

분류 C++ 예제와 C# SDK의 빌드 명령, 필요한 DLL, 합성 모델의 기대값은 [Windows 준비 및 자체 테스트](../README.md#windows-준비)에 있습니다. C#은 일반 JSON을 `VisionSession.Open`, 디렉터리 번들을 `OpenBundle`, 암호화 모델을 `OpenEncrypted`로 초기화한 뒤 표의 메서드를 호출합니다. [태스크별 C# 호출 코드](../csharp/encrypted/Program.cs) · [암호화 키와 파일 배치](../ENCRYPTED_MODELS.md)

## 무엇을 함께 배포하나요?

| 배포 형태 | 검사 PC로 복사할 파일 |
|---|---|
| 일반 ONNX | 내보낸 JSON과 참조하는 그래프·외부 가중치 등 부속 파일, 선택한 실행기의 DLL |
| `.dvdeploy` | 생성된 번들 디렉터리 전체와 SDK 실행에 필요한 DLL |
| `.dvsenc` | 암호화 파일과 해당 키에 접근할 방법, 암호화를 지원하는 SDK 실행 파일과 DLL |

DINOv2 OpenVINO 헤더 예제는 일반 JSON 경로에서 ONNX를 읽습니다. 분류 eVision 헤더의 암호화 API나 C# SDK의 DLL 목록은 서로 다른 배포 경로에 속합니다. 사용할 예제의 준비 목록을 따르세요.

## 예제 자체를 수정한다면

분류 예제의 기본 자산은 작은 합성 ONNX와 기대값을 포함합니다. Windows 설치본에도 들어 있어 바로 자체 테스트를 실행할 수 있습니다. 자산을 다시 만들거나 ONNX와 JSON이 실제 배포 로더에서 맞물리는지 검사하는 개발용 스크립트는 [소스 저장소의 example/fixtures](https://github.com/dmjeong/DeepStudio/tree/main/example/fixtures)에 있습니다.
