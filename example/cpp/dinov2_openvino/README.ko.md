# DINOv2 분할 ONNX를 OpenVINO로 실행하기

앱이 내보낸 모델을 한 번 열고, 카메라 영상마다 원본 크기의 클래스 마스크를 얻는 C++17 예제입니다. 기본 장치는 CPU입니다. EXE 옆 `device.txt`를 `GPU`로 바꾸고 다시 실행하면 Intel GPU에 명시적으로 모델을 올립니다. GPU가 없거나 모델 컴파일이 실패하면 오류를 표시합니다.

## 1. 내 모델 내보내기

DeepStudio의 내보내기 탭에서 **학습한 DINOv2 분할 체크포인트**를 선택하고 ONNX, FP32, 출력 검증을 선택합니다. 파일명을 `model.onnx`로 저장하고, 같은 시점에 나온 `model.json`을 함께 사용합니다. 이미 검증된 두 파일이 있으면 그대로 쓸 수 있습니다. OpenVINO가 ONNX를 직접 읽으므로 별도의 IR 변환 단계는 없습니다.

저장소 루트에서 같은 내보내기를 실행하는 명령은 다음과 같습니다. 앱을 실행하는 Python 환경을 사용하세요.

```bat
python python\export_onnx.py --checkpoint "D:\inspection\best.pt" --output "D:\inspection\model\model.onnx" --precision float32 --verify
```

배포 JSON에는 클래스 순서, RGB/흑백 변환, 정규화, 크기 및 내보낼 때 선택한 타일·판정 기준이 들어 있습니다. 448 패치로 학습했고 검사 때도 원본을 잘라 처리할 계획이면 내보내기에서 타일 추론을 선택하고, 생성된 JSON의 `preprocessing.tiling`을 확인하세요. 단일 입력용 JSON은 전체 영상을 모델 입력 크기에 맞춰 처리합니다.

## 2. 이미지 한 장 실행하기

1. Windows **빌드 PC**에 VS2022 C++ 데스크톱 개발 도구, CMake, OpenVINO Runtime Windows x64 개발용 압축본, ONNX Runtime Windows x64 C/C++ SDK, OpenCV 4.x Windows x64 개발 파일을 준비합니다. 동봉한 nlohmann/json 헤더는 CMake에서 자동으로 찾습니다. [Intel Windows 설치 안내](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-archive-windows.html) · [ONNX Runtime SDK](https://github.com/microsoft/onnxruntime/releases/tag/v1.29.0) · [OpenCV](https://opencv.org/releases/)
2. 이 예제에서 `paths.example.bat`를 `paths.bat`로 복사하고 세 폴더를 지정합니다. `OPENVINO_ROOT`는 `setupvars.bat`가 있는 폴더, `ONNXRUNTIME_ROOT`는 `include`와 `lib`가 있는 폴더, `OpenCV_DIR`는 `OpenCVConfig.cmake`가 있는 폴더입니다.
3. **이 예제 폴더의** `build.bat`를 실행하세요. 현재 폴더에 `dino_seg.exe`, `vision_runtime.lib`, `vision_runtime.dll` 및 SDK가 찾은 ORT/OpenCV DLL이 생깁니다.
4. 아래처럼 파일을 놓고 `run.bat`를 실행합니다. 명령행 인자는 없습니다. 입력 PNG는 8비트 검사 영상 기준입니다.

```text
dinov2_openvino/
  dino_seg.exe
  run.bat
  paths.bat
  device.txt           CPU 또는 GPU 한 단어
  image.png            검사할 영상
  model/
    model.json         이 파일을 열면 model_path의 ONNX를 찾음
    model.onnx
```

결과는 EXE 옆에 저장됩니다. `overlay.png`는 원본 위에 찾은 클래스만 색으로 표시합니다. `mask_ids.png`는 각 픽셀이 JSON 클래스 순서(0=배경, 1=첫 결함, …)인 8비트 PNG여서 일반 뷰어에서는 거의 검게 보입니다. 로그의 `load_ms`는 모델 읽기·컴파일, `warmup_ms`는 최초 추론, `frame_ms`는 준비 후 카메라 입력부터 마스크 반환까지의 시간입니다. PNG 읽기와 저장은 이 측정에서 제외합니다.

## 3. 기존 Visual Studio 2017 검사 프로젝트에 넣기

| 위치 | 필요한 파일 | 사용 방법 |
|---|---|---|
| 프로젝트에 포함 | `segmenter.h`, SDK의 `cpp/include/vision_runtime_c.h` | 두 파일을 같은 include 폴더에 배치합니다. eVision BW8을 받으면 `evision_inspection.h`도 복사합니다. |
| 링커 → 입력 | 위에서 빌드한 `vision_runtime.lib` | x64 Release, C++17로 빌드합니다. 검사 프로젝트는 C 인터페이스로 DLL을 호출합니다. |
| 검사 EXE 폴더 | 같은 빌드의 `vision_runtime.dll`, `onnxruntime.dll`, OpenCV DLL | 이 SDK는 내부에서 ORT 텐서와 OpenCV 전·후처리를 사용합니다. 예제의 빌드 폴더에 복사된 같은 버전의 DLL을 사용하세요. |
| 검사 PC OpenVINO 환경 | `openvino.dll`, ONNX 프런트엔드, 선택한 Intel CPU 또는 GPU 플러그인 및 TBB 등 버전별 종속 DLL | 가장 간단한 방법은 빌드와 같은 x64 OpenVINO Runtime 압축본을 검사 PC에 풀고, 해당 `setupvars.bat`를 호출한 환경에서 **검사 EXE**를 실행하는 것입니다. 대표 파일명은 `openvino_onnx_frontend.dll`, `openvino_intel_cpu_plugin.dll`, `openvino_intel_gpu_plugin.dll`입니다. |
| 모델 폴더 | 함께 내보낸 `model.json`, `model.onnx` | 모델 객체를 생성할 때 JSON의 UTF-8 전체 경로를 넘깁니다. ONNX 상대 경로의 기준은 JSON 폴더입니다. |

검사 PC에는 호환되는 Microsoft VC++ x64 재배포 런타임이 필요합니다. GPU를 선택할 때는 해당 Intel 그래픽 드라이버도 설치해야 합니다. OpenVINO가 GPU 플러그인을 지원하는지와 해당 ONNX를 실제 장치에서 컴파일할 수 있는지는 `device.txt`를 `GPU`로 설정한 예제로 확인하세요. VS2017 검사 프로젝트에서는 OpenVINO C++ 헤더를 직접 포함할 필요가 없습니다. [Intel 지원 환경 및 드라이버](https://docs.openvino.ai/2026/about-openvino/release-notes-openvino/system-requirements.html)

### eVision에서 호출하기

`evision_inspection.h`에 완전한 래퍼가 있습니다. 프로그램 멤버로 보관하고 시작할 때 유효한 대표 ROI로 한 번 초기화합니다. 아래 `roi`는 사용 중인 `EROIBW8&`입니다.

```cpp
// 검사 클래스 멤버
std::unique_ptr<DinoInspection> dino;

// 프로그램 시작 또는 모델 교체 시 한 번. 준비 추론도 여기서 끝납니다.
dino = std::make_unique<DinoInspection>(
    R"(D:\inspection\model\model.json)", Segmenter::Device::GPU, roi);

// 이후 프레임마다
auto result = dino->Inspect(roi);
const uint8_t* first_row = result->mask;
const auto row_pitch = result->mask_stride_bytes;
// 좌표 (x, y)의 클래스 ID = first_row[y * row_pitch + x]
```

결과 포인터는 `result`가 살아 있는 동안 유효합니다. ROI를 넘기면 마스크의 (0,0)은 해당 ROI의 왼쪽 위입니다. RGB로 학습한 모델에서 BW8을 쓰면 세 채널에 같은 밝기를 넣으므로 색 정보가 사라집니다. 컬러 모델을 컬러로 검사하려면 `model.Infer(bgr, width, height, 3, pitchBytes)`로 BGR8 카메라 버퍼를 넘기세요. 예제의 `main.cpp`에 전체 호출 경로가 있습니다.
