# 기존 C++ 검사 프로그램에 DINOv2 분할 붙이기

`segmenter.h`를 포함하면 검사 EXE가 Intel OpenVINO의 C API를 직접 호출합니다. Windows x64에서 DeepStudio의 `vision_runtime.lib`와 `vision_runtime.dll`을 빌드하거나 연결할 필요가 없습니다. 분할 코드가 추가하는 import library는 0개입니다. 기존 분류 코드의 ONNX Runtime 설정은 그대로 두세요.

## 이미 분류를 쓰는 VS2017 프로젝트

1. Windows 예제 ZIP을 풉니다. **C/C++ → 일반 → 추가 포함 디렉터리**에 ZIP의 **`include`** 폴더 하나를 추가합니다. C++17, x64, VS2017 15.9(v141)를 사용합니다. **링커 → 추가 종속성에 추가할 파일은 없습니다.** 이전 분할 예제에서 추가한 `vision_runtime.lib`는 다른 기능에서 사용하지 않는 경우 제거합니다.
2. **`bin` 안의 DLL들**을 기존 검사 EXE와 같은 폴더에 복사합니다. Intel의 `openvino_c.dll`, `openvino.dll`, ONNX 프런트엔드, CPU/GPU 플러그인, TBB 라이브러리가 한 세트입니다. 이미 OpenVINO를 쓰는 프로그램은 헤더와 런타임 버전을 맞추세요. GPU 검사 PC에는 Intel 그래픽 드라이버가 필요합니다.
3. DeepStudio 내보내기에서 학습한 **DINOv2 분할 체크포인트 → ONNX → FP32 → 출력 검증**으로 저장합니다. 이미 내보낸 모델은 그대로 사용합니다. 검사 EXE 옆 `model` 폴더에 **함께 생성된 `model.json`과 `model.onnx`**를 둡니다. 그래프 파일은 JSON의 `model_path`에 적힌 이름으로 둡니다.
4. 프로젝트에서 `#include "evision_inspection.h"`를 추가합니다. eVision 미사용 시 `#include "segmenter.h"`만 쓰면 됩니다.

```cpp
#include "evision_inspection.h"
#include <memory>

// 기존 검사 클래스에 멤버와 메서드로 추가한다.
class VisionInspection {
    std::unique_ptr<DinoInspection> dino_;
public:
    // 시작할 때 한 번. json_utf8은 실제 모델 JSON의 전체 경로.
    void Init(const char* json_utf8, Euresys::Open_eVision::EROIBW8& first_roi) {
        dino_ = std::make_unique<DinoInspection>(
            json_utf8, Segmenter::Device::CPU, first_roi);  // 내장 GPU 시험 시 Device::GPU
    }

    Segmenter::Result Inspect(Euresys::Open_eVision::EROIBW8& roi) {
        return dino_->Inspect(roi);
    }
};
```

`auto result = vision.Inspect(roi);`의 `result->mask[y * result->mask_stride_bytes + x]`가 ROI 좌표 (x, y)의 클래스 번호입니다. 0은 배경이고 나머지는 JSON의 클래스 순서를 따릅니다. 마스크는 `result`가 소유합니다. 컬러 모델은 BGR8 버퍼를 `model.Infer(data, width, height, 3, pitchBytes)`로 넘기면 컬러 정보를 유지합니다. eVision BW8은 첫 픽셀 포인터와 실제 행 간격을 넘기며 같은 밝기를 RGB에 복제합니다.

## 예제 EXE로 먼저 확인

Windows 패키지는 [예제 빌드 결과](https://github.com/dmjeong/DeepStudio/actions/workflows/dino-openvino-header.yml)의 성공한 실행에서 `DINOv2-OpenVINO-Windows-x64`로 받을 수 있습니다. 검증용 EXE는 인자 없이 실행합니다.

```text
bin/
  dino_seg.exe
  (Intel DLL들)
  device.txt       CPU 또는 GPU 한 단어
  image.png        실제 검사 이미지
  model/
    model.json
    model.onnx
```

실행 후 EXE 옆에 원본 위에 결함만 색칠한 `overlay.png`와 클래스 번호를 담은 `mask_ids.png`가 생깁니다. 콘솔의 `frame_ms`는 모델 로드·준비 추론·PNG 저장을 제외한 한 프레임 처리 시간입니다. GPU를 지정했는데 모델이 열리지 않으면 장치 오류가 표시됩니다. UHD 630의 실제 속도는 검사 PC에서 같은 영상으로 CPU와 GPU를 각각 실행해 비교하세요.

## 소스에서 예제 EXE를 빌드하는 경우

기존 검사 프로그램에 붙이는 작업에는 아래 빌드가 필요 없습니다. 저장소의 예제 EXE를 직접 빌드할 경우 다음 순서를 따르세요.

1. `paths.example.bat`를 `paths.bat`로 복사하고 `OPENVINO_ROOT` 한 곳에 Intel Windows x64 Runtime 압축을 푼 폴더를 입력합니다. 이 폴더에는 `setupvars.bat`, `runtime/include`가 있습니다.
2. 이 폴더의 `build.bat`를 실행하고 `image.png`, `model/model.json`, `model/model.onnx`를 놓은 뒤 `run.bat`를 실행합니다. Windows 예제의 PNG 입출력은 Windows 내장 코덱을 사용합니다.
3. ZIP 대신 저장소에서 직접 헤더를 가져올 경우 이 폴더의 `segmenter.h`, `seg_openvino.h`, `seg_pixels.h`, 필요 시 `evision_inspection.h`를 사용합니다. 추가 포함 경로는 `example/cpp`(동봉한 nlohmann/json), `example/cpp/with_evision`(분류와 공유하는 BW8 전처리), Intel SDK의 `runtime/include`입니다. DLL을 EXE 옆에 둘 수 없다면 `DVS_OPENVINO_BIN`에 `openvino_c.dll`의 전체 **폴더** 경로를 설정하고, Intel의 `setupvars.bat`가 구성한 환경에서 실행합니다.

패치 추론으로 내보낸 `preprocessing.tiling`, 전체 판정 영역 설정 `whole_image`, 중앙 크롭 및 클래스별 최소 면적·점수는 JSON에서 읽습니다. 타일은 확률을 합친 뒤 원본 좌표의 마스크로 복원합니다. [Intel Windows 설치 안내](https://docs.openvino.ai/2025/get-started/install-openvino/install-openvino-archive-windows.html)
