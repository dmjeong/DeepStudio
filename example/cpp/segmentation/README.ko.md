# C++ 검사 프로그램 배포

암호화한 모델을 CSV로 교체하고 태스크별로 OpenVINO CPU 또는 GPU를 선택하는 [검사 프로그램 사용법](https://github.com/dmjeong/DeepStudio/blob/main/sample_data/SEG_CPP.md)을 참고하세요. 배포 키트에는 같은 설명이 `검사-사용법.md`에도 들어 있습니다.

## 기존 개별 생성자 사용법

`#include "deepstudio.h"` 하나로 두 모델을 사용합니다. `Deepstudio::cls`는 기존 BW8 분류기(ONNX Runtime), `Deepstudio::seg`는 OpenVINO 분할기입니다. 두 모델 모두 eVision의 `EROIBW8`에 대해 `InferEvision(roi)`를 제공합니다.

## 기존 VS2017 검사 프로젝트에 넣기

1. Windows 예제 ZIP의 `include` 폴더를 **C/C++ → 일반 → 추가 포함 디렉터리**, `lib` 폴더를 **링커 → 일반 → 추가 라이브러리 디렉터리**에 추가하세요. 이미 분류를 쓰고 있다면 이 ZIP의 ONNX Runtime 1.29.0 헤더·LIB·DLL 버전을 맞추세요.
2. **x64, C++17, VS2017 15.9(v141)**에서 `/Zc:noexceptTypes`, `/utf-8`을 켜세요. 아래 여러 ROI 예제에는 **C/C++ → 언어 → OpenMP 지원 → 예 (/openmp)**도 켭니다.
3. `bin`의 DLL을 검사 EXE 옆에 복사하세요. 분류는 `onnxruntime.dll`, 분할은 Intel OpenVINO C 런타임, CPU/GPU 플러그인, ONNX 프런트엔드 및 TBB를 사용합니다. 분할은 Intel DLL을 직접 로드합니다. 사용자 프로젝트에 필요한 eVision SDK는 기존 설정을 사용하세요.
4. 분류와 분할을 암호화해서 내보낼 때 각각 **기존 키 선택**에서 같은 키를 지정합니다. 분류는 `Deepstudio::cls(cls_path, key)`, 한 장씩 실행하는 분할은 `Deepstudio::seg(seg_path, key, Deepstudio::seg::Device::CPU, 4, 1)`로 엽니다. CSV 교체와 파일별 배치 경로는 [CSeVision 예제](../../../sample_data/SEG_CPP.md)에 있습니다. 아래 JSON 생성자는 평문으로 내보낸 모델에 사용합니다.

## 여러 ROI를 동시에 분할하는 예제

아래 클래스를 기존 검사 프로그램에 넣고, 시작할 때 모델 경로 두 개와 대표 ROI로 한 번 생성하세요. 검사 루프에서는 같은 객체의 `Inspect`만 호출합니다. 여러 ROI를 분류·분할에 배분하는 [InspectRois 전체 코드](../inspect_rois.h)도 ZIP의 `include`에 들어 있습니다.

```cpp
#include "deepstudio.h"
#include "inspect_rois.h"
#include <Open_eVision.h>

class VisionInspection {
    using Roi = Euresys::Open_eVision::EROIBW8;
    Deepstudio::cls classifier_;
    Deepstudio::seg segmenter_;

public:
    VisionInspection(const std::filesystem::path& cls_json, const char* seg_json_utf8, Roi& first_roi)
        : classifier_(cls_json),
          segmenter_(seg_json_utf8, Deepstudio::seg::Device::CPU, 4, 2) {
        segmenter_.InferEvision(first_roi);
    }

    std::vector<RoiInspection> Inspect(const std::vector<Roi*>& rois) {
        return InspectRois(classifier_, segmenter_, rois);
    }
};
```

- i번째 ROI의 분류는 `results[i].classification.class_name`과 `confidence`로 읽습니다. 분할은 `results[i].segmentation->has_defect`, `class_name`, `confidence`로 판정과 대표 결함을 읽습니다. `defects`는 결함별 목록이고 `mask`는 위치 표시용입니다. [CSeVision에서 결과 읽기](../../../sample_data/SEG_CPP.md#분할-판정-읽기)
- 이 예제의 `4`는 OpenVINO CPU 계산 스레드 수, `2`는 동시 추론 요청 수이자 OpenVINO 스트림 요청값입니다. 한 장씩 분할하는 코드에서는 마지막 인자에 `1`을 넘기거나 기본값을 사용합니다. 요청이 모두 사용 중이면 다음 호출은 반환을 기다립니다. 이 시간은 `request_wait_ms`에 표시됩니다. 한 ROI의 타일은 순서대로 합칩니다.
- 분류는 호출마다 작업 버퍼를 자동으로 빌립니다. 이미 OpenMP 루프가 있다면 루프 안에서 `classifier_.InferEvision(roi)` 또는 `segmenter_.InferEvision(roi)`를 직접 부르세요. 기존 `shared_ptr` 모델 교체를 쓸 때는 검사 시작 시 `std::atomic_load`로 받은 포인터를 검사 종료까지 보관하세요. 카메라의 ROI와 부모 영상은 호출 도중 덮어쓰지 않아야 합니다.
- 컬러 분할은 `segmenter_.Infer(data, width, height, 3, pitchBytes)`로 BGR8 버퍼를 전달합니다. 분할만 사용하는 프로젝트는 `segmenter.h`로 시작할 수 있습니다.

## 예제 EXE로 먼저 확인

Windows 패키지는 [예제 빌드 결과](https://github.com/dmjeong/DeepStudio/actions/workflows/segmentation-openvino.yml)의 성공한 실행에서 `Segmentation-OpenVINO-Windows-x64`로 받을 수 있습니다. 검증용 EXE는 인자 없이 실행합니다.

```text
bin/
  seg_infer.exe
  (Intel DLL들)
  device.txt       CPU 또는 GPU 한 단어
  image.png        실제 검사 이미지
  model/
    model.dvsenc
  model.key        내보낼 때 사용한 키
```

예제는 `model/model.dvsenc`가 있으면 EXE 옆의 `model.key`로 엽니다. 인증에 실패하면 오류를 표시합니다. 평문 예제는 `model/`에 `model.json`과 해당 ONNX를 두고 실행하세요.

실행 후 EXE 옆에 원본 위에 결함만 색칠한 `overlay.png`와 클래스 번호를 담은 `mask_ids.png`가 생깁니다. 콘솔의 `frame_ms`는 모델 로드·준비 추론·PNG 저장을 제외한 한 프레임 처리 시간입니다. GPU를 지정했는데 모델이 열리지 않으면 장치 오류가 표시됩니다. UHD 630의 실제 속도는 검사 PC에서 같은 영상으로 CPU와 GPU를 각각 실행해 비교하세요.

## 소스에서 예제 EXE를 빌드하는 경우

기존 검사 프로그램에 붙이는 작업에는 아래 빌드가 필요 없습니다. 저장소의 예제 EXE를 직접 빌드할 경우 다음 순서를 따르세요.

1. `paths.example.bat`를 `paths.bat`로 복사하고 `OPENVINO_ROOT` 한 곳에 Intel Windows x64 Runtime 압축을 푼 폴더를 입력합니다. 이 폴더에는 `setupvars.bat`, `runtime/include`가 있습니다.
2. 이 폴더의 `build.bat`를 실행하고 위 배치대로 이미지와 모델을 놓은 뒤 `run.bat`를 실행합니다. Windows 예제의 PNG 입출력은 Windows 내장 코덱을 사용합니다.
3. 저장소 소스를 직접 사용할 때는 `example/cpp` 아래의 폴더 구조를 유지하세요. 추가 포함 경로는 `example/cpp`, VS2017용 ONNX Runtime 헤더 폴더, Intel SDK의 `runtime/include`입니다. DLL을 EXE 옆에 둘 수 없다면 `DVS_OPENVINO_BIN`에 `openvino_c.dll`이 있는 폴더를 지정하세요.

패치 추론으로 내보낸 `preprocessing.tiling`, 전체 판정 영역 설정 `whole_image`, 중앙 크롭 및 클래스별 최소 면적·점수는 JSON에서 읽습니다. 타일은 확률을 합친 뒤 원본 좌표의 마스크로 복원합니다. [Intel Windows 설치 안내](https://docs.openvino.ai/2025/get-started/install-openvino/install-openvino-archive-windows.html)
