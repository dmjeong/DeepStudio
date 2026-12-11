# 검사 프로그램에 C++ 모델 연결하기

검사 솔루션의 모델 담당 객체를 하나 두고 `deepstudio.h`를 포함합니다. CSV 한 행이 카메라의 검사 슬롯 하나입니다. 분류, 분할, 탐지, 이상검출 모두 같은 방식으로 암호화한 모델을 열고 워밍업합니다. 프로그램이 실행 중이어도 CSV를 바꾸면 다음 트레이부터 새 모델을 쓸 수 있습니다.

## 솔루션에 넣을 파일

기존 `onnx/include/classifier.h`와 `onnx/include/nlohmann/json.hpp` 배치를 기준으로 합니다. 아래 표의 헤더를 같은 배포 버전으로 맞추세요. 코드에서 직접 포함하는 헤더는 `deepstudio.h` 하나입니다.

| 내 솔루션의 위치 | 저장소에서 가져올 파일 |
| --- | --- |
| `onnx/include/` | [deepstudio.h](../example/cpp/deepstudio.h), [inspection_models.h](../example/cpp/inspection_models.h), [inspection_tasks.h](../example/cpp/inspection_tasks.h), [model_package.h](../example/cpp/model_package.h), [model_crypto.h](../example/cpp/model_crypto.h) |
| `onnx/include/` | [classifier.h](../example/cpp/with_evision/classifier.h), [bw8_preprocess.h](../example/cpp/with_evision/bw8_preprocess.h), [csv_model_manager.h](../example/cpp/with_evision/csv_model_manager.h), [csv_model_watcher.h](../example/cpp/with_evision/csv_model_watcher.h) |
| `onnx/include/segmentation/` | [segmenter.h](../example/cpp/segmentation/segmenter.h), [seg_openvino.h](../example/cpp/segmentation/seg_openvino.h), [seg_onnxruntime.h](../example/cpp/segmentation/seg_onnxruntime.h), [seg_pixels.h](../example/cpp/segmentation/seg_pixels.h), [prompt_segmenter.h](../example/cpp/segmentation/prompt_segmenter.h) |
| SDK 헤더와 라이브러리 | `openvino/c/` 헤더 트리, 기존 VS2017용 ONNX Runtime 헤더·`onnxruntime.lib`, `nlohmann/json.hpp` |
| 검사 EXE 옆 | `onnxruntime.dll`, Intel의 `openvino.dll`, `openvino_c.dll`, `openvino_onnx_frontend.dll`, `openvino_intel_cpu_plugin.dll`, `tbb*.dll`. GPU 사용 시 `openvino_intel_gpu_plugin.dll`과 PC에 맞는 Intel 그래픽 드라이버도 필요 |
| 검사 설정 | [models.csv](models.csv), 암호화한 `.dvsenc`, 내보내기에 사용한 `.key` |

VS2017 15.9, x64 Release, C++17, `/Zc:noexceptTypes`, `/openmp`, `/utf-8`로 빌드합니다. OpenVINO는 Intel C DLL을 직접 엽니다. 구형 분류 호출과 함께 쓸 수 있도록 기존 ONNX Runtime 링크 설정도 유지합니다. [CSeVision 선언](ex.h) · [EROIBW8 트레이 검사 구현](ex.cpp)

## CSV에 모델과 장치 지정하기

아래는 분할에 ONNX Runtime CPU를 지정하고 다른 태스크에 OpenVINO 기본값을 사용한 예입니다. 프로그램에 필요한 행만 넣으세요.

```csv
index,camtype,task,name,device,threads,requests,key,runtime
0,TOP,classify,inspect_cls_261204_10H.dvsenc,CPU,4,2,inspection.key,
1,TOP,segment,inspect_seg_261204_10H.dvsenc,CPU,4,1,inspection.key,onnxruntime
2,TOP,detect,inspect_det_261204_10H.dvsenc,CPU,4,2,inspection.key,
3,TOP,anomaly,inspect_ad_261204_10H.dvsenc,CPU,4,2,inspection.key,
```

- `runtime`을 생략하거나 비우면 `openvino`입니다. `onnxruntime`은 U-Net·DINOv2 같은 의미 분할의 `segment` 행과 `CPU`에서 쓸 수 있습니다. 기존 암호화 모델과 키, `InferSeg(roi, 1)`을 그대로 씁니다. 이 추론 경로는 OpenCV가 필요 없습니다.
- `device`는 `CPU`, `GPU`, `GPU.0` 등입니다. 실제로 열린 장치 이름은 `vision.Snapshot()->DeviceName(1)`에서 읽습니다. UHD 630은 현장 드라이버가 해당 GPU를 노출하고 그 모델이 컴파일돼야 합니다. 장치나 연산이 맞지 않으면 슬롯과 장치명을 포함한 오류를 반환합니다. [Intel GPU 설정](https://docs.openvino.ai/2024/get-started/configurations/configurations-intel-gpu.html)
- `threads`는 해당 모델의 CPU 계산 스레드 수입니다. 0은 런타임 기본값입니다. `requests`는 동시에 처리할 ROI 수입니다. OpenVINO에서는 요청하는 스트림 수도 이 값으로 정합니다. 분할을 한 장씩 실행하면 `CPU,4,1`을 사용합니다. 요청 수가 2이면 세 번째 호출은 앞선 요청 하나가 끝날 때까지 기다립니다.
- `name`은 모델 폴더 안의 파일명입니다. 접미사는 연월일과 시각(예: `261204_10H`) 또는 초까지 있는 `261204_101530`을 씁니다. 더 최신 파일로 교체하거나 같은 파일의 장치·요청 수·런타임을 바꿀 수 있습니다. 파일 내용을 교체할 때는 새 버전 이름을 사용하세요.
- `key`는 CSV 옆의 키 파일명입니다. 공통 키도, 모델별 키도 가능합니다. 비우면 초기화 때 지정한 키를 사용합니다. `requests`를 생략하면 분할은 1, 다른 태스크는 2를 사용합니다. 장치와 스레드 수를 생략한 기본값은 `CPU,4`입니다.

## 기존 코드에서 호출할 위치

솔루션에 [ex.h](ex.h)와 [ex.cpp](ex.cpp)를 추가하고, EXE 옆에 [models.csv](models.csv)와 `inspection.key`를 둡니다. `.dvsenc` 파일은 EXE 옆의 `models` 폴더에 둡니다. 샘플 CSV는 분할 슬롯 1을 ONNX Runtime CPU로 엽니다.

```cpp
#include "ex.h"

CSeVision vision;                              // 검사 프로그램에서 한 번 생성
vision.StartFromDirectory(exeDir);              // 시작 시 한 번 호출
const auto seg = vision.InferSeg(fullFrame, 1);  // 이미지 한 장을 검사할 때 호출
```

`exeDir`에는 검사 EXE가 들어 있는 폴더를 전달합니다. `StartFromDirectory`는 모델을 로드하고 워밍업한 뒤 CSV를 1초 간격으로 감시합니다. 기존 CSV 감시 스레드를 사용하는 앱은 시작할 때 `InitializeModel`을 호출하고 그 스레드에서 `vision.ChangeModel(error)`를 주기적으로 호출하세요. 내장 감시의 최근 오류는 `vision.LastReloadError()`로 읽습니다.

모델을 읽는 동안 검사는 계속됩니다. 변경한 행들이 모두 복호화·장치 로드·워밍업을 마치면 모델 묶음을 한 번에 교체합니다. 실패한 경우 직전 모델 묶음으로 계속 검사하고 다음 주기에 재시도합니다. 실행 중에는 시작할 때 등록한 슬롯 번호·카메라·태스크 구성을 유지합니다.

### 직접 작성한 LoadShadow에서 분할 모델 열기

`Deepstudio::Models`는 시작할 때와 교체할 때 모두 CSV의 장치, 스레드, 요청 수, 런타임을 전달합니다. 자체 `LoadShadow`에서 분할 생성자를 직접 호출한다면 읽어 둔 CSV 값을 생성자에 넘겨야 합니다.

```cpp
#include "deepstudio.h"

std::shared_ptr<Deepstudio::seg> LoadSegShadow(
    const std::filesystem::path& model_file,
    const std::filesystem::path& key_file,
    const std::string& device,
    int threads,
    int requests,
    const std::string& runtime) {
    const dvs_crypto::ScopedKey key(key_file);
    auto shadow = std::make_shared<Deepstudio::seg>(model_file, key.value, device, threads, requests, runtime);
    shadow->Warmup();
    return shadow;
}
```

ONNX Runtime CPU는 함수의 마지막 인자 네 개에 `"CPU", 4, 1, "onnxruntime"`을 넘깁니다. 반환된 포인터를 기존 `std::atomic_store`에 전달해 모델을 교체하세요.

### 트레이 검사 호출

```cpp
#include "ex.h"
#include <iostream>

void InspectAndReport(CSeVision& vision, const std::vector<Euresys::Open_eVision::EROIBW8*>& rois) {
    const auto results = vision.InspectTray(rois);
    vision.PrintDefects(results, std::cout);
}
```

검사 중 CSV가 바뀌어도 이 트레이의 모든 ROI에 같은 모델 버전 묶음이 적용됩니다. 검사 이력에는 같은 `tray`에서 `ModelName(1)`과 `DeviceName(1)`을 읽어 실제 사용한 파일과 장치를 남길 수 있습니다. 각 호출이 사용할 버퍼와 추론 요청은 내부에서 빌립니다. ROI와 그 부모 영상은 루프가 끝날 때까지 유지하세요. 기존 트레이가 옛 버전을 계속 참조하면 세 번째 버전의 적용은 그 참조를 놓은 다음 주기로 미룹니다.

### 분할은 한 장, 분류는 여러 칩인 경우

원본 한 장의 `InferSeg`는 바깥쪽 `#pragma omp parallel` 블록까지 끝난 다음 호출하세요. 분류 칩 루프에는 기존 OpenMP를 사용합니다. 분류와 분할에서 같은 모델 버전 묶음을 유지하려면 이 예시처럼 루프 전에 `Snapshot()`을 한 번 잡습니다.

```cpp
const auto active = vision.Snapshot();
#pragma omp parallel for if(chip_count > 1)
for (int i = 0; i < chip_count; ++i) {
    classification[i] = active->Infer(*chip_rois[i], 0);
}
const auto segmentation = active->InferSeg(full_frame, 1);
```

분할 런타임은 `InferSeg` 한 번 안에서 CSV의 CPU 스레드를 사용합니다. OpenMP 작업자가 대기하며 CPU 시간을 쓰면 이 호출이 느려질 수 있습니다. `InspectTray` 예제도 ROI가 한 개일 때 OpenMP 작업자 생성을 건너뜁니다.

## 분할 판정 읽기

[ex.cpp의 PrintDefects](ex.cpp)에서 바깥 루프는 칩을 순회하고, 안쪽 루프는 같은 칩에서 검출된 모든 결함을 순회합니다. 양품은 출력 줄이 없고 한 칩에 결함이 세 개면 같은 칩 번호로 세 줄이 출력됩니다. 칩 번호는 1부터 시작합니다. 좌표는 해당 ROI의 왼쪽 위가 원점입니다.

```cpp
const auto seg = vision.InferSeg(roi);
for (const auto& defect : seg->defects) {
    std::cout << defect.class_name << " " << defect.confidence
              << " " << defect.area << " (" << defect.x << ", " << defect.y << ")\n";
}
```

| 태스크 | 호출 | 바로 읽는 결과 |
| --- | --- | --- |
| 분류 | `tray->Infer(roi, 0)` | `.class_name`, `.confidence`, 확률순 `.ranked_classes`. 기존 `.probabilities[id]`도 제공 |
| 분할 | `tray->InferSeg(roi, 1)` | `->has_defect`, `->class_name`, `->confidence`, 전체 결함 `->defects`, 픽셀별 `->mask` |
| 탐지 | `tray->InferDetect(roi, 2)` | `.has_defect`, `.class_name`, `.confidence`, 전체 박스 `.detections` |
| 이상검출 | `tray->InferAnomaly(roi, 3)` | `.has_defect`, 모델의 원점수 `.score`, 배포 시 보정한 `.threshold`, 위치별 `.map` |

분할과 탐지는 점수가 높은 결함이 먼저 나오고 동점이면 큰 결함이 먼저 나옵니다. 분할은 서로 붙은 픽셀의 평균 클래스 확률과 실제 픽셀 수를 쓰고, 탐지는 박스 점수와 박스 면적을 씁니다. 분할은 내보내기의 최소 면적·최소 점수 기준을 적용한 뒤 정렬합니다. 통과한 결함이 없으면 `has_defect=false`, 대표 결함 점수는 0입니다. SAM2 자동 분할은 배경과 전경 두 종류를 반환합니다. 이상점수의 단위는 모델마다 다르므로 해당 모델의 임계값과 비교하세요.

## 배포 모델의 추론 시간 비교

Python으로 `gui/main.py`를 실행하는 PC에서는 같은 Python으로 배포 모델을 바로 측정할 수 있습니다. [run_seg_deploy_probe.bat](run_seg_deploy_probe.bat) 상단의 Python, 암호화 모델, 키, ROI 이미지 경로를 맞춘 뒤 실행하세요. `DVS_PROBE_CPP`의 기본값은 빈 칸입니다.

DeepStudio 저장소 폴더에서 명령어로 직접 실행할 수도 있습니다. ROI 이미지는 C++의 BW8 입력과 픽셀이 같은 8비트 회색 영상이어야 합니다.

```bat
python tools\seg_deploy_probe.py --package "D:\inspection\model.dvsenc" --key "D:\inspection\model.key" --image "D:\inspection\roi.png"
```

`export_path.model_p50_ms`를 현장 C++ 로그의 `model_ms`와 비교하세요. `model_calls_per_image`는 한 영상에 실행한 모델 호출 수입니다.

HVision과 별도로 미리 빌드된 C++ 예제까지 비교하려면, [Windows 예제 빌드](https://github.com/dmjeong/DeepStudio/actions/workflows/segmentation-openvino.yml)의 성공한 실행에 있는 `Segmentation-OpenVINO-Windows-x64`를 받으세요. 압축을 푼 폴더의 `bin\seg_infer.exe`가 사용할 파일입니다. 배치의 `DVS_PROBE_CPP`에 그 전체 경로를 넣으면 `standalone_cpp.model_ms`도 표시됩니다. 명령어에서 지정하려면 `--cpp-exe "D:\kit\bin\seg_infer.exe"`를 뒤에 붙이세요.

두 실행 경로는 CPU 스레드 4개와 스트림 1개를 사용합니다. Windows C++ 예제는 같은 Python 환경의 OpenVINO DLL로 실행합니다. 모델·키·영상은 해당 PC에서 읽고, 복호화한 ONNX는 메모리에 올립니다. SAM2의 Export와 C++는 실행하는 프롬프트 수가 달라 이 비교는 의미 분할 모델에 적용합니다.

## C++에서 실제 실행 조건 읽기

다음 예시는 하나의 스냅샷으로 실행 정보와 실제 결과를 함께 읽습니다. `RuntimeDetails()`는 진단할 때 호출합니다. OpenVINO로 열었다면 컴파일된 모델에서 스레드와 스트림을 읽습니다.

```cpp
const auto active = vision.Snapshot();
const int slot = 1;
const auto seg = active->InferSeg(roi, slot);
std::cout << active->segmenters.at(slot)->RuntimeDetails()
          << " roi=" << seg->roi_size.w << 'x' << seg->roi_size.h
          << " input=" << seg->model_input_size.w << 'x' << seg->model_input_size.h
          << " model_calls=" << seg->model_calls
          << " model_ms=" << seg->model_ms
          << " pre_ms=" << seg->preprocess_ms
          << " wait_ms=" << seg->request_wait_ms
          << " post_ms=" << seg->postprocess_ms << '\n';
```

패치 모델에서는 `model_calls`가 한 판정 영역에서 호출된 타일 수입니다. 단일 입력은 1이고, SAM2는 인코더와 실제 실행한 디코더 호출을 합합니다. 새 C++ 예제를 비교 도구에 지정하면 같은 값이 `standalone_cpp`에 기록됩니다.
