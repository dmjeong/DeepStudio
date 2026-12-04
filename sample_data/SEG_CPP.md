# 기존 CSeVision에 분할 검사 추가하기

예제는 TOP 카메라의 분류에 CSV 0번, 분할에 1번을 사용합니다. 아래 링크는 기존 솔루션의 `onnx/include/classifier.h` 옆에 추가할 파일과 검사 코드입니다.

## 솔루션에 넣을 파일

| 저장소 원본 | 기존 솔루션의 대상 | 적용 방법 |
| --- | --- | --- |
| [sample_data/ex.h](ex.h) | 기존 `CSeVision` 선언 헤더 | include와 멤버 선언·템플릿을 병합하고 기존 모델 관련 선언은 교체 |
| [sample_data/ex.cpp](ex.cpp) | 기존 `CSeVision` 구현 .cpp | 같은 이름의 기존 함수는 교체하고 새 구현을 추가. 첫 include는 실제 클래스 헤더 이름에 맞춤 |
| [example/cpp/deepstudio.h](../example/cpp/deepstudio.h) | `onnx/include/deepstudio.h` | 추가 |
| [example/cpp/with_evision/csv_model_manager.h](../example/cpp/with_evision/csv_model_manager.h) | `onnx/include/csv_model_manager.h` | 기존 파일 교체 |
| [model_package.h](../example/cpp/model_package.h) | `onnx/include/model_package.h` | 새로 추가. 분류와 분할이 함께 쓰는 암호화 파일 리더 |
| [model_crypto.h](../example/cpp/model_crypto.h) | `onnx/include/model_crypto.h` | 기존 파일 교체. 위 헤더와 같은 폴더에 배치 |
| [segmenter.h](../example/cpp/segmentation/segmenter.h) | `onnx/include/segmentation/segmenter.h` | 추가 |
| [seg_openvino.h](../example/cpp/segmentation/seg_openvino.h) | `onnx/include/segmentation/seg_openvino.h` | 추가 |
| [seg_pixels.h](../example/cpp/segmentation/seg_pixels.h) | `onnx/include/segmentation/seg_pixels.h` | 추가 |
| [evision_inspection.h](../example/cpp/segmentation/evision_inspection.h) | `onnx/include/segmentation/evision_inspection.h` | 단독 eVision 래퍼를 쓸 때 추가 |
| [sample_data/models.csv](models.csv) | `D:\SVM\CLT\BIN\models.csv` | 실제 운용할 행을 반영 |

기존 `onnx/include`를 추가 포함 디렉터리로 사용합니다. 그 안의 BW8용 `classifier.h`, `bw8_preprocess.h`, `csv_model_watcher.h`, `nlohmann/json.hpp`와 기존 분류기 설정은 그대로 사용합니다. 새 `deepstudio.h`는 이 배치를 자동으로 인식합니다. VS2017에서는 x64, v141(15.9), C++17, `/Zc:noexceptTypes`, `/openmp`로 빌드합니다.

분할에는 Intel OpenVINO x64 런타임이 필요합니다. VS의 추가 포함 디렉터리에 SDK의 `runtime/include`를 넣으세요. 검사 EXE 옆에는 같은 버전의 `openvino_c.dll`, `openvino.dll`, `openvino_onnx_frontend.dll`, 예제에서 지정한 CPU용 `openvino_intel_cpu_plugin.dll`, 해당 런타임의 `tbb*.dll`을 둡니다. 이미 이 DLL들을 별도 폴더에 모았다면 `DVS_OPENVINO_BIN`으로 그 폴더를 지정할 수 있습니다.

## 모델 파일 배치와 교체

| 파일 (`D:\SVM\CLT\BIN\` 기준) | 내용 |
| --- | --- |
| `models.csv` | `index,camtype,task,name` 네 열. `name`은 모델 파일명 |
| `sevision_ai_261126_16H.dvsenc` | 암호화한 분류 모델 (0번) |
| `sevision_seg_261126_16H.dvsenc` | 암호화한 분할 모델 (1번) |
| `sevision_ai.key` | 두 모델을 내보낼 때 선택한 공통 키. 경로는 `InitializeModel`의 세 번째 인자 |

학습툴의 ONNX 내보내기에서 **모델·설정 암호화 → 기존 키 선택**을 눌러 두 모델에 같은 키 파일을 지정하세요. 기존 분할 JSON·ONNX를 이미 보유했다면 `tools/model_encrypt.py`로 같은 키를 지정해 묶을 수 있습니다. 기존 평문 분할도 CSV의 분할 행에 JSON 파일명을 넣고 JSON이 가리키는 ONNX를 같이 두면 사용할 수 있습니다.

분할 모델을 교체할 때는 먼저 새 파일(예: `sevision_seg_261126_17H.dvsenc`) 복사를 끝낸 다음 CSV의 1번 행을 그 파일명으로 바꾸세요. 감시 스레드는 인증과 워밍업이 성공하면 새 모델을 게시합니다. 실행 중에 모델 종류·번호·카메라·파일명의 접두어를 바꾸려면 재시작해야 합니다.

## 기존 코드에서 호출할 위치

아래 `vision`은 솔루션이 이미 보유한 `CSeVision` 객체입니다.

| 시점 | 호출 | 검사에 쓰는 모델 |
| --- | --- | --- |
| 프로그램 시작 | `vision.InitializeModel(csv, modelDirectory, keyFile, error)` | CSV에 지정한 각 모델을 로드하고 워밍업 |
| 기존 CSV 감시 스레드 | `vision.ChangeModel(error)` | 새 버전의 인증·워밍업이 끝나면 해당 슬롯 교체 |
| 기존 OpenMP 루프 안 | `vision.Infer(roi)`, `vision.InferSeg(roi)` | 각 호출 시점의 분류·분할 모델 |
| 트레이당 모델 버전 고정 | 루프 직전에 `ClassifierSnapshot(0)`, `SegmenterSnapshot(1)` | 루프 안에서 각 포인터의 `InferEvision(roi)` 호출 |

분할 예제의 `CPU, 4, 2`에서 4는 OpenVINO CPU 계산 스레드 수, 2는 한 모델에서 동시에 검사할 수 있는 ROI 요청 수입니다. `result->request_wait_ms`가 크면 마지막 값만 4로 바꾸고 같은 트레이 전체 처리 시간을 비교하세요.

1. **시작 시 한 번** 검사 스레드를 시작하기 전에 초기화합니다. 분할은 모델 입력 크기로 워밍업하므로 카메라 ROI를 준비할 필요가 없습니다.

   ```cpp
   const std::filesystem::path bin = LR"(D:\SVM\CLT\BIN)";
   std::string error;
   if (!vision.InitializeModel(bin / L"models.csv", bin, bin / L"sevision_ai.key", error))
       throw std::runtime_error(error);
   ```

2. **기존 감시 스레드**에서 주기마다 `vision.ChangeModel(error)`를 한 번 호출합니다. `error`는 스레드의 지역 변수로 두세요. 교체에 실패하면 오류를 기록하고 기존 모델로 검사를 계속합니다. 다음 호출에서 재시도합니다.

3. **트레이 검사**에서는 OpenMP 루프 직전에 모델을 한 번 가져옵니다. 아래 함수에 트레이의 슬롯 순서대로 `std::vector<EROIBW8*>`를 전달하면 같은 순서로 마스크가 돌아옵니다. 기존 OpenMP 루프에 병합할 때도 모델을 가져오는 줄은 루프 밖에 두세요.

   ```cpp
   #include "ex.h"  // 솔루션에서는 CSeVision을 선언한 헤더
   #include <cstddef>
   #include <exception>
   #include <stdexcept>
   #include <vector>

   template<class BW8Image>
   std::vector<Deepstudio::seg::Result> InspectTray(
       const CSeVision& vision, const std::vector<BW8Image*>& rois) {
       auto seg = vision.SegmenterSnapshot(1);
       std::vector<Deepstudio::seg::Result> results(rois.size());
       std::vector<std::exception_ptr> errors(rois.size());
       const auto count = static_cast<std::ptrdiff_t>(rois.size());
       #pragma omp parallel for schedule(static)
       for (std::ptrdiff_t i = 0; i < count; ++i) {
           try {
               if (!rois[i]) throw std::invalid_argument("Null tray ROI");
               results[i] = seg->InferEvision(*rois[i]);
           } catch (...) {
               errors[i] = std::current_exception();
           }
       }
       for (const auto& error : errors)
           if (error) std::rethrow_exception(error);
       return results;
   }
   ```

   예를 들어 `auto results = InspectTray(vision, rois);`를 호출한 뒤 `results[i]->mask[pixelY * results[i]->mask_stride_bytes + pixelX]`로 i번 ROI의 픽셀 클래스 번호를 읽습니다. ROI와 부모 영상은 추론이 끝날 때까지, 결과 객체는 마스크 사용이 끝날 때까지 보관하세요.

   분류도 루프 앞에서 `auto cls = vision.ClassifierSnapshot(0);`를 받아 각 슬롯에서 `cls->InferEvision(roi)`를 호출합니다. 이 방식으로 바꾸면 기존 `contexts` 할당과 `contexts.size()` 기반 작업자 수 제한을 제거할 수 있습니다. 기존 호출부의 `Infer(context, roi)`도 지원하며 내부에서 현재 분류기의 작업 버퍼를 사용합니다.

   트레이와 관계없는 **단일 ROI**는 `auto result = vision.InferSeg(roi);` 한 줄로 검사할 수 있습니다. 종료할 때는 감시·검사 스레드를 먼저 종료하고 `vision`을 해제하세요.

## 분할 판정 읽기

기존 OpenMP 루프에서 ROI 하나를 검사하는 코드입니다. 각 결과는 해당 호출이 소유합니다.

```cpp
auto seg = vision.InferSeg(roi);
bool ng = seg->has_defect;
std::string name = seg->class_name;
float scorePercent = 100.0f * seg->confidence;
```

검사 기준을 통과한 결함이 하나라도 있으면 NG입니다. 점수는 서로 붙은 결함 픽셀들이 해당 클래스로 예측된 확률의 평균입니다. 여러 결함이 있으면 가장 높은 점수의 클래스가 대표로 나옵니다. 동점이면 면적이 큰 결함, 면적도 같으면 마스크에서 먼저 만난 결함을 선택합니다. OK이면 클래스 번호는 0, 이름은 모델의 배경 이름, 결함 점수는 0입니다.

`seg->defects`에는 통과한 결함마다 `class_id`, `class_name`, `confidence`, `area`(원본 ROI 픽셀 수)가 들어 있습니다. 구형 모델에 클래스 이름이 없으면 `background`, `Class 1` 같은 이름으로 표시됩니다. 검사 프로그램은 `onnx/include/segmentation/`의 `segmenter.h`와 `seg_pixels.h`를 함께 교체하고 다시 빌드하세요.
