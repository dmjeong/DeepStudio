# 위치 정렬을 C++ 검사 루프에 넣기

한 장에 칩 한 개가 들어오는 고정 크기 ROI용입니다. WPF **위치 정렬**에서 기준점 순서를 통일해 학습하고 FP32를 내보냅니다. 같은 칩이라도 배율과 ROI 크기를 바꾸면 훈련한 좌표계가 달라집니다. 모델은 병진과 회전을 추정합니다. 배율, 원근과 렌즈 왜곡을 보정하지 않습니다.

## 프로젝트에 넣는 파일

| DeepStudio 저장소 기준 | 검사 프로젝트 기준 |
|---|---|
| `example/cpp/aligner.h`, `model_crypto.h`, `model_package.h` | `onnx\include\`에 세 파일을 나란히 복사 |
| `example/cpp/nlohmann/json.hpp` | `onnx\include\nlohmann\json.hpp` |
| 기존 분류용 ONNX Runtime x64 SDK | 동일 버전 헤더, `onnxruntime.lib`와 실행 파일 옆 `onnxruntime.dll` 사용 |
| `example/cpp/with_evision/alignment.cpp` | 독립 실행 예제에만 추가. 기존 솔루션에 main이 있으면 빌드에서 제외 |
| WPF에서 생성한 `fp32.dvsenc` | 모델 폴더, 키는 별도로 접근을 제한한 경로에 보관 |
| 평문으로 내보낸 경우 `fp32.json`과 `fp32.onnx` | 두 파일을 같은 폴더에 두고 JSON 경로를 생성자에 전달 |

Visual Studio 2017 15.9 x64 Release, C++17 기준입니다. 기존 분류와 동일한 v141 호환 ORT 헤더를 사용합니다. Windows 암호화에 쓰는 `bcrypt.lib`는 시스템 SDK에 포함되어 있습니다. OpenCV, OpenVINO와 별도 DeepStudio DLL은 필요 없습니다. 기존 통합 헤더 `deepstudio.h`를 쓴다면 같은 폴더에 `aligner.h`가 있을 때 포함됩니다.

5.0.1v에서는 **aligner.h도 교체**하세요. Python과 C++이 같은 보간 연산을 사용하며, 내보내기에서 검증을 통과한 ONNX Runtime 최적화 단계가 JSON과 암호화 패키지에 저장됩니다. 이전 5.0.0v 출력이라면 기존 best.pt에서 다시 내보낸 뒤 Test 좌표와 보류를 대조하세요. PC나 스레드 수가 달라져도 현장 허용 오차를 만족하는지 확인해야 합니다.

## 프로그램 시작과 검사 루프

```cpp
#include "aligner.h"
#include <memory>
#include <iostream>

class ChipAlignment {
    std::unique_ptr<Deepstudio::Aligner> model;
public:
    void Initialize() { // 작업 스레드 시작 전에 한 번만 호출
        model = std::make_unique<Deepstudio::Aligner>(
            LR"(D:\inspection\models\fp32.dvsenc)",
            LR"(D:\inspection\keys\model.key)", 1);
    }

    Deepstudio::AlignmentResult Inspect(EROIBW8& roi) const {
        if (!model) throw std::logic_error("Initialize alignment before inspection");
        return model->InferBW8(roi.GetImagePtr(0, 0),
                               roi.GetWidth(), roi.GetHeight(), roi.GetRowPitch());
    }
};

void InspectOne(ChipAlignment& model, EROIBW8& roi) {
    const auto r = model.Inspect(roi);
    for (size_t i = 0; i < r.points.size(); ++i) {
        const auto& p = r.points[i];
        std::cout << "P" << i+1 << " x=" << p.x << " y=" << p.y
                  << " score=" << p.score << " used=" << p.inlier << "\n";
    }
    if (!r.accepted) {
        std::cout << "HOLD\n";
        return; // 보정값 사용 금지
    }
    std::cout << "dx=" << r.dx << " dy=" << r.dy
              << " deg=" << r.angle << " rms=" << r.rmse << "\n";
}
```

위 코드 앞에 기존 eVision ROI 선언 헤더를 포함하세요. BW8은 1픽셀 1바이트입니다. 컬러 BGR24 버퍼는 `InferBGR(pixels, width, height, rowPitchBytes)`를 사용하세요. 행 간격은 바이트 단위입니다. 평문 모델은 `Deepstudio::Aligner model(LR"(D:\inspection\models\fp32.json)", {}, 1);`로 열 수 있습니다.

생성 시 한 번 워밍업합니다. 마지막 인자는 ONNX Runtime의 연산 스레드 수입니다. OpenMP 루프에서는 같은 모델을 여러 호출이 공유하고 각 결과는 별도 인덱스에 저장하세요. 호출이 끝나기 전에 모델이나 버퍼를 교체하지 마세요. 예외는 루프 안에서 처리하세요.

## 결과와 적용 방향

- 점의 단위는 원본 ROI 픽셀입니다. 좌상단 모서리가 (0, 0), 첫 픽셀 중심은 (0.5, 0.5)입니다. ROI가 큰 영상의 일부라면 전체 좌표에는 ROI 원점을 더합니다.
- `dx`, `dy`는 기준점 전체의 중심이 이동한 거리입니다. 오른쪽과 아래가 양수이고 `angle`은 시계 방향이 양수인 각도(도)입니다.
- `matrix`는 기준에서 검사로, `inverse`는 검사에서 기준으로 옮기는 행 우선 2×3 행렬입니다. x′ = m[0]·x + m[1]·y + m[2], y′ = m[3]·x + m[4]·y + m[5]입니다.
- 대상과 각 점의 점수를 확인하고 허용 잔차 안에 드는 점이 3개 이상이면서 전체의 75% 이상이어야 합니다. 5개면 최소 4개입니다. `rmse`는 채택된 점들의 잔차입니다. 점이 모두 같은 방향으로 잘못 이동해도 잔차가 작을 수 있으므로 현장 허용 오차는 정답이 있는 Test 결과로 정하세요.

## eVision 없이 실행하기

[완전한 실행 예제](with_evision/alignment.cpp)는 인자가 없습니다. 입력 크기를 학습 영상에 맞추고 실행 작업 폴더에 암호화 모델과 키, 헤더 없는 BW8 버퍼 `roi.bw8`를 둡니다. 예제의 기본 버퍼 크기는 224×192바이트입니다. 실행 파일이 있는 폴더와 디버거의 작업 폴더가 다를 수 있습니다. CMake 대상은 `evision_alignment_example`입니다.
