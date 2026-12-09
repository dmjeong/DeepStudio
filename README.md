# Deep Vision Studio

[Python 소스 구조](python/README.md) · [신규 모델 추가](docs/ADDING_A_MODEL.ko.md) · [태스크별 ONNX 내보내기와 C++·C# 예제](example/onnx/README.md)

[MLflow 학습 로그 분석 · 기존 U-Net Lite 두 실행 비교 예시](docs/RELEASE_31.35.md)

[암호화 모델 · CSV 자동 교체 · C++ OpenVINO 검사 예제](sample_data/SEG_CPP.md)

[분할 ONNX · C++ OpenVINO CPU/GPU 예제](example/cpp/segmentation/README.ko.md)

[VLM 학습 및 검사 · Ministral Instruct, Reasoning, Inkling 비교](docs/VLM_REVIEW.md)

[분할 교사 학습과 교사·학생 FP16 ONNX 배포](docs/SEGMENTATION_TEACHERS.md) · Mask2Former Swin-Small, SegFormer B2, DINOv2-Base

21.57에서 분류·객체 탐지·분할·이상검출 모델의 **학습 → 학습 이미지 → 원본 크기로 학습**을 지원합니다. [입력 조건과 배포 방법](docs/RELEASE_21.57.md)

17.90: [프로젝트 클래스 생성·Windows 배포](docs/RELEASE_17.90.md) — 등록한 클래스별 생성 기법 선택, 태스크에 맞는 이미지/정답 저장, EXE·설치 실행 검증. [패치 학습 그림·코드 설명](docs/PATCH_TRAINING_EXPLAINED.md).

16.90: [이미지 이름 변경·모델 패키지 복구](docs/RELEASE_16.90.md) — 정답 연결 복구 및 정답 동반 이름 변경; `timm` 등 누락 시 `gui/repair_model_runtime.bat`으로 PyTorch/CUDA·가중치 재설치 없이 보완.

16.89: [새 결함 형상 생성·PNG 저장](docs/RELEASE_16.89.md) — 균열 경로·가지, 이물 윤곽 생성; 크기·강도 범위 조절; 생성 사진과 정답을 새 파일로 개별/일괄 저장.

15.89: [회귀 오류 수정](docs/RELEASE_15.89.md) — EoMT 학습 마스크 좌표, 재개 화면, Windows·배포 검사 환경 수정.
[최신 분할·Dinomaly 모델과 증류](docs/MODERN_DENSE_MODELS.md) — EfficientViT B0/B1, SCTNet-S, EoMT, Dinomaly. FP32/INT8 ONNX·C++ 고정 타일·암호화·원본 비교·증강/패치 학습.

[SEG 가상 불량 사용법](docs/SEGMENTATION_SYNTHESIS.md) — crack·이물·shift·double·flip, 원본 크기 이미지와 정답 마스크, 검수 후 새 학습 프로젝트 저장.

로컬 환경에서 이미지 데이터 편집, 학습, 추론과 결과 검토를 수행하는 도구입니다.
이 저장소의 루트가 애플리케이션 소스 루트입니다.

## 태스크와 엔진

| 태스크 | 학습·추론 엔진 | 데이터 |
|---|---|---|
| 분류 | EfficientNet B0/B1, ResNet 18/50, ConvNeXt V1 Tiny, LibreYOLO MobileNetV4 Small/Medium, Custom CSP | 클래스별 이미지 폴더 |
| 시맨틱 분할 | SAM2 Hiera Tiny/Small/Base+/Large, DeepLab V3+ ResNet34, U-Net ResNet18, DINOv2 ViT-S/14 + Detail, Custom CSP | 이미지와 클래스 인덱스 마스크 |
| 박스 탐지 | Re-DETR v4 Small/Medium/Large, LibreYOLO9 Tiny, D-FINE Nano (COCO), Custom CSP | 정규화된 `class cx cy width height` 텍스트 |
| 이상 탐지 | PatchCore, Dinomaly DINOv2-S/14, Custom CSP 재구성 | 정상 이미지, 선택적 평가용 불량 이미지 |
| 회전 박스 | 데이터 편집·크롭만 지원 | 클래스와 네 꼭짓점의 정규화 좌표 |

회전 박스의 학습·모델 추론 엔진은 제공하지 않습니다. 지원하지 않는 저장된 학습 모드는
실행을 거부하며, 현재 엔진을 명시적으로 선택해야 합니다.

## 실행

### 탐지·LibreYOLO 분류 패치 학습 (12.84)

학습 화면의 **패치 학습**을 체크하고 **데이터 증강**에서 반전·회전·색상 변화를 편집한다.
탐지는 박스도 함께 자르며, 분류는 모든 패치를 합쳐 원본 한 장의 라벨로 학습한다.
새 기본 모델 D-FINE Nano / MobileNetV4 Medium과 C++ 패치 추론도 지원한다.
Python 실행자는 `gui/update_native_models.bat`으로 새 가중치를 준비할 수 있다.
[사용법·모델 선택·검증 범위](docs/native-patch-training.md)를 먼저 확인한다.

### LibreYOLO 분류의 전체 이미지 입력 (11.84)

- 기본 제공 MobileNetV4는 이미지 전체를 224×224로 크기 조정합니다. 종횡비는 바뀔 수 있지만,
  상하좌우를 자동으로 잘라 버리지 않습니다. 학습·검증·추론·Grad-CAM과 ONNX/C++가 같은 전처리를 사용합니다.
- 추론 화면의 **원본 전체**는 저장된 크롭도 해제합니다. **모델 설정 / JSON 설정**에서는 사용자가
  지정한 ROI만 자르며, Grad-CAM은 검사한 원본 위치에 표시합니다. 히트맵이 전체 시야를 대상으로 하더라도
  모델이 중요하게 본 위치에만 강하게 표시됩니다.
- 기존 `.pt`는 다시 학습하지 않아도 로드됩니다. 다만 중앙만 보던 이전 버전과 입력 범위가 달라져
  점수·판정이 달라질 수 있으므로 검사 이미지로 확인하세요. 가장자리 정보까지 학습시키려면 기존 가중치로
  **추가 학습**을 하세요. 구형 체크포인트의 **중단 재개**는 전처리와 이전 best 지표가 달라 허용하지 않습니다.
- 새 best/last에는 전체 입력 정책과 지정 ROI를 저장하며 ONNX JSON에도 기록합니다.
  C++에는 함께 내보낸 `.onnx`와 `.json`을 사용하세요.

### DINOv2 세그멘테이션 (10.57)

- **Segmentation → DINOv2 ViT-S/14 + Detail**을 선택합니다. 기본 입력은 392×392,
  흑백 1채널과 RGB 3채널을 지원합니다. 이미지 안의 영역에 클래스를 라벨링합니다.
- `LVD-142M 가중치로 시작`은 Meta의 공식 사전학습 **백본**을 사용합니다.
  픽셀별 분할 헤드는 사용자 마스크로 학습해야 하며, 즉시 불량을 찾는 완성 모델이 아닙니다.
  처음에는 백본 고정으로 헤드/세부 경로를 학습하고, 필요하면 전체 미세조정합니다.
  결함 픽셀이 적으면 `클래스 가중치 balanced`와 `CE + Dice`를 함께 비교하세요.
  짧은 학습에서 배경만 나오는지 반드시 클래스별 결과로 확인합니다.
- `build.bat`/`build.bat setup gpu`와 `prepare_model_weights.bat segment`에 가중치가 포함됩니다.
  Python 사용자 개별 준비: `python python/prepare_builtin_assets.py --only dinov2_vits14`.
  수동 파일 위치: `gui/builtin_assets/dinov2/dinov2_vits14_pretrain.pth`.
  공식 SHA256을 검사하므로 이름만 바꾼 다른 가중치는 사용할 수 없습니다.
- 기존 `.pt` 학습/추론, `.onnx + .json` 및 암호화 내보내기를 사용합니다. 내보낸 공간 크기는
  고정이며 동적 배치만 선택 가능합니다. C++/C#에서는 기존 segmentation 로더를 사용합니다.
- 패치 특징과 함께 원본 해상도의 CNN 세부 경로를 사용합니다. 앱에서 입력 이미지를
  축소하면 작은 결함이 없어질 수 있으므로, 미세 결함에는 충분한 입력 크기 또는 ROI를 사용하세요.
  입력 크기를 늘리면 Transformer 연산량/메모리 사용량도 커집니다. CPU 전체 20ms는 보장하지 않습니다.
- 코드/기본 가중치 Apache-2.0. [출처·라이선스](THIRD_PARTY_NOTICES.md),
  [구현·검증 보고서](docs/04-report/dinov2-segmentation.report.md).

실제 공개 가중치 기능/속도 재검사:
```bat
python tools/dinov2_segmentation_smoke.py --weights gui/builtin_assets/dinov2/dinov2_vits14_pretrain.pth --report dinov2-smoke.json
```
이 도구는 합성 데이터로 학습/복원/ONNX/암호화를 검증하고 메모리 입력 기준 CPU 시간을
기록합니다. 실제 공정의 정확도 평가를 대신하지 않습니다.

[C++17 / C# ONNX 실행·자동 테스트 예제](example/README.md)는 `example/`에서 제공한다.

[암호화 ONNX 내보내기와 C++/C# 로드](example/ENCRYPTED_MODELS.md): 전 태스크의 모델과
배포 설정을 함께 암호화하고, 프로그램 시작 때 메모리에서 한 번만 복호화한다.

`build.bat`은 기본 모델의 런타임과 사전학습 가중치를 모두 받은 뒤 EXE에 포함한다.
NVIDIA GPU가 있는 PC에서는 드라이버에 맞는 CUDA PyTorch를 자동 설치하고 실제 GPU
합성곱과 역전파를 확인한 뒤 빌드한다. GPU 학습을 반드시 요구하려면 `gui\build.bat gpu`,
CPU 전용 빌드는 `gui\build.bat cpu`를 사용한다. 학습 화면의 `자동 (GPU 우선)` 또는
GPU 이름을 선택하면 EfficientNet을 포함한 기본 모델 학습이 CUDA에서 실행된다.
CUDA 학습에서는 pinned memory, 지속 worker, batch prefetch와 제한된 이미지 디코딩
캐시를 자동 적용한다. 학습 로그의 `workers`, `pin_memory`, `persistent/prefetch` 값으로
실제 데이터 공급 설정을 확인할 수 있다.
EfficientNet B0/B1, ResNet, ConvNeXt, DeepLab V3+, U-Net, DINOv2, PatchCore 백본, LibreYOLO,
Re-DETR v4, SAM2 Hiera Tiny/Small/Base+/Large는 앱 실행 중 별도 다운로드를 하지 않는다.
SAM2는 Settings에서 받거나 프로젝트에 적용하지 않는다. 분할 프로젝트에서 Hiera 변형을
선택하면 기본 제공 가중치로 prompt mask 미세조정을 실행할 수 있다. 학습 결과는 같은
Hiera 변형의 ONNX Export에 자동 연결되고, 새 프로젝트에서는 번들 공식 checkpoint가
내보내기 소스가 된다. Docker `.dvmodel`은 이 목록 밖에 추가하는 사용자 모델 전용이다.

데이터셋 이미지를 열면 검출 박스와 분할 마스크를 직접 그릴 수 있다. Qt에서는
이미지 선택 후 **데이터 티칭 / 정답 그리기**, 브라우저에서는 이미지 클릭으로 연다.
[새 라벨링 작업실 사용법](docs/ANNOTATION_WORKSPACE.ko.md)과 [9.23 검증 기록](docs/RELEASE_9.23.md)을 참고한다.

Python 3.11 환경에서 이 폴더로 이동합니다.

```sh
python -m pip install -r gui/requirements.txt
python python/prepare_builtin_assets.py
python gui/main.py
```

Windows에서 처음 준비할 때는 `gui\build.bat setup gpu`를 실행하면 GPU 런타임과
전체 기본 가중치를 준비하고 끝납니다(EXE 생성 없음). 이미 Python으로 실행 중인데
가중치가 없다고 나오면 `gui\prepare_model_weights.bat`을 실행하세요.
세그멘테이션만 복구하려면 `gui\build.bat weights segment`로 U-Net의 ResNet18,
DeepLab의 ResNet34, SAM2 Tiny/Small/Base+/Large를 한 번에 받습니다.
정상 파일은 재다운로드하지 않습니다. `gui\build.bat weights check`는 다운로드 없이 검사합니다.
저장 위치는 앱과 동일한 `gui/builtin_assets`이며 `DVS_BUILTIN_ASSETS_DIR`를 설정했다면
그 경로를 사용합니다. 공식 SAM2 수동 파일도 SHA256이 일치하면 manifest 없이 인식합니다.
환경변수에는 절대 경로를 권장합니다. 상대 경로는 Python 실행 시 저장소 루트,
EXE에서는 실행파일 폴더를 기준으로 해석하므로 실행한 작업 폴더에 영향을 받지 않습니다.

빌드 환경이 이미 준비된 Windows PC에서 소스 변경을 확인할 때는 저장소 폴더에서
다음과 같이 실행합니다. `build.bat`으로 EXE를 다시 만들 필요는 없습니다.

```bat
git pull --ff-only
python gui\main.py
```

`python`은 기존 빌드에 사용한 가상환경의 실행 파일이어야 합니다. 이미 만들어진 EXE에는
소스 업데이트가 적용되지 않으므로 위 명령으로 소스 버전을 실행합니다.

로컬 웹 UI는 Windows에서 `start_web.bat`, 다른 환경에서 `python start_web.py`로
실행합니다. [로컬 웹 안내](docs/LOCAL_WEB.md). 설치/공식 초기 가중치 취득에는 네트워크가
필요할 수 있지만 사용자 학습 이미지와 모델을 외부로 업로드하는 절차는 없습니다.
새 프로젝트 확장자는 `.dvproj`이며 프로젝트 내용은 JSON입니다.

## 코드 구성

- `gui/`: Qt 데스크톱 화면과 공통 학습·추론 엔진
- `python/`에는 데이터셋, 학습, 모델 구조, 데이터 생성, VLM, ONNX 내보내기와 추론 실행기를 역할별로 둡니다. [폴더·진입점 안내](python/README.md)
- `web/`, `webapp/`: React UI와 로컬 FastAPI 작업 관리자
- `cpp/`: C++17 `VisionInference`, `ClassificationWorker`, 고정 C ABI `vision_runtime`, CPU 벤치마크
- `sdk/csharp/`, `sdk/cpp/`: C ABI SafeHandle 래퍼와 C++17 사용 예
- `model_runtime/`, `tools/build_model_pack.py`, `tools/install_model_pack.py`: 오프라인 `.dvmodel` 팩 생성·검증·원자 설치
- `packaging/model-pack-template/`: 호스트 Python import 없이 DVW1를 말하는 Docker 모델 팩 템플릿
- `tools/`, `tests/`: 검증·배포 도구 및 회귀 검사

## EfficientNet CPU와 C++17

CPU 자동 모드는 수치 검증을 통과한 ONNX 세션을 사용합니다. ONNX 준비에 실패하면
기존 PyTorch로 계속 추론하고 실제 엔진과 실패 사유를 표시합니다. 명시적 ONNX
내보내기는 검증에 실패한 모델을 배포하지 않습니다. Grad-CAM은 별도로 측정합니다.

EfficientNet의 최적화·원본 그래프가 기본 실행 설정에서 검증에 실패하면 ONNX Runtime
실행 최적화를 줄이거나 끄고 모든 입력을 다시 검증합니다. 통과한 설정은 모델 옆 JSON에
저장하며 Python·C++·C# SDK에서 그대로 읽습니다. 이 배포 설정(schema 6)은 0.06 이상의
SDK가 필요합니다. 스레드 수를 따로 지정하지 않으면 JSON의 검증 설정을 사용합니다.
최적화를 끄면 속도가 달라질 수 있으므로 대상 PC에서 시간을 다시 측정해야 합니다.

모든 실행 설정이 실패하면 추가 수치 진단을 실행합니다.
실패한 입력으로 ONNX Runtime 최적화·스레드 설정, PyTorch FP32/FP64,
중간 레이어 출력을 비교하고 오류창에 `수치 진단:`을 표시합니다. 상세 결과는 출력 경로의
`*.export-error.json`에 기록합니다. 모델·이미지·중간 출력 배열을 전송하지 않으며,
진단은 허용 오차를 완화하거나 재학습 필요성을 확정하지 않습니다.

```sh
python tools/cpu_benchmark.py --weights model.pt --images images --runtime auto --threads 4 --output cpu-results
```

기본 ResNet/ConvNeXt/DeepLab/U-Net 어댑터의 학습 코드는 [train_builtin.py](python/train/train_builtin.py)에 있습니다.
이 스크립트는 기존 이미지·마스크 loader를 사용하고 `builtin` backend checkpoint를 저장한다.
가중치 다운로드는 수행하지 않는다.

Settings에서 사용자가 추가한 Docker 모델은 설치된 `.dvmodel`의 검증된 경로를 프로젝트에
저장한 뒤 `pack_train`·`pack_infer`·`pack_export` DVW1 작업으로 실행한다. 기본 제공 모델은
이 경로를 쓰지 않으며, 일반 Custom CSP 학습기로 다른 모델 ID를 자동 대체하지 않는다.

새 컨테이너 모델은 [Docker 모델 팩 템플릿](packaging/model-pack-template/README.ko.md)을 복사해
`manifest.json`의 digest와 입출력 계약을 고정하고, worker의 `prepare`·`train`·`infer`·`export`를
구현한다. 개발 팩은 `--allow-unsigned`로만 만들 수 있고, 출시 팩은 third-party 고지와 서명을
통과해야 한다.

C++ 공개 헤더는 `vision_inference.h`, 클래스는 `VisionInference`, 정적 라이브러리는
`vision_inference`입니다. 모델과 작업자는 초기화 후 재사용합니다.

- [C++17 빌드와 사용](docs/EFFICIENTNET_CPP17.md)
- [ONNX CPU 설정 비교](docs/EFFICIENTNET_ONNX_OPTIMIZATION.md)
- [실제 추론 버튼의 측정 범위](docs/EFFICIENTNET_GUI_ONNX.md)
- [EfficientNet 모델 및 학습](docs/EFFICIENTNET.md)
- [제품 완료 기준과 검증 게이트](docs/PRODUCT_DELIVERY_GATES.md)
- [SAM2.1 Hiera Tiny 공식 ONNX 검증 기록](docs/verification/sam2.1-tiny-onnx-20260920.md)
- [입력 영역](docs/INFERENCE_REGION.md)
- [회전 박스 데이터 편집](docs/OBB.md)

Windows/i7의 8 ms 달성 여부는 해당 장비에서 검증해야 합니다. 다른 장비에서 측정한
숫자를 보장으로 사용하지 않습니다.

## 검증

```sh
python -m pytest tests -q
cd web
npm ci
npm test
npm run build
```

데스크톱 실행에는 Qt 의존성이 필요합니다. C++17 Release/CTest 절차는 위 C++ 안내에
있습니다. 경로/API 이름 정리의 범위와 검증 결과는 [정리 보고서](docs/04-report/studio-cleanup.report.md)를 참고하세요.

## 다음 배포판 설계

기본 모델 카탈로그, Docker 확장 모델, C++17/C# ONNX SDK와 단일 Windows 설치 EXE의 설계 및 기반 계약을 구현 중입니다.
현재 SDK는 EfficientNet B0/B1 분류와 Custom 분류·탐지·재구성 anomaly·semantic 배포 경로를 검증하고,
고정 memory-bank를 포함해 export한 PatchCore anomaly의 score/map도 C ABI로 읽습니다. Re-DETR v4는
`pred_boxes`/`pred_logits` 두 출력 계약과 C++17/C ABI 디코더를 검증했으며, 실제 Small/Medium/Large
checkpoint의 ONNX 수치·Windows 인수 검증은 남아 있습니다. SAM2 image prompt 경로는 native
worker와 encoder/decoder ONNX export에 연결되어 있고, video memory-state 경로는 아직 지원하지 않습니다.
기본 제공 대상의 Windows 실기 검증 결과는 변형별로 계속 관리합니다.
아래 문서는 구현 목표이며 위의 현재 지원 기능과 구분합니다.

- [기본 모델 목록과 지원 판정](docs/01-plan/features/model-catalog.md)
- [개정 계획](docs/01-plan/features/model-packs-windows-distribution.plan.md)
- [상세 설계](docs/02-design/features/model-packs-windows-distribution.design.md)
- [설치파일에 동봉할 README·최소사양 초안](packaging/windows/README.ko.md)
- [Third-party 고지와 가중치 배포 원칙](THIRD_PARTY_NOTICES.md)

최소사양은 UI/CPU 추론, GPU 학습, Docker 확장으로 구분하며 모델별 실측 후 확정합니다.
현재 초안은 RAM16GB/CPU 실행, RAM32GB·VRAM12GB/GPU 학습을 검증 기준으로 제시하며,
모든 모델·해상도의 실행 보장을 뜻하지 않습니다.

### 세그멘테이션 첫 클래스 / 자동 배경

배경은 자동 예약되며 라벨 없는 이미지는 배경으로 학습합니다. 기존 프로젝트의 첫 클래스 복구 방법과 마스크 규칙은 [사용 안내](docs/SEGMENTATION_BACKGROUND.ko.md)를 참고하세요.
