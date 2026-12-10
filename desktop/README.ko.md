# DeepStudio WPF

Visual Studio 2026에서 `desktop/DeepStudio.slnx`를 열어 개발합니다. 현재 기준 SDK는 .NET 11.0.101입니다. [이식 계획](../docs/01-plan/features/wpf-migration.ko.md)

개발 PC에서 저장소의 기존 Python 환경을 준비한 뒤 `DEEPSTUDIO_PYTHON`을 해당 환경의 `python.exe` 전체 경로로 지정합니다. 앱은 저장소 내부에서 실행할 때 엔진 루트를 자동으로 찾습니다. 게시 폴더 등 다른 위치에서 실행할 때는 `DEEPSTUDIO_ROOT`에 저장소의 전체 경로를 지정합니다. 실행 중 프로젝트를 열면 WPF가 기존 엔진에서 프로젝트와 모델 카탈로그를 읽습니다.

```bat
set "DEEPSTUDIO_PYTHON=C:\DeepStudio\.venv\Scripts\python.exe"
set "DEEPSTUDIO_ROOT=C:\DeepStudio"
cd /d "%DEEPSTUDIO_ROOT%\desktop"
dotnet run --project src\DeepStudio.App -c Release
```

Windows에서 WPF 시작 시험을 실행할 때는 `DeepStudio.App.exe --smoke-test`를 사용합니다. `DEEPSTUDIO_SMOKE_LOG` 환경 변수에 파일 경로를 지정하면 연결 성공 또는 오류가 기록됩니다. [Windows 검증 워크플로](../.github/workflows/wpf.yml)

## 분할 학습과 배포

1. 기존 분할 프로젝트를 열거나 새 분할 프로젝트를 만듭니다. 새 프로젝트에는 `data/images/train`, `data/images/val`의 원본과 `data/masks/train`, `data/masks/val`의 같은 파일명 PNG 마스크가 필요합니다.
2. **학습**에서 U-Net Lite와 장치·에폭·배치·입력 크기를 확인하고 시작합니다. 분류·탐지·분할·이상검출 프로젝트에서 기존 엔진이 제공하는 모델과 모드를 선택할 수 있습니다. 가중치가 필요한 모드는 파일명과 위치를 확인합니다. 패치·원본 크기·교사 모델은 지원 조합에서 표시합니다.
3. **추론**에서 영상 한 장을 선택합니다. 프로젝트의 Best 체크포인트로 추론하고 판정·픽셀 수·시간·미리보기를 표시합니다.
4. **내보내기**에서 ONNX FP32나 암호화 모델을 선택합니다. 암호화 작업에는 32바이트 키 파일이 필요합니다. 새 키 생성 버튼으로 만들 수 있고, 배포할 때는 키와 `.dvsenc`를 현장 로더에 지정합니다. [분할 SDK 예제](../example/cpp/segmentation/README.ko.md)

`python desktop\scripts\wpf.py smoke-e2e --exe <게시한-exe> --log <로그파일>`은 합성 데이터로 학습·추론·내보내기를 실행합니다. 암호화·평문 FP32 모델의 ORT 출력도 비교합니다.

## 분할 정답 편집

**분할 라벨링**에서 Train·Validation·Test를 고르고 `이미지 가져오기`로 원본을 복사합니다. 목록에서 편집할 이미지를 선택합니다. 오른쪽 목록에서 영역 클래스를 정한 다음 브러시로 그립니다. 지우개로 칠한 픽셀은 배경으로 저장됩니다. 확대·스크롤 상태에서도 원본 픽셀 기준으로 기록합니다. 캔버스에서 Ctrl+Z, Ctrl+Y, Ctrl+S를 사용할 수 있습니다. 기존 ignore 픽셀과 잠긴 영역은 보호됩니다.

## CPU 정밀도 비교

**내보내기 → 정밀도 비교**에서 FP32 ONNX와 함께 나온 배포 JSON을 기준으로 선택합니다. 시험 이미지 폴더, ORT 또는 OpenVINO CPU 실행기, 스레드 수를 지정합니다. FP16·INT8·RAMP에서 기존 배포 JSON을 지정하거나 지원 조합에서 비교용 모델을 생성할 수 있습니다. 생성형 RAMP에는 시험 이미지와 별도의 보정 이미지가 필요합니다. 정답 마스크 폴더를 선택하면 분할 IoU도 표시하고, 분류는 클래스별로 정리된 시험 이미지의 정답을 사용합니다.

측정에는 모델과 전·후처리 전체 시간이 함께 남습니다. 단계 시간이 초과된 후보는 실패 사유를 표시합니다. HTML 보고서는 기준 배포 JSON과 같은 폴더에 생깁니다.
