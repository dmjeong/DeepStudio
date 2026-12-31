# DeepStudio WPF Windows 설치

**4.3.0v** 설치 파일은 `DeepStudio-WPF-Setup-4.3.0v-x64.exe`입니다. 시작 메뉴와 앱 상단에는 `DeepStudio WPF 4.3.0v`로 표시됩니다. Windows 설치 버전과 설치 폴더 이름에서는 맨 뒤의 `v`만 제외합니다.

빌드 번호에 맞는 `DeepStudio-WPF-Setup-…-x64.exe` 파일을 실행합니다. 설치와 CPU 모드 실행에는 별도 Python·.NET·Docker 설치 및 네트워크가 필요 없습니다. Windows 11 x64와 16GB 메모리를 기준으로 제작했습니다. 프로젝트·모델 크기에 따라 추가 메모리와 저장공간이 필요합니다. 작업 데이터와 설치 캐시를 고려해 시스템 SSD 여유 공간을 확보하세요.

설치 후 시작 메뉴에서 해당 버전의 DeepStudio WPF를 엽니다. 프로그램과 전용 런타임은 사용자별 `%LOCALAPPDATA%\DeepStudio WPF\<버전>`에 설치됩니다. C++·C# 예제는 설치 폴더의 `Examples`에 있습니다. `.dvproj`를 연결 프로그램에서 WPF로 열 수 있으며 기존 기본 연결은 유지합니다.

새 버전은 기존 버전과 함께 설치합니다. 이전 버전으로 돌아갈 때는 Windows **설치된 앱** 또는 해당 Setup에서 새 버전만 제거하고 기존 시작 메뉴 항목을 실행합니다. 프로그램 제거 시 프로젝트 폴더, 사용자 가중치, 사용자 작업 기록은 보존합니다. 프로젝트는 설치 폴더 밖에 저장합니다. 빌드 검증에서 새 버전 설치·실행·제거 후 기존 버전 실행과 사용자가 생성한 파일의 보존을 확인합니다. CI에서는 동일한 앱 payload에 두 설치 버전을 부여해 설치 공존과 제거를 재현합니다.

## 설치본의 모델과 환경

- **VMamba**는 분류·객체 탐지·분할·이상 탐지에서 사용할 수 있습니다. Tiny·Small·Base의 사전학습 가중치는 모델 관리에서 준비합니다. IT에서 준비한 공식 가중치 파일도 가져올 수 있습니다. CNN + VSS ×2 (Studio)는 처음부터 학습하거나 같은 모델의 학습 체크포인트를 사용합니다.

- 기본 배포 빌드는 DINOv2-S, SAM2.1 Tiny, EfficientViT B1 공식 가중치를 포함합니다. 설치 폴더의 `model-assets.json`에서 포함 여부, SHA-256, 출처, 라이선스를 확인할 수 있습니다. 다른 기본 가중치는 첫 학습 또는 SAM2 라벨링 제안 시 [승인된 사내 가중치](Runtime.ko.md)에서 필요한 파일만 검증하고 사용자 폴더에 저장합니다. 설치본은 가중치를 인터넷에서 내려받지 않습니다. ASSET-05가 표시되면 `모델 관리 → 사전학습 가중치 → 가중치 가져오기`를 사용합니다. DINOv3는 모델별 약관에 따라 공식 파일을 직접 받은 뒤 `전이학습`에서 지정합니다.
- 이 패키지에는 CPU 학습·추론용 PyTorch와 ONNX Runtime, OpenVINO CPU 실행기, MLflow를 포함합니다. NVIDIA PC에서는 첫 실행에 별도 GPU 팩을 찾아 준비하고 실제 연산을 확인합니다. 생성형 VLM은 별도 전용 환경과 모델 파일이 필요합니다. [GPU 팩 준비와 오류별 수동 복구](Runtime.ko.md)를 참고하세요.
- 배포 파일 검토에는 `release-manifest.json`, 전용 Python의 `installed-packages.json`, `THIRD_PARTY_NOTICES.md`, 각 패키지 라이선스와 모델 사용 조건을 사용합니다. CI 아티팩트는 서명하기 전의 사내 검증 빌드입니다.

## 설치본 제작

Visual Studio의 Windows x64 C++ 도구와 .NET 11, WiX 5.0.2, Python 3.11 빌드 환경에서 저장소 루트 기준으로 실행합니다. 빌드 과정에서 필요한 의존성을 다운로드합니다. 기존 Python 압축 파일을 재사용하려면 `stage`에 `--python-archive`를 지정합니다. 사전학습 파일을 포함하려면 로컬 자산 폴더를 `--assets-dir`로 넘기고, `ASSET_LICENSES`에 있는 ID마다 `--approved-asset`을 지정합니다. 패키지는 배포처가 제공한 가중치 해시로 검증합니다.

```bat
python desktop\scripts\wpf_installer.py stage --output C:\dvs\payload
python desktop\scripts\wpf_installer.py build --payload C:\dvs\payload --output C:\dvs\setup
```

WiX 설치는 `dotnet tool install --global wix --version 5.0.2`를 사용합니다. 빌드 전 `wix extension add -g WixToolset.BootstrapperApplications.wixext/5.0.2`를 실행합니다. Microsoft Visual C++ 런타임은 Visual Studio의 x64 REDIST 폴더에서 가져오며 해당 배포 조건을 따릅니다.
