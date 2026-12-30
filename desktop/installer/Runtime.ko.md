# Windows 실행 환경 배포와 복구

## 검사 PC에서 하는 일

1. 회사에서 받은 폴더 안의 `DeepStudio-WPF-Setup-…-x64.exe`를 한 번 실행합니다. GPU가 있는 PC에서는 바로 옆의 `DeepStudio-GPU` 폴더도 보관합니다. 사용자가 Python, Git, Visual Studio, CUDA Toolkit을 설치할 필요는 없습니다.
2. 시작 메뉴의 **DeepStudio WPF**를 엽니다. 첫 실행은 Windows 장치 정보와 NVIDIA 드라이버를 확인합니다. GPU 환경이 필요하면 별도 폴더에 준비한 뒤 연결, 합성곱, 역전파, 옵티마이저 1회 갱신, 저장과 재로딩을 검사합니다. 이후 실행은 같은 설치본에서 확인한 환경을 재사용합니다.
3. 사내 GPU 팩 위치가 다르면 **GPU 환경 가져오기**에서 `DeepStudio-GPU` 폴더를 선택합니다. GPU 준비가 실패했을 때 CPU로 작업하려면 **CPU 환경 사용**을 직접 누릅니다. 기존 프로젝트의 GPU 지정값은 바꾸지 않습니다.
4. **시작 메뉴 → DeepStudio Repair → 연산 재검사**에서 GPU별 드라이버, 가용·전체 메모리, 실제 CUDA 버전과 검사 결과를 확인합니다. **진단 저장**은 로컬 텍스트 파일만 만듭니다. 파일 경로와 장치 정보가 포함될 수 있습니다.
5. 환경 변경은 다음 실행부터 적용합니다. 같은 설치본의 이전 CPU 또는 GPU 환경으로 돌아가려면 **이전 환경 복원**을 선택합니다. 진행 중인 학습은 사용 중인 실행 파일을 유지합니다.

## 복구 안내

| 화면 | 복구 방법 |
|---|---|
| ENV-01 | 다른 DeepStudio 창의 작업을 끝내고 모두 닫습니다. DeepStudio Repair의 **기본 환경 복구**로 누락된 전용 Python, VC++ DLL, 앱 파일을 다시 설치합니다. Windows Installer가 원본을 찾지 못하거나 손상된 파일이 남으면 원래 버전 Setup의 **Repair**를 사용합니다. 다른 폴더에서 DLL을 임의로 가져오지 마세요. |
| GPU-02 | **장치 관리자 → 디스플레이 어댑터**에서 NVIDIA 장치와 오류 코드를 확인합니다. IT가 승인한 해당 PC용 NVIDIA 드라이버를 관리자 권한으로 설치한 뒤 재부팅하고 **자동 설정 재시도**를 누릅니다. 자동 설치기가 시스템 드라이버를 임의로 변경하지 않습니다. |
| GPU-03 | 서명, SHA-256, CUDA 호환성 또는 GPU 연산 실패입니다. 진단 파일에서 실패 지점을 확인하고 동일 버전의 승인 팩으로 **GPU 환경 가져오기**를 실행합니다. 실패하면 기존 선택을 유지합니다. |
| NET-04 | 표시된 누락 파일을 IT에 요청합니다. 공유 경로에 연결할 수 없으면 승인 팩 전체를 로컬로 복사해 선택합니다. 검사 PC는 GPU 팩을 받기 위해 인터넷에 접속하지 않습니다. |
| DISK-06 | 설치 드라이브에 표시된 필요 용량을 확보하고 재시도합니다. 사용 중인 런타임, 프로젝트, 가중치와 실험 기록은 삭제하지 마세요. 이전 **앱 버전**을 완전히 제거한 뒤 해당 버전에 연결된 작업이 없을 때만 그 버전의 Accelerators 하위 폴더를 정리할 수 있습니다. |

## IT 배포 절차

빌드 PC에서 Python 3.11 x64로 아래 명령을 실행합니다. CUDA 12.8용 Windows GPU 휠 두 개만 별도 폴더에 준비합니다. 설치기 자체에는 CPU 환경과 앱 로컬 VC++ 런타임을 포함합니다. 사내 라이선스와 재배포 승인은 배포 전 별도로 확인합니다.

```bat
python -m pip download --no-deps --only-binary=:all: --platform win_amd64 --python-version 311 --implementation cp --abi cp311 --dest C:\dvs\setup\DeepStudio-GPU --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0+cu128 torchvision==0.23.0+cu128
```

- 표준 빌드는 [PyTorch Windows 버전 조합](https://pytorch.org/get-started/previous-versions/)의 [torch](https://download.pytorch.org/whl/cu128/torch/)와 [torchvision](https://download.pytorch.org/whl/cu128/torchvision/)에서 지정한 파일명과 SHA-256만 허용합니다. 해당 고정값은 `desktop/scripts/wpf_runtime.py`의 `PINS`에 있습니다. SHA-256 검사는 발행자 서명과 별개의 확인 절차입니다.
- **사내 서명 필수 빌드**에서는 별도로 관리하는 Ed25519 PEM 키 쌍을 사용합니다. 빌드 PC에서 아래 첫 명령으로 지정된 두 파일을 확인하고 이 목록에 대한 `gpu.sig`를 생성합니다. 두 번째 명령으로 공개키를 설치본에 포함합니다. 공개키가 없는 일반 빌드에서는 사내 서명을 검사하지 않습니다. 개인키를 배포 폴더에 넣지 마세요. Setup 파일의 Windows 코드 서명은 사내 배포 절차에서 추가합니다.
- 첫 실행 검색 순서는 [WiX가 전달한 원본 Setup 폴더](https://docs.firegiant.com/wix/tools/burn/builtin-variables/), `%LOCALAPPDATA%\DeepStudio WPF\RuntimeCache\DeepStudio-GPU`의 로컬 GPU 팩, IT가 지정한 `DEEPSTUDIO_RUNTIME_SOURCE` 절대 경로입니다. 개별 파일을 여러 경로에서 섞지 않습니다. `DeepStudio-GPU` 폴더 또는 그 상위 폴더를 지정할 수 있습니다.
- GPU 실행 환경은 `%LOCALAPPDATA%\DeepStudio WPF\Accelerators\<버전>` 아래에 만듭니다. 원본 CPU 환경을 유지하고, 검사가 끝난 뒤에만 환경 선택 기록을 교체합니다. 같은 버전의 설치 파일 내용이 바뀌면 다시 검사합니다. 동일한 정상 GPU 환경은 재사용합니다. 버전이 바뀌거나 손상된 실행기를 다시 구성하면 새 폴더가 생기므로 정기적인 용량 점검이 필요합니다.
- [Windows Installer 파일 복구](https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/msiexec)는 설치된 제품 코드에 대해서만 실행합니다. 시스템 드라이버 설치와 재부팅이 필요한 경우는 IT 승인 절차를 따릅니다.

```bat
python desktop\scripts\wpf_runtime.py sign --source C:\dvs\setup\DeepStudio-GPU --signing-key D:\IT\runtime-private.pem
python desktop\scripts\wpf_installer.py stage --output C:\dvs\payload --runtime-public-key D:\IT\runtime-public.pem
python desktop\scripts\wpf_installer.py preflight --payload C:\dvs\payload --logs C:\dvs\logs
python desktop\scripts\wpf_installer.py build --payload C:\dvs\payload --output C:\dvs\setup
```

## 배포 전 확인

- Python과 Git이 없는 비관리자 계정에서 CPU 최초 실행 및 재실행, 모델 학습·추론·내보내기를 확인합니다.
- NVIDIA 실기에서 GPU 자동 선택, GPU별 연산 재검사, 드라이버 불일치, GPU 팩 누락, 변조, 사내 공유 차단, 디스크 부족, CPU 복원과 이전 환경 복원을 확인합니다.
- MSI에서 파일이 누락된 상황은 시험용 PC에서만 재현합니다. 새 버전과 이전 버전의 공존, 제거, 기존 프로젝트 재실행을 확인합니다.
- 합성곱 연산 검사는 실행기의 준비 상태만 보여 줍니다. 각 모델과 배치 크기로 실제 업무 데이터의 메모리, 시간과 품질을 따로 확인해야 합니다.
