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
