# 33.39 · ONNX 예제 빌드와 Python 환경 검사

C++ 예제와 Windows 설치본을 빌드할 때 기존 GitHub SDK 다운로드 주소가 HTTP 404를 반환했습니다. [SDK 준비 도구](../example/cpp/prepare_onnxruntime_sdk.py)는 Microsoft 공식 NuGet 패키지의 SHA-512를 확인한 뒤 대상 운영체제의 헤더와 네이티브 라이브러리를 꺼냅니다. ONNX Runtime 버전은 1.29.0으로 유지했습니다.

웹 실행기의 설치 검사는 선택한 Python 환경에 들어 있는 패키지를 확인합니다. PyCharm이나 다른 프로젝트가 추가한 `PYTHONPATH`가 설치 결과에 영향을 주지 않도록 분리했습니다. 기존 체크포인트, ONNX와 JSON은 그대로 사용할 수 있습니다.

분할 혼합 정밀도 비교와 ONNX 회귀 검사에서는 JSON을 UTF-8로 읽도록 통일했습니다. Windows의 기본 문자 인코딩이 달라도 한글 클래스와 검증 메시지를 읽을 수 있습니다.

- [기능별 Python 코드](../python/README.md)
- [모델 추가 절차](ADDING_A_MODEL.ko.md)
- [ONNX와 C++·C# 배포 예제](../example/onnx/README.md)
