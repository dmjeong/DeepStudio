# 33.38 · Python 코드 구조와 ONNX 예제

Python 엔진을 데이터셋, 모델, 학습, ONNX 내보내기, 추론, 불량 생성, VLM 패키지로 정리한 유지보수 버전입니다. 모델 구조와 ONNX 검증 기준은 이전 버전과 같습니다. 이 업데이트를 적용하려고 모델을 다시 학습하거나 기존 ONNX를 다시 변환할 필요는 없습니다.

- [기능별 코드 위치와 실행 명령](../python/README.md)
- [새 모델을 추가하고 학습·배포를 검증하는 방법](ADDING_A_MODEL.ko.md)
- [태스크와 언어별 ONNX 배포 예제](../example/onnx/README.md)

기존 학습 명령과 `python python/export_onnx.py`를 계속 사용할 수 있습니다. 별도의 Python 프로그램에서 내부 도우미를 직접 가져왔다면 해당 패키지 이름을 붙입니다. 예를 들어 `from model_crypto import ...`로 호출한 유틸리티는 `from export.model_crypto import ...`로 바꿉니다.
