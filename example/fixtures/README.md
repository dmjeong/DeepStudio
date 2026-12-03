# ONNX 예제의 테스트 자산 만들기

저장소 루트에서 Python으로 실행합니다. 일반 검사 프로그램을 빌드할 때는 배포된 `example/assets`를 그대로 사용합니다. [태스크별 검사 예제](../onnx/README.md)

| 스크립트 | 용도와 산출물 |
|---|---|
| `python example/fixtures/generate_test_assets.py` | 흑백·RGB 입력과 클래스 확률을 검증할 합성 ONNX, JSON, 기준 영상을 `example/assets`에 다시 씁니다. |
| `python example/fixtures/generate_export_test_assets.py build/export-fixtures` | 작은 분류 모델을 Studio의 실제 내보내기 경로로 변환해 지정 폴더에 `libreyolo.onnx`, `libreyolo.json`, `expected.json`을 씁니다. LibreYOLO 로더는 테스트 대역을 사용합니다. [C++ 로더에서 출력 대조하기](../cpp/with_evision/README.md) |
| `python example/fixtures/generate_reload_assets.py` | 공개 예제 키로 CSV 모델 교체 테스트용 파일을 `example/assets/reload`와 `example/assets/filename-reload`에 다시 씁니다. |
