# Deep Vision Studio 37.16

C++ 검사 프로그램에서 U-Net과 DINOv2 같은 의미 분할의 실행기를 ONNX Runtime CPU로 선택할 수 있습니다. 기존 `.dvsenc`와 키를 쓰고, `InferSeg(roi)`로 eVision BW8 영상을 전달합니다. OpenCV 의존성 없이 기존 BW8 전처리와 마스크·결함 결과를 사용합니다.

- CSV에서 해당 분할 행의 `runtime`을 `onnxruntime`으로 지정합니다. 생략하면 OpenVINO를 사용합니다.
- 적용할 헤더, 직접 로드하는 생성자 예제, CSV 교체는 [C++ 검사 프로그램 적용 방법](../sample_data/SEG_CPP.md)에 있습니다.
- 한 세션을 공유하며 각 동시 요청에 별도의 입력·출력 버퍼를 사용합니다. 암호화 모델 교체 및 일반·타일 병렬 추론을 회귀 테스트에 포함했습니다.
