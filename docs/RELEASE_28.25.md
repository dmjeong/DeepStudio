# DINOv2 분할 ONNX의 C++ OpenVINO 추론

검사 프로그램이 시작될 때 모델을 한 번 컴파일하고, 들어오는 영상마다 원본 크기의 클래스 마스크를 받습니다. CPU와 Intel GPU를 명시적으로 선택할 수 있습니다. Windows 예제에는 eVision BW8 및 컬러 버퍼 입력, 준비 추론, 원본 위 결함 표시, 구간별 시간 측정이 포함됩니다. [내보내기부터 VS2017 프로젝트 연결까지](../example/cpp/dinov2_openvino/README.ko.md)

DINOv2-B/14의 448×448 합성 시험 영상 16장에서 C++ OpenVINO CPU와 C++ ONNX Runtime의 마스크를 비교했습니다. 3,211,264픽셀이 모두 일치했습니다. 728×448 영상을 448 타일 두 장으로 처리한 추가 시험에서도 326,144픽셀이 모두 일치했습니다. 시험 환경은 Apple Silicon과 OpenVINO 2026.4 FP32입니다. Intel UHD 630 및 Windows의 지연시간과 정확도는 해당 장비에서 확인해야 합니다.
