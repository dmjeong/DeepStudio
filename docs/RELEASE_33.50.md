# 33.50 · C++ 분류·분할 병렬 추론

검사 프로그램에서 `deepstudio.h`를 포함하고 분류는 `Deepstudio::cls`, 분할은 `Deepstudio::seg`로 생성합니다. 두 모델 모두 `InferEvision(roi)`로 BW8 영상을 받습니다. 분할은 모델을 한 번 컴파일하고 동시에 처리할 ROI 수만큼 독립된 OpenVINO 요청을 준비합니다. [VS2017 연결 및 OpenMP 예제](../example/cpp/dinov2_openvino/README.ko.md)
