# 36.93 C++ 트레이의 모든 결함 출력

검사 예제의 `Infer`, `InferSeg`, `InferDetect`, `InferAnomaly`는 eVision의 `EROIBW8&`를 받는 일반 함수입니다. 자체 카메라 버퍼는 `dvs_bw8::Image{pixels, width, height, rowPitch}`로 전달할 수 있습니다.

`InspectTray`로 검사한 뒤 `PrintDefects`를 호출하면 칩 번호와 결함별 클래스·점수·면적·위치를 읽을 수 있습니다. [전체 코드](../sample_data/ex.cpp)
