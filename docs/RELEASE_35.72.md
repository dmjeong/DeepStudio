# 35.72 — C++ 분할 예제 파일 배치

분할 헤더를 기존 솔루션의 `onnx/include/segmentation/`에 복사하고 상위 `deepstudio.h`도 함께 업데이트합니다. 같은 헤더로 단일 그래프 분할 모델을 교체합니다. 예제 실행 파일은 `seg_infer.exe`, Windows 배포 묶음은 `Segmentation-OpenVINO-Windows-x64`입니다. CSV에는 검사 프로그램에서 부여한 파일명(예: `sevision_seg_261126_16H.dvsenc`)을 씁니다.

[VS2017 파일 배치, 공통 키와 OpenMP 검사 코드](../sample_data/SEG_CPP.md)
