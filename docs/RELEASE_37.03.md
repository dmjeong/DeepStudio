# 37.03 암호화 분할 배포 모델 시간 비교

`tools/seg_deploy_probe.py`는 실제 배포한 암호화 분할 모델을 Export 벤치마크의 OpenVINO 경로로 실행합니다. 같은 영상에서 정밀도, 입력 크기, 모델 호출 수와 모델·전체 시간을 출력합니다. Windows에서 기존 `seg_infer.exe`를 함께 지정하면 같은 입력, 암호화 모델 및 OpenVINO DLL로 C++ 예제도 비교합니다. [실행 방법](../sample_data/SEG_CPP.md#배포-모델의-추론-시간-비교)
