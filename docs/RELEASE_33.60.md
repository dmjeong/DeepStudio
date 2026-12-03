# 33.60 · CSeVision 분류·분할 모델 CSV 교체

`CSeVision`은 시작할 때 CSV에서 암호화된 분류 모델과 분할 JSON·ONNX를 읽습니다. 기존 감시 스레드에서 `ChangeModel`을 호출하면 더 최신 이름의 모델을 준비하고 워밍업한 뒤 교체합니다. 진행 중인 트레이의 OpenMP 작업은 검사 시작 시 확보한 모델로 끝납니다. [솔루션에 넣을 파일과 호출 순서](../sample_data/SEG_CPP.md)
