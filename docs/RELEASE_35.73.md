# 35.73 — OpenVINO 분할 헤더의 GRAY 이름 충돌 수정

기존 35.72 솔루션에서는 [seg_openvino.h](../example/cpp/segmentation/seg_openvino.h)를 `onnx\include\segmentation\seg_openvino.h`에 덮어쓰고 Visual Studio에서 **빌드 → 솔루션 다시 빌드**를 실행하세요.

이전 분할 헤더는 OpenVINO 통합 헤더를 통해 전처리용 전역 열거값 `GRAY`까지 선언했습니다. 35.73은 모델을 열고 실행하는 데 필요한 `ov_core.h`만 포함합니다.

교체 후에도 같은 줄에서 오류가 나면 Visual Studio의 **C/C++ → 고급 → 포함 표시 (/showIncludes)** 를 켜고 다시 빌드하세요. 출력에서 `ov_prepostprocess.h`를 가져온 경로를 확인할 수 있습니다. 프로젝트의 `stdafx.h`나 `pch.h`가 OpenVINO 통합 헤더를 직접 포함한다면 해당 include도 확인하세요. 전처리 API를 직접 쓰는 곳은 별도 .cpp에서 포함하면 검사 프로그램의 색상 이름과 분리할 수 있습니다.
