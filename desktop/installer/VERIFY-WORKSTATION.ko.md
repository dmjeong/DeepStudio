# 설치 PC에서 학습과 배포 확인하기

1. DeepStudio를 한 번 실행해 **실행 환경**에서 GPU 준비를 마칩니다.
2. 앱 설치 폴더에서 **Verify-Workstation.cmd**를 두 번 클릭합니다. 기본 대상은 CUDA 0번 GPU와 U-Net Lite입니다. 실행 중 환경을 바꾸지 마세요.
3. 창에 표시된 JSON 파일을 확인합니다. 기본 폴더는 `%LOCALAPPDATA%\DeepStudio WPF\Acceptance`입니다. `status`가 `passed`이고 `cleanup`이 `true`인지 확인하세요.

검증은 먼저 설치 버전과 앱에서 선택한 실행 환경을 대조합니다. CUDA 장치별 연산·역전파·저장·다시 읽기를 확인하고 지정한 GPU에서 합성 이미지로 학습합니다. 학습 기록의 실제 장치 번호와 이름을 확인합니다. GPU를 찾지 못하면 실패하며 CPU로 자동 전환하지 않습니다. 특정 모델의 GPU 학습 지원 여부도 확인 대상입니다.

체크포인트 추론, FP32 ONNX 내보내기, ONNX Runtime 추론은 CPU에서 확인합니다. 합성 이미지 8장 중 학습 4장, 검증 2장, 시험 2장을 사용합니다. 시험용 프로젝트와 가중치는 종료 시 삭제합니다. 검사 성능이나 실물 결함 정확도를 평가하는 시험은 아닙니다.

## 다른 장치나 모델 지정하기

설치 폴더에서 명령 프롬프트를 열고 실행합니다. 모델을 여러 개 지정할 때는 모델 ID마다 `--model`을 붙입니다. CPU 검증은 먼저 앱에서 CPU 환경을 선택해야 합니다.

```bat
Verify-Workstation.cmd --device cuda:1 --model unet_lite --model efficientnet_b0
Verify-Workstation.cmd --device cuda:0 --model efficientnet_b0 --pretrained
Verify-Workstation.cmd --device cpu --report "%TEMP%\deepstudio-cpu.json"
```

`--pretrained`는 설치된 가중치를 지원하는 경우에만 사용합니다. 필수 파일이 없거나 손상됐으면 앱에서 가중치를 준비하고 다시 실행하세요. 검증 도구는 GPU 환경 설치나 가중치 다운로드를 수행하지 않습니다.

JSON의 `selected_gpu`에서 선택 장치, `verification.models[].train.runtime`에서 학습에 사용한 장치와 CUDA 버전, `stage`와 `error`에서 실패 위치 및 사유를 확인합니다. 종료 코드 0만 성공입니다. `running` 상태로 멈춘 기록은 성공으로 사용할 수 없습니다.
