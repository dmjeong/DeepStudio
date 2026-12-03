# Deep Vision Studio에 모델 추가하기

앱에 함께 설치할 기본 모델은 `python/models`에 구현하고 데스크톱 카탈로그에 연결합니다. 사용자가 설치 뒤 자기 모델을 추가할 때는 별도 Docker 모델 팩을 만들 수 있습니다. 두 경로 모두 학습 체크포인트에서 시작해 검사 프로그램이 실제로 여는 산출물까지 확인합니다.

## 기본 모델 추가

아래는 새 **시맨틱 분할 모델**을 추가하는 순서입니다. 저장소 안에서는 `cracksegnet`을 검색하면 자체 구조를 처음부터 학습하는 예를 따라갈 수 있습니다. 사전학습 백본을 쓰는 모델은 `unet_resnet18`도 함께 참고하세요.

| 작업 | 수정할 곳과 확인할 부분 |
|---|---|
| 1. 모델 구조 | [models](../python/models)에 파일을 추가합니다. 분할 모델의 평가 모드 출력은 보통 `[N, 클래스 수, H, W]` 로짓입니다. 배경의 클래스 번호는 0입니다. [CrackSegNet 구현](../python/models/cracksegnet.py) |
| 2. 생성·복원 | [builtin_models.py](../python/models/builtin_models.py)의 `BUILTIN_MODEL_SPECS`에 ID·태스크·입력 채널과 크기를 등록하고, `build_builtin_model`이 새 구조를 만들게 합니다. 지원하는 학습 방식에 맞춰 `HEAD_PREFIXES`, `CLASS_HEAD_PREFIX`, `SCRATCH_ONLY_MODELS`를 확인합니다. `make_builtin_checkpoint`로 저장한 뒤 `load_builtin_checkpoint`로 다른 프로세스에서 열 수 있어야 합니다. |
| 3. 앱에 표시 | [모델 카탈로그](../gui/core/model_registry.py)의 `builtin_model_specs()`에 같은 ID의 `ModelSpec`을 등록합니다. [학습 모드](../gui/core/training_modes.py)의 `training_capabilities`에서 실제로 사용할 수 있는 초기화·패치·전이학습 옵션을 연결합니다. |
| 4. 사전학습 파일 | 배포 가능한 가중치가 있다면 [builtin_assets.py](../python/models/builtin_assets.py)에 자산 ID·파일 경로·공식 출처·검증 해시를 추가합니다. [준비 스크립트](../python/models/prepare_builtin_assets.py)에서 해당 ID가 `--only`로 준비되고 설치본과 Python 실행에서 같은 자산을 찾는지 확인합니다. 코드와 가중치 각각의 출처·사용 조건을 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) 및 해당 라이선스 파일에 기록합니다. |
| 5. 학습과 추론 | 분류·분할의 공통 루프는 [train_builtin.py](../python/train/train_builtin.py)를 사용합니다. 입력 마스크, 클래스 순서, 원본·패치 크기, 최적 에폭 지표가 체크포인트와 일치하는지 확인합니다. 학습 완료 후 앱의 [추론 로더](../gui/core/inference_loading.py)에서 저장된 `.pt`를 열어 실제 추론을 실행합니다. |
| 6. 내보내기와 배포 | [export_onnx.py](../python/export/export_onnx.py)의 `deployment_preview`와 `export_checkpoint`가 그 체크포인트를 올바른 백엔드로 보내는지 확인합니다. 실제 그래프의 입출력 이름·크기·자료형, 클래스 순서, 정규화와 공간 복원 방법을 JSON과 대조합니다. [C++·C# 실행 예제](../example/onnx/README.md)에서 같은 영상으로 실행해 마스크와 원본 좌표를 비교합니다. |

탐지 모델은 박스의 좌표계·점수 해석·원본 좌표 복원까지 확인합니다. 이상 탐지는 이상 맵과 판정 임계값, PatchCore는 메모리 뱅크도 함께 저장합니다. SAM2는 인코더와 디코더를 각각 내보내고 이미지와 프롬프트 입력을 검사합니다. 이미 있는 경로는 [탐지 내보내기](../python/export/native_detection_export.py), [PatchCore 내보내기](../python/export/export_patchcore_onnx.py), [SAM2 내보내기](../python/export/export_sam2_onnx.py)에서 찾을 수 있습니다.

### 어떤 테스트를 복사해서 시작하나요?

[CrackSegNet 테스트](../tests/test_cracksegnet.py)는 채널 수와 입력 크기를 바꾼 역전파, 체크포인트 복원, FP32 ONNX 출력, 지원 정밀도 변환, 재개 학습과 C++ 소비자 비교를 다룹니다. 새 모델도 작은 합성 입력으로 이 경로를 먼저 확인하고, 현장 데이터의 클래스별 검출률과 지연시간은 별도로 평가합니다. 저장소 루트에서 기존 예시의 기본 검사를 실행할 수 있습니다.

```bat
python -m pytest -q tests/test_model_registry.py
python -m pytest -q tests/test_cracksegnet.py -k "odd_shapes_amp_backward_checkpoint or deployment_at_full_and_odd_window_sizes"
```

FP16이나 INT8을 제공하려면 각각 생성한 ONNX를 실제 대상 실행기로 열고 같은 평가 영상에 적용합니다. 정밀도별 속도, 클래스별 IoU·재현율과 정상 영상의 오검출을 기록합니다. 수치 검증이나 로드가 실패한 조합은 앱에 지원 기능으로 표시하기 전에 원인을 확인합니다. Windows EXE 배포는 설치본에서 모델 모듈, 가중치, 네이티브 DLL이 함께 로드되는지도 확인합니다.

## 사용자 추가 모델을 Docker로 제공

1. [모델 팩 템플릿](../packaging/model-pack-template/README.ko.md)을 복사합니다. `manifest.json`에 모델 ID·버전·태스크, 입출력, 가중치 및 실제 Docker 이미지 digest를 기재합니다.
2. 컨테이너 안에서 `prepare`, `train`, `infer`, `export`를 구현합니다. 템플릿의 학습·추론·내보내기 핸들러는 교체 대상입니다. [manifest 스키마](../model_sdk/schemas/manifest.schema.json)
3. [템플릿의 빌드·서명 절차](../packaging/model-pack-template/README.ko.md)에 따라 `.dvmodel`을 만들고 **Settings → 모델 관리 → 모델 추가**에서 설치합니다. 해당 모델을 골라 팩 학습, 팩 추론, ONNX 내보내기와 배포 로더를 차례로 확인합니다. [앱에서 팩 사용하기](LIBREYOLO_MODEL_PACKS.ko.md)
