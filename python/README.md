# Python 엔진 개발 안내

새 코드는 아래 패키지에 추가합니다. GUI와 웹 작업자는 같은 패키지를 사용합니다.

| 폴더 | 여기서 하는 일 | 먼저 볼 코드 |
|---|---|---|
| [dataset](dataset/) | 이미지·마스크 읽기, 원본 크기·패치·증강 설정 | [데이터 로더](dataset/loaders.py), [탐지 패치](dataset/detection_patch_dataset.py) |
| [models](models/) | 모델 구조, 내장 모델 생성·복원, 사전학습 가중치 | [내장 모델 팩토리](models/builtin_models.py), [가중치 목록](models/builtin_assets.py) |
| [train](train/) | 태스크별 학습, 손실, 지식 증류, 체크포인트 | [내장 모델 학습](train/train_builtin.py), [분할 증류](train/segmentation_distillation.py) |
| [export](export/) | ONNX 변환, 출력 비교, 정밀도 변환, 암호화 | [ONNX 진입점](export/export_onnx.py), [FP16](export/export_fp16_onnx.py), [INT8](export/quantize_onnx.py), [RAMP 비교](export/benchmark_ramp.py) |
| [runtime](runtime/) | ONNX Runtime·OpenVINO 세션, 추론 및 후처리 | [ONNX 분류 추론](runtime/onnx_classifier.py), [분할 타일 처리](runtime/dense_deployment.py) |
| [gen](gen/) | 프로젝트 클래스별 합성 데이터, 불량 생성·저장 | [프로젝트 데이터 생성](gen/project_generation.py), [분할 이미지·마스크 생성](gen/segmentation_synthesis.py) |
| [vlm](vlm/) | 이미지·텍스트 모델 학습, 추론, 모델 비교 | [학습·추론 작업자](vlm/runner.py), [모델 비교](vlm/comparison.py) |

LibreYOLO·RE-DETR 계열은 [모델 선택과 복원](models/upstream_models.py), [데이터 준비](dataset/upstream_data.py), [학습과 지표](train/upstream.py)에서 각각 확인할 수 있습니다.

## 실행하기

저장소 루트에서 아래 명령으로 옵션을 확인할 수 있습니다.

```bat
python python/train/train_builtin.py --help
python python/export/export_onnx.py --help
python python/export/quantize_onnx.py --help
python python/vlm/runner.py --help
```

체크포인트 하나를 내보낼 때는 아래처럼 사용합니다. 체크포인트와 저장 위치는 실제 경로로 입력하세요. ONNX와 함께 생성된 JSON에는 입력 크기·정규화·출력 이름·클래스 순서가 들어갑니다. 설비에 전달할 때 두 파일을 함께 복사합니다.

```bat
python python/export/export_onnx.py --checkpoint "runs/best.pt" --output "deployment/model.onnx"
```

내보내기를 수정할 때는 변경하려는 동작에 맞는 파일부터 확인합니다.

| 변경할 동작 | 구현 |
|---|---|
| 이전 체크포인트 인식, 모델 구조·입력 설정 복원 | [checkpoint_spec.py](export/checkpoint_spec.py) |
| C++·C#에서 읽을 JSON, 입력 범위와 결함 판정 설정 | [deployment_config.py](export/deployment_config.py) |
| PyTorch와 ONNX의 출력 형태·값·판정 비교 | [output_validation.py](export/output_validation.py) |
| 검증 이미지 전체의 분류 판정·확률 비교 | [classification_export_validation.py](export/classification_export_validation.py) |
| 모델별 내보내기 순서, 검증 재시도와 산출물 저장 | [export_onnx.py](export/export_onnx.py) |

## 기존 프로젝트 연결

Python 코드의 import 기준 경로는 이 `python/` 폴더입니다. PyCharm은 이 폴더를 Sources Root로 지정할 수 있습니다. 새 코드에서는 `from models.builtin_models import build_builtin_model`이나 `from export.export_onnx import export_checkpoint`처럼 소속 패키지를 명시합니다. 예전 스크립트에 개별 내부 모듈 이름만 적혀 있다면 위 표에서 해당 폴더를 확인하세요.

기존 명령 `python python/export_onnx.py`, `python python/train_builtin.py`, `python python/prepare_builtin_assets.py`와 기존 VLM 실행 경로는 유지합니다. 루트에 남은 모델 모듈은 이전 Python 코드나 저장된 체크포인트가 원래 이름으로 클래스를 찾을 때 사용합니다. 모델 구현은 `models/`에 한 벌만 둡니다.

- [새 내장 모델 등록 또는 Docker 모델 팩 추가](../docs/ADDING_A_MODEL.ko.md)
- [태스크별 ONNX 배포와 C++·C# 예제](../example/onnx/README.md)
