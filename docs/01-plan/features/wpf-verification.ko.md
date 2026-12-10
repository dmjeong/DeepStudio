# WPF 이식 계획 검증 기록

기준은 `main@b60d7be75234f3cc6289ec7cddc069a08599e48d`이다. 아래 ‘실행 결과’에는 이번에 돌린 것만 적었다. Windows와 장비별 인수표는 [최종 계획](wpf-migration.ko.md)의 단계별 완료 조건이다.

## 1. 코드에서 확정한 범위

[메인 창](../../../gui/app/main_window.py)의 8개 페이지를 계획의 화면별 표와 대조한다. 하위 편집기·정밀도 비교·VLM 비교는 각 페이지에서 별도로 연다. 기본 모델 범위는 [데스크톱 레지스트리](../../../gui/core/model_registry.py)와 [오프라인 설치 카탈로그](../../../packaging/windows/models/default-model-catalog.json) 양쪽의 레코드를 비교했다.

<!-- model-ids -->
| 태스크 | 기준 모델 ID |
|---|---|
| classify | `efficientnet_b0` `efficientnet_b1` `resnet18` `resnet50` `convnext_v1_tiny` `libreyolo_classify_mobilenetv4_small` `libreyolo_classify_mobilenetv4_medium` `dinov2_vits14_cls` `dinov2_vitb14_cls` `dinov2_vitl14_cls` `siglip2_so400m_cls` |
| detect | `libreyolo_detect_dfine_nano` `re_detr_v4_small` `re_detr_v4_medium` `re_detr_v4_large` `libreyolo_detect_9t` |
| segment | `deeplabv3plus_resnet34` `unet_resnet18` `dinov2_vits14` `mask2former_swin_small` `segformer_b2` `dinov2_vits14_seg` `dinov2_vitb14_seg` `dinov2_vitb14_reg_seg` `dinov3_vitb16_seg` `unet_lite` `cracksegnet` `unet_mobilenetv2` `unet_mobilenetv4_small` `unet_shufflenetv2` `unet_efficientnet_b1` `bisenetv2` `stdc1` `efficientvit_b0_seg` `efficientvit_b1_seg` `sctnet_s` `eomt_dinov2_small` `sam2_hiera_tiny` `sam2_hiera_small` `sam2_hiera_base_plus` `sam2_hiera_large` |
| anomaly | `patchcore_wide_resnet50_2` `patchcore_resnet18` `dinomaly_vits14` |
<!-- /model-ids -->

44개 모델의 기준 상태는 export_verified 29개, requested 11개, sdk_verified 2개, trained_verified 2개다. 모델이 목록에 있는지, 이 장비에서 가중치를 로드하는지, 특정 정밀도·SDK에서 실행하는지는 각각 시험한다. OBB 편집 프로젝트와 별도 VLM 환경도 확인했다. [태스크별 학습 조건](../../../gui/core/training_modes.py) · [VLM 학습 모델](../../../python/vlm/models.py) · [VLM 비교 모델](../../../python/vlm/comparison.py)

[기존 워커](../../../webapp/worker.py)의 15개 작업과 인수 위치는 다음과 같다.

<!-- operations -->
| 인수 단계 | 작업 키 |
|---|---|
| P2·P4·P5 | `train` `infer` `export` `inspect_model` |
| P3 | `dataset_edit` `delete_class` |
| P4 | `project_generation` `seg_synthesis` `datagen_train` `datagen_generate` `defects` `defect_publish` |
| P4·P5 | `pack_train` `pack_infer` `pack_export` |
<!-- /operations -->

## 2. 검토하면서 바꾼 결정

| 검토 | 발견한 문제 | 최종 계획에 반영한 조치 |
|---|---|---|
| 1차 · 화면·모델 전수 대조 | 44개 카탈로그만 세면 OBB 편집, 두 VLM의 훈련 환경과 GGUF 비교 3종이 빠진다. 출시 준비 상태 필터로 조회하면 기준 모델도 0개다. | 카탈로그의 조회 범위와 별도 화면을 각각 명시했다. 실제 지원 표시와 실행 결과를 장비별로 대조한다. |
| 2차 · 학습 경로와 파일의 소유자 대조 | 데스크톱은 학습 워커가 프로젝트 파일을 직접 쓰지 않도록 호출한다. 워커 완료 메시지만 받으면 새 화면에서 Best·학습 기록을 잃거나 다른 프로젝트에 붙일 수 있다. | 프로젝트별 병합, digest 충돌, 중복 완료 통지, null 지표, 결과 파일 누락을 P1·P2에 추가했다. [데스크톱 학습](../../../gui/core/qt_training.py) · [학습 화면](../../../gui/widgets/training_widget.py) |
| 3차 · 실행 연결 재검토 | 독자적인 텍스트 프로토콜을 추가할 필요가 없었다. 저장소의 DVW1 프레임은 재사용할 수 있지만 기존 팩 서버가 일반 앱의 `start` 명령을 거부하는 것을 실행으로 확인했다. 연결부가 중간에 있으면 워커가 보는 부모도 달라진다. | 동일 프레임의 앱 전용 명령 처리기, 요청 재전송, 파이프 단절, 연결부 강제 종료 시험을 넣었다. [프레임](../../../model_runtime/worker_protocol.py) · [기존 팩 서버](../../../model_runtime/worker_server.py) |
| 4차 · 내보내기·현장 장비 대조 | 일반 워커만 연결하면 Qt 내보내기 창의 분할 병합·옵션, 별도의 정밀도 비교·보고서 흐름이 누락된다. 기본 CI의 push 필터는 main이다. | 내보내기 서비스 공통화와 Windows WPF 전용 CI를 별도 단계로 추가했다. 단일 분할 ROI와 병렬 분류, 장치·스트림, SDK의 실제 로드까지 시험한다. [내보내기 창](../../../gui/widgets/export_widget.py) · [정밀도 비교](../../../gui/widgets/precision_benchmark_dialog.py) · [CI](../../../.github/workflows/ci.yml) |
| 최종 대조 | 문서에서 기본 모델 ID·태스크, 화면 클래스, 워커 명령 하나가 빠져도 단순 개수 점검만으로는 알기 어렵다. | 아래 대조 코드는 이름의 전체 집합과 중복, 모델별 태스크, 설치 카탈로그 내용까지 검사한다. main 변경을 가져올 때 같은 점검을 다시 실행한다. |

## 3. 이번에 실행한 결과

macOS arm64, Python 3.11.15, Qt offscreen, CPU에서 수행했다. 검사 영상은 합성 데이터였고 운영 모델·비밀 키는 사용하지 않았다.

| 실행 | 관측 결과 |
|---|---|
| 레지스트리, 동시 저장, 워커, 다중 인스턴스, 학습 저널, 정밀도 보고서, 라벨링, 분할 표시, 프로젝트–내보내기 연결 | 테스트 125개 통과. 경고 17건. |
| U-Net Lite 1에폭 scratch → Best 체크포인트 → ONNX → 동일 입력으로 PyTorch/ORT 비교 → 기존 엔진으로 원본 크기 분할 | 별도 테스트 1개 통과. 최대 절대 오차 < 0.0001 조건과 출력 픽셀 수 48×96 조건 통과. 경고 2건. |
| JobManager를 통해 실제 하위 프로세스 실행 | 한글·공백 경로의 2장 학습·2장 검증 합성 데이터로 CPU 1스레드 학습을 시작해 Best·검증 클래스·에폭 종료 이벤트를 받았다. 이어서 ONNX가 생성되고 작업 결과가 completed였다. 이 실험은 기본 프로젝트 저장 모드로 실행했다. |
| 실제 데스크톱 요청으로 같은 학습을 독립 재실행 | `QtTrainingWorker`의 payload에서 `persist_project=false`, `class_report=true`를 확인해 실제 JobManager에 넘겼다. 1에폭 완료 뒤 원본 .dvproj 해시와 run 수(0)는 그대로였고, `project_result.json`에 해당 job ID의 새 run·Best 파일과 이벤트 저널에 클래스별 검증 결과가 있었다. 이 결과가 P2의 프로젝트 병합 시험 기준이다. |
| 없는 체크포인트를 지정한 내보내기 | 실패 결과와 오류가 반환됐다. 워커는 내부 예외를 결과 파일에 기록하므로 프로세스 종료 코드만 확인하면 이 차이를 놓친다. |
| 프로토콜 호환성 | 요청을 바이트로 인코딩하고 기존 디코더에서 같은 요청으로 읽었다. 같은 요청을 팩 서버에 넘겼을 때 unsupported_command가 반환됐다. |
| 범위 목록 누락 감지 | 기준 모델 44개·작업 15개·화면 8개가 일치했다. 문서 사본의 모델·작업·화면 이름을 각각 하나씩 바꾼 음성 대조 3회 모두 누락된 실제 이름과 잘못된 이름을 검출했다. 두 문서의 저장소 상대 링크도 모두 존재했다. |

기존 엔진의 두 pytest 실행을 합치면 **126개 통과**다. 재현하려면 저장소 루트에서 기존 개발용 Python 환경을 활성화한 뒤 아래 명령을 실행한다. 화면 없는 macOS/Linux에서는 `QT_QPA_PLATFORM=offscreen`을 사용한다.

```text
python -m pytest -q tests/test_model_registry.py tests/test_project_concurrent_save.py tests/test_worker_runtime.py tests/test_multi_instance_jobs.py tests/test_training_journal.py tests/test_precision_report.py tests/test_annotation_workspace.py tests/test_segmentation_result_display.py tests/test_export_project_binding.py
python -m pytest -q tests/test_unet_lite.py::test_train_export_and_infer_end_to_end
```

### 범위 대조 재현

아래 코드는 저장소 루트에서 실행한다. 기준 커밋의 워커 키와 현재 모델·화면 목록을 대조한다. WPF에서 새로 공개한 정밀도 비교 작업은 이식 후 작업이며, 기준 Qt 화면의 비교 기능과 연결된다.

```python
import ast
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from tools.export_model_catalog import build_catalog

def read(path):
    return Path(path).read_text(encoding="utf-8")

def section(text, name):
    return text.split(f"<!-- {name} -->", 1)[1].split(f"<!-- /{name} -->", 1)[0]

def same_names(label, declared, actual):
    left, right = Counter(declared), Counter(actual)
    if left != right:
        raise ValueError(f"{label}: 문서에만 {dict(left-right)}, 소스에만 {dict(right-left)}")

folder = Path("docs/01-plan/features")
plan = read(folder / "wpf-migration.ko.md")
evidence = read(folder / "wpf-verification.ko.md")
catalog = build_catalog()
installer = json.loads(read("packaging/windows/models/default-model-catalog.json"))
assert catalog == installer, "설치 카탈로그 재생성 필요"
model_rows = re.findall(r"^\| (\w+) \| ([^\n]*`[^\n]*) \|$", section(evidence, "model-ids"), re.M)
declared = [(task, name) for task, row in model_rows for name in re.findall(r"`(\w+)`", row)]
actual = [(m["task"], m["model_id"]) for m in catalog["models"]]
same_names("models", declared, actual)
baseline_worker = subprocess.check_output(
    ["git", "show", "b60d7be75234f3cc6289ec7cddc069a08599e48d:webapp/worker.py"],
    text=True, encoding="utf-8",
)
tree = ast.parse(baseline_worker)
mapping = next(n.value for n in tree.body if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "OPERATIONS" for t in n.targets))
ops = [key.value for key in mapping.keys]
same_names("operations", re.findall(r"`(\w+)`", section(evidence, "operations")), ops)
pages = re.findall(r"self\.\w+_page\s*=\s*(\w+Widget)\(\)", read("gui/app/main_window.py"))
same_names("screens", re.findall(r"^\| `(\w+Widget)` \|", plan, re.M), pages)
print(f"모델 {len(actual)}, 작업 {len(ops)}, 화면 {len(pages)} 일치")
```

## 4. 구현 후 장비별로 받아야 할 증거

| 어디서 | 수행할 검사 | 합격 증거 |
|---|---|---|
| 매 WPF 변경의 Windows x64 CI | XAML 빌드, 릴리스 게시, C# ↔ Python 프레임, 한글 경로, 부분 읽기·연결 단절·대량 로그, 작업 취소와 재접속, 같은 요청 동시 재전송 | 시작 요청 하나당 실제 작업 하나, 작업의 성공·실패·취소가 실제 파일과 일치, orphan 프로세스와 GPU 점유 해제 |
| Windows UI 자동화 | 8개 화면의 버튼·단축키·조건별 표시, 확대·지우개·영역 지정, 프로젝트 전환 중 이전 작업 완료, 비교 정렬 후 원본 선택 | 예상 화면 자동화 ID·파일 해시·좌표 비교. 중요 흐름은 키보드 및 100%/150%/200% DPI에서도 실행 |
| 모델 시험 장비 | 44개 각각 지원하는 학습·검증·추론·내보내기·SDK 경로, 별도 VLM·모델 팩. 재현용 합성 데이터와 분리된 로컬 검증 데이터 사용 | 모델·태스크·모드·정밀도·장치별 상태를 기록. 미지원 조합은 사유·UI 제한 확인. 계약상 지원인데 아직 검증하지 못한 셀은 출시 보류 |
| 장비용 SDK | 기준 검사 프로그램과 같은 VS2017 x64 Release 및 C# 예제에서 동일 키·모델 로드, 단일 ROI 분할·병렬 분류·CSV 모델 교체 | 모델 버전·장치·결과·p50/p95 기록. 교체 실패 시 기존 모델로 검사 지속. [현장 예제](../../../sample_data/SEG_CPP.md) · [기존 네이티브 CI](../../../.github/workflows/windows-native-sdk.yml) |
| 깨끗한 Windows PC 및 실장비 | 시스템 Python/SDK 없는 오프라인 설치, 모델 검색, CPU 검사, GPU 학습, 지원 Intel GPU 실행, 표준 사용자 계정으로 프로젝트 저장, 업그레이드·롤백 | 설치 manifest·가중치 경로와 장치 실측. 새 프로젝트·구 프로젝트·기존 검사 모델까지 열어 확인. [기존 설치 시험](../../../.github/workflows/windows-installed-app.yml) |
| 운영 데이터 복구 | 저장 중 앱 강제 종료, 디스크 부족, 검사 이미지 이름 변경, 보관한 뒤 jobs 제거, 프로젝트 복사본으로 되돌리기 | 원본과 라벨 쌍, Best 이력, 클래스별 지표, 선택한 마스크와 배포 모델이 다시 열림. 손실 가능한 기존 기록은 경로와 상태를 명시 |

Windows WPF 빌드, WPF에서 시작한 CUDA 학습, 설치·SDK·현장 지연시간은 구현 뒤 이 표에 실측값을 채운다. 설계 대조 및 기존 엔진 테스트 통과와 현장 인수 완료를 별도의 상태로 기록한다.
