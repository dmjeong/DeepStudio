# WPF 모델 소스와 PyCharm 중단점

저장소 루트는 `desktop`, `gui`, `python`, `webapp`이 같이 있는 폴더입니다. **Ctrl+F로 모델 ID를 검색**하세요. 아래 표는 [데스크톱 등록부](../gui/core/model_registry.py)의 `ModelRegistry.builtin().list(surface="desktop")`에 포함된 기본 모델 60개를 다룹니다. 별도 설치한 모델 팩과 VLM은 이 목록에 포함되지 않습니다.

## PyCharm에서 원본 모델 한 장 디버그

1. 저장소 루트를 열고 개발용 Python 환경을 고릅니다. 기본 경로는 `desktop\artifacts\python-env\Scripts\python.exe`입니다. 개발용 환경이 아직 없으면 저장소에서 `desktop\Setup-Python.bat`을 먼저 실행합니다.
2. Python 실행 구성에서 Script path를 [tools/debug_wpf_inference.py](../tools/debug_wpf_inference.py)로, Working directory를 저장소 루트로 설정합니다. Parameters에는 아래처럼 인자만 넣습니다. 경로는 실제 파일로 교체하세요.

   ```text
   --model "D:\inspect\best.pt" --image "D:\inspect\sample.png" --threads 1
   ```

3. 아래 표에서 해당 모델의 `forward` 첫 실행 줄에 중단점을 찍고 **Debug**로 실행합니다. U-Net Lite는 [builtin_models.py](../python/models/builtin_models.py)의 `UNetLite.forward`, DINOv2 ViT-B 분할은 같은 파일의 `DinoDetailSegmenter.forward`입니다. 분기부터 확인하려면 도구 안의 `job = worker.infer(context, payload)`에서 시작하세요.
4. `x.shape`, `x.dtype`, `x.device`를 확인하고 다음 층으로 진행합니다. 기본값은 CPU입니다. CUDA를 지원하는 체크포인트와 환경이라면 `--device cuda`를 추가하세요.

배포 파일 검사도 가능합니다. Parameters 예시는 다음과 같습니다.

```text
--model "D:\inspect\model.dvsenc" --key-file "D:\inspect\model.key" --image "D:\inspect\sample.png" --runtime onnxruntime
```

도구는 현재 Python 프로세스에서 WPF의 요청 준비와 실제 추론 함수를 호출합니다. 모델에 저장된 판정 영역과 모델별 기준을 사용합니다. 앱에서 임시로 바꾼 ROI·판정 기준, 프로젝트 정답, 열지도는 적용하지 않습니다. 작업 결과는 임시 폴더에서 읽고 실행이 끝나면 삭제합니다. 사용자가 선택한 원본 파일은 그대로 둡니다.

`.pt`와 `.pth`에는 PyTorch를 지정하여 EfficientNet 자동 가속 때문에 중단점을 건너뛰는 일을 방지합니다. 신뢰할 수 있는 **학습 완료 체크포인트**를 선택하세요. 백본 가중치만으로는 학습한 클래스와 판정 헤드를 구성할 수 없습니다. ONNX·암호화 파일은 `--runtime onnxruntime` 또는 설치 환경에 따라 `--runtime openvino`로 CPU에서 실행합니다.

## 먼저 실행 파일 형식을 확인하세요

| 검사할 파일 | 가장 먼저 멈출 곳 | 다음 확인 지점 |
|---|---|---|
| 학습 체크포인트 `.pt`, `.pth` | [inference_loading.py](../gui/core/inference_loading.py)의 `load_inference_engine` | [inference_engine.py](../gui/core/inference_engine.py)의 `InferenceEngine.infer`에서 분기 확인 후 아래 모델 표의 `forward` 또는 `predict` |
| 배포 `.onnx`와 같은 이름의 `.json`, 또는 배포 `.json` | [deployed_inference.py](../gui/core/deployed_inference.py)의 `DeployedInference.__init__`와 `infer` | [precision_benchmark.py](../python/export/precision_benchmark.py)의 `_Runner.predict`에서 태스크별 전처리, `_Runner.run`에서 실제 실행기 입출력 |
| 암호화 `.dvsenc`와 `.key` | [model_crypto.py](../python/export/model_crypto.py)의 `load_package` | 복호화 후 위와 같은 배포 경로. 키 값과 복호화된 모델은 로그에 남기지 마세요. |

**ONNX 실행 중에는 Python 모델의 `forward`를 호출하지 않습니다.** 레이어를 살피려면 신뢰하는 원본 체크포인트를 사용하세요. EfficientNet은 CPU에서 `runtime="auto"`를 쓰면 체크포인트도 `InferenceEngine.prepare`에서 ONNX 가속으로 전환될 수 있습니다. 이 경우 [EfficientNetOnnx.logits](../gui/core/efficientnet_onnx.py)를 보거나 직접 실행할 때 `runtime="pytorch"`를 지정하세요. 배포 파일의 자동 실행기는 ONNX Runtime이며 OpenVINO는 별도 선택입니다.

## Visual Studio와 PyCharm에서 어디를 열까

1. **WPF에서 보낸 값**은 Visual Studio에서 [ReviewPage.xaml.cs](../desktop/src/DeepStudio.App/ReviewPage.xaml.cs)의 `InspectAsync`를 확인합니다. 모델 경로, 이미지 순서, 실행기, 장치, 스레드, 크롭 설정을 봅니다. 학습은 [MainWindow.xaml.cs](../desktop/src/DeepStudio.App/MainWindow.xaml.cs)의 `SubmitTrainingAsync`에서 [Workspace.Segmentation.cs](../desktop/src/DeepStudio.App/Workspace.Segmentation.cs)의 `TrainModelAsync`로 넘어갑니다.
2. **Python 연결**은 [EngineConnection.cs](../desktop/src/DeepStudio.EngineClient/EngineConnection.cs)가 `python -u -m studio_bridge`를 시작합니다. [StudioBridge.start](../python/studio_bridge/bridge.py)에서 요청을 검증하고 [JobManager.start](../webapp/jobs.py)가 계산용 `python -u -m webapp.worker`를 별도 프로세스로 띄웁니다. WPF나 연결 프로세스에만 디버거를 붙이면 모델 중단점에는 도달하지 않습니다.
3. **PyCharm에서 직접 확인**하려면 저장소 루트를 열고 실행 구성의 작업 폴더를 루트로 지정하세요. [EngineEnvironment.cs](../desktop/src/DeepStudio.App/EngineEnvironment.cs) 기준으로 개발용 환경을 기본 설정으로 준비했다면 인터프리터는 `desktop\artifacts\python-env\Scripts\python.exe`입니다. 개발용 WPF에서 `DEEPSTUDIO_PYTHON`을 별도로 지정했다면 실제 사용 중인 인터프리터를 맞추세요. 설치본은 자체 `runtime\python\python.exe`를 사용하므로 저장소를 편집해도 설치본에 자동 반영되지 않습니다.
4. **실행 중인 작업을 추적**할 때는 PyCharm에서 `webapp.worker`를 실행한 Python 프로세스에 연결합니다. 짧은 추론은 직접 디버그 실행하는 편이 쉽습니다. [worker.py](../webapp/worker.py)의 `infer`에서 `engine.infer(path)` 전후로 멈추면 어떤 이미지와 엔진을 사용했는지 확인할 수 있습니다. 실패 시 `result.status`와 `result.error`를 확인하세요. 엔진이 일부 예외를 결과 행으로 돌려줍니다.

> **파일을 찾을 때** [python/efficientnet.py](../python/efficientnet.py), [python/builtin_models.py](../python/builtin_models.py)는 이전 import를 유지하는 연결 파일입니다. 실제 구현은 [python/models](../python/models/) 아래에 있습니다. `gui/core`에는 WPF에서도 호출하는 공용 Python 코드가 있습니다. `gui/widgets/inference_widget.py`는 Qt 화면입니다.

## 표에서 쓰는 학습 경로

[worker.train](../webapp/worker.py)이 모델 ID와 학습 모드로 아래 경로를 선택합니다.

| 표의 경로 | 학습 중단점 | 체크포인트 추론 중단점 |
|---|---|---|
| EfficientNet | [EfficientNetTrainWorker._build_model](../gui/core/efficientnet_trainer.py) → [TrainWorker._train_one_epoch](../gui/core/trainer.py) | `_run_custom_inference` |
| 기본 분류·분할 | `_train_builtin_project` → [train_builtin.py](../python/train/train_builtin.py)의 `train_builtin`, `_classification_epoch` 또는 `_segmentation_epoch` | `_run_custom_inference` |
| LibreYOLO | `_train_upstream_project` → [train_upstream_model](../python/train/upstream.py) → [train_classifier](../python/train/libreyolo_training.py) 또는 [train_detector](../python/train/native_detection_training.py) | `_run_upstream_inference` |
| SAM2 | `_train_sam2_project` → [train_sam2](../python/train/sam2_trainer.py) | `_run_sam2_inference` → [automatic_mask](../gui/core/sam2_automatic.py) |
| PatchCore | [PatchCoreWorker._run_patchcore](../gui/core/patchcore_trainer.py) → `PatchCore.fit` | `_run_patchcore_inference` → `PatchCore.predict_from_path` |
| Dinomaly | `_train_builtin_project` → [train_project](../gui/core/dinomaly_trainer.py) → [train_dinomaly](../python/train/train_dinomaly.py) | `_run_patchcore_inference` → [DinomalyRuntime.predict_from_path](../python/runtime/dinomaly_runtime.py) |
| VMamba 탐지·이상 | [TrainWorker](../gui/core/trainer.py)의 `_build_model`, `_train_one_epoch`, `_training_batch_loss` | `_run_custom_inference` |

모든 `_run_…_inference` 메서드는 [inference_engine.py](../gui/core/inference_engine.py)에 있습니다. 기본 분류·분할은 [build_builtin_model](../python/models/builtin_models.py)에서 조립합니다. 일반 체크포인트는 [load_custom_model](../python/export/checkpoint_spec.py)이 구조를 복원합니다. LibreYOLO 계열은 [build_upstream_model 및 load_upstream_checkpoint](../python/models/upstream_models.py)를 확인하세요.

## 분류 15개

| 등록 ID | 학습 경로 | 구조와 첫 중단점 |
|---|---|---|
| `efficientnet_b0`, `efficientnet_b1` | EfficientNet | [efficientnet.py](../python/models/efficientnet.py) · `EfficientNet.forward`, `MBConv.forward` |
| `resnet18`, `resnet50`, `convnext_v1_tiny` | 기본 분류 | [builtin_models.py](../python/models/builtin_models.py) · `_classification_model`, `_torchvision_base`에서 외부 `torchvision.models` 구성 |
| `libreyolo_classify_mobilenetv4_small`, `libreyolo_classify_mobilenetv4_medium` | LibreYOLO | 외부 `libreyolo.LibreMobileNetV4` · [configure_classifier](../python/models/libreyolo_classification.py)에서 입력 처리 연결 |
| `dinov2_vits14_cls`, `dinov2_vitb14_cls`, `dinov2_vitl14_cls` | 기본 분류 | [DinoV2Classifier](../python/models/builtin_models.py) → [DinoV2ViT.forward](../python/models/dinov2.py) |
| `siglip2_so400m_cls` | 기본 분류 | [SigLIP2Classifier.forward](../python/models/siglip2_classifier.py) · 외부 `timm` 비전 백본 |
| `vmamba_tiny_cls`, `vmamba_small_cls`, `vmamba_base_cls`, `vmamba_cnn_cls` | 기본 분류 | [VMambaTask.forward](../python/models/vmamba.py) · 마지막 특징 평균과 선형층 |

## 객체 탐지 9개

| 등록 ID | 학습 경로 | 구조와 첫 중단점 |
|---|---|---|
| `libreyolo_detect_dfine_nano` | LibreYOLO | 외부 `libreyolo.LibreDFINE` · [configure_detector](../python/models/native_detection.py) |
| `libreyolo_detect_9t` | LibreYOLO | 외부 `libreyolo.LibreYOLO9` · [detector_pixels](../python/models/native_detection.py) |
| `re_detr_v4_small`, `re_detr_v4_medium`, `re_detr_v4_large` | LibreYOLO | 외부 `libreyolo.LibreRTDETRv4` · [모델 ID와 크기](../python/models/upstream_models.py), [좌표 복원](../python/models/native_detection.py)의 `source_frame_outputs` |
| `vmamba_tiny_detect`, `vmamba_small_detect`, `vmamba_base_detect`, `vmamba_cnn_detect` | VMamba 탐지·이상 | [make_backbone](../python/models/vmamba.py) → [CustomCSP.forward 및 DetectionHead](../python/models/model.py) |

## 분할 29개

표의 SAM2 외에는 모두 **기본 분할** 경로를 사용합니다. 패치와 전체 이미지의 확률 계산은 [inference_engine.py](../gui/core/inference_engine.py)의 `_patch_probabilities`, `_tiled_probabilities`, `_whole_probabilities`를 확인하세요. 손실 계산은 [SegmentationLoss.forward](../python/train/segmentation_loss.py)와 모델별 `compute_training_loss` 또는 `forward_train` 분기를 확인합니다.

| 등록 ID | 구조와 첫 중단점 |
|---|---|
| `unet_lite` | [UNetLite.forward](../python/models/builtin_models.py) |
| `unet_resnet18`, `unet_mobilenetv2`, `deeplabv3plus_resnet34` | [builtin_models.py](../python/models/builtin_models.py) · `UNetResNet18`, `UNetMobileNetV2`, `DeepLabV3PlusResNet34`의 `forward`. 백본은 외부 `torchvision` |
| `unet_mobilenetv4_small`, `unet_efficientnet_b1`, `unet_shufflenetv2` | [ThinUNet](../python/models/segmentation_models.py) · 앞 두 모델은 `_TimmEncoder`와 외부 `timm`, 마지막은 `_ShuffleEncoder`와 외부 `torchvision` |
| `cracksegnet` | [CrackSegNetStudio.forward](../python/models/cracksegnet.py) |
| `bisenetv2` | [BiSeNetV2Segmenter](../python/models/segmentation_models.py) → [BiSeNetV2](../python/models/segmentation_backbones/bisenetv2.py) |
| `stdc1` | [STDCSegmenter](../python/models/segmentation_models.py) → [BiSeNet](../python/models/segmentation_backbones/stdc_model.py) → [STDCNet813](../python/models/segmentation_backbones/stdcnet.py) |
| `dinov2_vits14` | [DinoV2Segmentation.forward](../python/models/dinov2_segmentation.py) · 같은 파일의 `DinoV2SmallBackbone` 사용 |
| `dinov2_vits14_seg`, `dinov2_vitb14_seg`, `dinov2_vitb14_reg_seg` | [DinoV2Segmenter 및 DinoDetailSegmenter.forward](../python/models/builtin_models.py) → [DinoV2ViT.forward](../python/models/dinov2.py). `vitb14_reg`는 레지스터 토큰 4개 사용 |
| `dinov3_vitb16_seg` | [DinoV3Backbone.forward](../python/models/dinov3_segmentation.py)에서 외부 `transformers.DINOv3ViTModel` 사용 · [DinoDetailSegmenter](../python/models/builtin_models.py)로 분할 |
| `mask2former_swin_small`, `segformer_b2` | [TransformerSegmenter](../python/models/transformer_segmenters.py)의 `_outputs`, `compute_training_loss` · 외부 `transformers`의 Mask2Former와 SegFormer |
| `efficientvit_b0_seg`, `efficientvit_b1_seg` | [EfficientViTSegmenter.forward](../python/models/modern_segmentation.py) · 외부 `timm` |
| `sctnet_s` | [SCTNetSegmenter](../python/models/modern_segmentation.py) → [SCTNet](../python/models/segmentation_backbones/sctnet.py) |
| `eomt_dinov2_small` | [EoMTSegmenter](../python/models/eomt.py) · [DINOv2 백본](../python/models/dinov2.py), 외부 `timm`의 `LayerNorm2d` |
| `sam2_hiera_tiny`, `sam2_hiera_small`, `sam2_hiera_base_plus`, `sam2_hiera_large` | **SAM2** · [load_sam2_pretrained 및 load_sam2_checkpoint](../python/models/sam2_assets.py)에서 외부 `sam2` 구성. 원본 크기 입력은 [sam2_native.py](../python/models/sam2_native.py) |
| `vmamba_tiny_seg`, `vmamba_small_seg`, `vmamba_base_seg`, `vmamba_cnn_seg` | [VMambaTask.forward](../python/models/vmamba.py) · 여러 단계 특징과 세부 경로를 합치는 디코더 |

## 이상 탐지 7개

| 등록 ID | 학습 경로 | 구조와 첫 중단점 |
|---|---|---|
| `patchcore_wide_resnet50_2`, `patchcore_resnet18` | PatchCore | [PatchCoreBackbone, PatchCore.fit 및 predict](../python/models/patchcore.py) · [torchvision 백본 선택](../python/models/patchcore_weights.py) |
| `dinomaly_vits14` | Dinomaly | [Dinomaly.forward](../python/models/dinomaly.py) · 이상 점수와 임계값은 [DinomalyRuntime](../python/runtime/dinomaly_runtime.py) |
| `vmamba_tiny_anomaly`, `vmamba_small_anomaly`, `vmamba_base_anomaly`, `vmamba_cnn_anomaly` | VMamba 탐지·이상 | [make_backbone](../python/models/vmamba.py) → [CustomCSP.forward 및 AnomalyHead](../python/models/model.py) · 정상 영상 재구성 |

VMamba의 [등록 분기](../python/models/vmamba_catalog.py)는 분류·분할과 탐지·이상의 학습 경로를 구분합니다. [vmamba.py](../python/models/vmamba.py)의 `VMamba`는 Tiny·Small·Base, `HybridBackbone`은 Studio CNN 변형입니다. 탐지·이상 모델에서 `CustomCSP`가 보이면 `vmamba_model_id`와 `self.backbone`으로 실제 백본을 확인하세요.

## 중단점이 걸리지 않을 때

작업 프로세스에서 아래 식을 PyCharm 디버거의 식 평가 창에 입력하세요. 현재 중단한 줄에 존재하는 변수만 사용합니다.

```python
# webapp/worker.py에서 engine을 만든 뒤
__import__("sys").executable
type(engine).__name__
__import__("inspect").getfile(type(engine))

# 일반 PyTorch 체크포인트에서 engine.model이 설정된 경우
__import__("inspect").getfile(type(engine.model))
```

외부 라이브러리를 쓴 모델은 해당 인터프리터의 패키지 폴더가 표시될 수 있습니다. 모델 소스 변경은 이미 저장한 ONNX 파일에 반영되지 않습니다. 변경을 배포하려면 내보내기를 다시 하고, 구조가 바뀐 경우 기존 가중치와의 호환성을 먼저 확인하세요.
