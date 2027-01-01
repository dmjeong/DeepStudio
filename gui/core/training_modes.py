"""학습 엔진과 태스크별 지원 옵션의 공통 계약."""

import json
from pathlib import Path
from python.models.vmamba_catalog import BUILTIN_IDS, DENSE_IDS, HYBRID_IDS, MODELS as VMAMBA_MODELS

MODE_LABELS = {
    "vmamba_finetune": "VMamba ImageNet 백본으로 시작",
    "vmamba_transfer": "VMamba 로컬 가중치로 시작",
    "vmamba_scratch": "VMamba 처음부터 학습",
    "efficientnet_finetune": "EfficientNet 사전학습 모델로 시작",
    "efficientnet_transfer": "EfficientNet 내 가중치로 추가 학습",
    "efficientnet_resume": "EfficientNet 중단한 학습 재개",
    "efficientnet_scratch": "EfficientNet 무작위 초기화로 시작",
    "builtin_finetune": "선택 모델의 사전학습 가중치로 시작",
    "builtin_transfer": "선택 모델의 로컬 가중치로 시작",
    "builtin_resume": "중단한 학습 재개",
    "builtin_scratch": "선택 모델을 무작위 초기화로 시작",
    "upstream_finetune": "선택 모델의 사전학습 가중치로 시작",
    "upstream_transfer": "선택 모델의 로컬 가중치로 시작",
    "upstream_resume": "선택 모델의 중단한 학습 재개",
    "upstream_scratch": "선택 모델을 무작위 초기화로 시작",
    "sam2_finetune": "SAM2 기본 제공 가중치로 프롬프트 마스크 미세조정",
    "sam2_transfer": "SAM2 로컬 미세조정 체크포인트로 시작",
    "custom": "Custom CSP",
}
MODE_HELP = {
    "vmamba_finetune": "선택한 VMamba의 ImageNet 백본에 검사 헤드를 연결합니다.",
    "vmamba_transfer": "같은 백본의 Studio 체크포인트 또는 T·S·B 공식 백본을 지정하세요.",
    "vmamba_scratch": "선택한 VMamba의 모든 가중치를 새로 학습합니다.",
    "efficientnet_finetune": "B0/B1에 ImageNet 가중치를 검증 후 로드하고 내 클래스 분류기를 학습합니다.",
    "efficientnet_transfer": "로컬 가중치에서 새 학습을 시작합니다. 클래스가 다르면 분류기를 교체합니다.",
    "efficientnet_resume": "중단한 학습의 모델, optimizer, 스케줄러와 난수 상태를 복원합니다.",
    "efficientnet_scratch": "선택한 EfficientNet B0/B1 구조를 무작위 초기화하고 처음부터 학습합니다.",
    "builtin_finetune": "선택한 모델의 설치본 사전학습 가중치를 검증 후 로드합니다. DINOv2는 LVD-142M, 나머지는 ImageNet 백본입니다. 분할 헤드는 새로 학습합니다.",
    "builtin_transfer": "같은 모델의 Deep Vision Studio 체크포인트 또는 해당 모델의 공식 백본 .pth를 선택하세요. 새 데이터의 클래스로 학습을 시작합니다.",
    "builtin_resume": "같은 모델의 last.pt와 best.pt로 옵티마이저·학습 상태를 복원합니다.",
    "builtin_scratch": "선택한 기본 모델 구조를 무작위 초기화하고 처음부터 학습합니다.",
    "upstream_finetune": "선택한 기본 제공 모델의 공식 사전학습 가중치로 시작합니다.",
    "upstream_transfer": "같은 모델군의 로컬 checkpoint를 사용해 새 데이터로 학습합니다.",
    "upstream_resume": "같은 모델군의 last.pt를 복원해 학습을 이어갑니다.",
    "upstream_scratch": "선택한 모델의 동일한 upstream 구조를 무작위 초기화하고 처음부터 학습합니다.",
    "sam2_finetune": "설치본에 포함된 SAM2.1 가중치에서 시작합니다. semantic mask의 각 전경 클래스를 양성 점과 이진 객체 마스크로 바꿔 prompt encoder와 mask decoder를 학습합니다.",
    "sam2_transfer": "같은 SAM2 Hiera 변형의 Deep Vision Studio SAM2 미세조정 체크포인트(.pt)를 선택해 새 데이터로 이어서 학습합니다.",
    "custom": "자체 CSP 구조. 초기 가중치가 없으면 무작위 초기화합니다.",
}

LOCAL_TRANSFORMER_TEACHERS = frozenset({"mask2former_swin_small", "segformer_b2", "dinov3_vitb16_seg"})

BUILTIN_ADAPTER_IDS = BUILTIN_IDS | LOCAL_TRANSFORMER_TEACHERS | frozenset({
    "resnet18", "resnet50", "convnext_v1_tiny", "dinomaly_vits14",
    "deeplabv3plus_resnet34", "unet_resnet18", "dinov2_vits14",
    "dinov2_vits14_cls", "dinov2_vitb14_cls", "dinov2_vitl14_cls", "siglip2_so400m_cls",
    "dinov2_vits14_seg", "dinov2_vitb14_seg", "dinov2_vitb14_reg_seg",
    "unet_lite", "unet_mobilenetv2", "cracksegnet",
    "efficientvit_b0_seg", "efficientvit_b1_seg", "sctnet_s", "eomt_dinov2_small",
    "unet_mobilenetv4_small", "unet_shufflenetv2", "unet_efficientnet_b1", "bisenetv2", "stdc1",
})
# 사전학습 가중치가 없는 기본 모델 (python/builtin_models.SCRATCH_ONLY_MODELS와 같은 목록)
BUILTIN_SCRATCH_ONLY_IDS = (HYBRID_IDS & BUILTIN_IDS) | frozenset({"unet_lite", "cracksegnet"})

UPSTREAM_ADAPTER_IDS = frozenset({
    "libreyolo_classify_mobilenetv4_small", "libreyolo_detect_9t",
    "libreyolo_classify_mobilenetv4_medium", "libreyolo_detect_dfine_nano",
    "re_detr_v4_small", "re_detr_v4_medium", "re_detr_v4_large",
})

SAM2_ADAPTER_IDS = frozenset({
    "sam2_hiera_tiny", "sam2_hiera_small", "sam2_hiera_base_plus",
    "sam2_hiera_large",
})


def training_engine_name(mode):
    if mode not in MODE_LABELS:
        raise ValueError("지원하지 않는 학습 모드입니다. 현재 엔진을 선택하세요.")
    if str(mode).startswith("efficientnet"):
        return "efficientnet"
    if str(mode).startswith("builtin"):
        return "builtin"
    if str(mode).startswith("sam2"):
        return "sam2"
    return "upstream" if str(mode).startswith("upstream") else "custom"


def validate_mask2former_num_queries(value):
    if type(value) is not int or not 1 <= value <= 100:
        raise ValueError("Mask2Former 마스크 후보 수는 1~100 사이의 정수여야 합니다.")


def training_capabilities(task, mode, anomaly_method="patchcore", *, model_id=""):
    if task == "obb":
        raise ValueError("회전 박스 데이터 편집은 지원하지만 OBB 학습 엔진은 제공하지 않습니다.")
    if task not in {"classify", "segment", "detect", "anomaly"}:
        raise ValueError("태스크 오류")
    if model_id in VMAMBA_MODELS:
        if task != VMAMBA_MODELS[model_id][1]:
            raise ValueError("VMamba 모델과 태스크가 일치하지 않습니다.")
        if model_id in DENSE_IDS:
            if mode not in {"vmamba_scratch", "vmamba_transfer", "vmamba_finetune"}:
                raise ValueError("VMamba 학습 모드를 선택하세요.")
            if mode == "vmamba_finetune" and model_id in HYBRID_IDS:
                raise ValueError("CNN + VSS는 ImageNet 가중치가 없습니다.")
            if task == "anomaly" and anomaly_method != "reconstruction":
                raise ValueError("VMamba 이상 탐지는 재구성 방식만 지원합니다.")
        elif not mode.startswith("builtin_"):
            raise ValueError("VMamba 분류·분할은 기본 모델 학습 모드를 선택하세요.")
    elif mode.startswith("vmamba_"):
        raise ValueError("VMamba 탐지·이상 탐지 모델을 선택하세요.")
    engine = "dinomaly" if model_id == "dinomaly_vits14" else "custom" if task == "anomaly" else training_engine_name(mode)
    if engine == "dinomaly" and (task != "anomaly" or mode not in {"builtin_finetune", "builtin_transfer", "builtin_resume"}):
        raise ValueError("Dinomaly는 이상 탐지의 사전학습·로컬 가중치·재개 모드를 사용하세요")
    if engine == "builtin" and model_id not in BUILTIN_ADAPTER_IDS:
        raise ValueError("선택한 모델은 기본 모델의 사전학습 모드를 지원하지 않습니다.")
    if mode == "builtin_finetune" and model_id in (BUILTIN_SCRATCH_ONLY_IDS | {"segformer_b2", "dinov3_vitb16_seg"}):
        raise ValueError("선택 모델은 기본 사전학습 파일이 없습니다. 처음부터 학습하거나 이전 학습 결과를 선택하세요.")
    if engine == "upstream" and model_id not in UPSTREAM_ADAPTER_IDS:
        raise ValueError("선택한 모델은 upstream native 학습 모드를 지원하지 않습니다.")
    if engine == "sam2" and model_id not in SAM2_ADAPTER_IDS:
        raise ValueError("선택한 모델은 SAM2 prompt 미세조정 모드를 지원하지 않습니다.")
    if engine == "sam2" and task != "segment":
        raise ValueError("SAM2는 분할 태스크만 지원합니다.")
    if engine == "efficientnet" and task != "classify":
        raise ValueError("EfficientNet은 분류 태스크만 지원")
    patchcore = task == "anomaly" and anomaly_method == "patchcore" and engine != "dinomaly"
    # Native builtin training installs bounded hooks. Other engines have separate adapters.
    separate_adapter = model_id in BUILTIN_ADAPTER_IDS | UPSTREAM_ADAPTER_IDS | SAM2_ADAPTER_IDS
    return {
        "engine": engine,
        "domain_normalization": task == "segment" and engine == "builtin",
        "unet_c2psa": task == "segment" and engine == "builtin" and model_id in {"unet_lite", "unet_resnet18"},
        "distillation": ((task == "classify" and engine in {"builtin", "efficientnet"})
                         or (task == "segment" and engine == "builtin")),
        "patch_training": engine == "dinomaly" or (task == "segment" and engine != "sam2") or (engine == "upstream" and task in {"classify", "detect"}),
        "small_object_coverage": task == "detect" and engine == "upstream",
        "detection_foreground_supervision": task == "detect" and engine == "custom" and (not model_id or model_id in DENSE_IDS),
        "original_size_training": (
            not model_id or model_id in DENSE_IDS | BUILTIN_ADAPTER_IDS | UPSTREAM_ADAPTER_IDS | SAM2_ADAPTER_IDS
            or model_id in {"efficientnet_b0", "efficientnet_b1", "patchcore_resnet18", "patchcore_wide_resnet50_2"}
        ),
        "models": ["efficientnet_b0", "efficientnet_b1"] if engine == "efficientnet" else [],
        "resume": mode.endswith("_resume") and (task != "anomaly" or engine == "dinomaly"),
        "input_channels": [3] if engine in {"sam2", "upstream"} else [1, 3],
        "augmentation": ["horizontal_flip", "rotation", "color_jitter"] if patchcore or engine == "dinomaly" or task in {"classify", "segment"} or (task == "detect" and engine == "upstream") else [],
        "layer_debug": engine == "builtin" or (not patchcore and not separate_adapter and model_id not in DENSE_IDS),
        "layer_debug_reason": "레이어 관찰은 기본 분류·분할, EfficientNet과 Custom CSP에서 지원합니다. 선택한 모델의 학습 경로에는 연결되어 있지 않습니다.",
        "default_layer_patterns": "auto" if engine == "builtin" else "features.0,features.1.*,classifier.1" if engine == "efficientnet" else "backbone.stem,backbone.stage1,backbone.stage4",
    }


def validate_training_options(project, *, require_runnable=True):
    cfg = project.training
    if project.task == "obb" and not require_runnable:
        capabilities = {
            "engine": "custom",
            "models": [],
            "resume": False,
            "input_channels": [1, 3],
            "augmentation": [],
            "layer_debug": False,
            "layer_debug_reason": "OBB 학습 엔진은 제공하지 않습니다.",
            "default_layer_patterns": "",
        }
    else:
        capabilities = training_capabilities(project.task, cfg.training_mode, cfg.anomaly_method,
                                             model_id=getattr(project.model, "model_id", ""))
    model_id = getattr(project.model, "model_id", "")
    if model_id == "mask2former_swin_small" and cfg.training_mode != "builtin_resume":
        validate_mask2former_num_queries(cfg.mask2former_num_queries)
    if getattr(cfg, "teacher_checkpoint", "") and not capabilities.get("distillation"):
        raise ValueError("교사 증류는 기본 분류·분할 모델과 EfficientNet 학습에서 지원합니다.")
    if cfg.training_mode in {"vmamba_transfer", "builtin_transfer", "builtin_resume", "upstream_transfer", "upstream_resume", "sam2_transfer"} and require_runnable:
        source = getattr(project.model, "pretrained_weights", "")
        if not source or not Path(source).is_file():
            if model_id == "dinov3_vitb16_seg" and cfg.training_mode == "builtin_transfer":
                raise ValueError("공식 DINOv3 ViT-B/16 .pth, model.safetensors 또는 이 모델의 Studio 체크포인트(.pt)를 선택하세요.")
            raise ValueError("선택 모델의 로컬 가중치 파일(.pt/.pth)이 필요합니다.")
    if project.task == "anomaly" and cfg.anomaly_method == "patchcore" and model_id:
        expected_backbones = {
            "patchcore_wide_resnet50_2": "wide_resnet50_2",
            "patchcore_resnet18": "resnet18",
        }
        expected = expected_backbones.get(model_id)
        if expected is not None and cfg.patchcore_backbone != expected:
            raise ValueError(
                f"선택한 PatchCore 모델 {model_id}의 백본은 {expected}이지만 "
                f"학습 설정은 {cfg.patchcore_backbone}입니다. 모델과 백본을 동일하게 선택하세요."
            )
    if model_id:
        # Built-in adapters keep their input/task contract
        # in one registry.  Container packs validate their own contract after
        # installation, so an unknown legacy/pack id remains loadable here.
        try:
            from core.model_registry import registry_with_installed_packs
            registry, _ = registry_with_installed_packs()
            spec = registry.get(model_id)
        except (ImportError, KeyError, ValueError):
            spec = None
        legacy_reconstruction = (project.task == "anomaly" and cfg.anomaly_method == "reconstruction"
                                 and model_id in {"patchcore_resnet18", "patchcore_wide_resnet50_2"})
        if spec is not None and not legacy_reconstruction and not (project.task == "anomaly" and
                                                                   cfg.anomaly_method == "patchcore"):
            if spec.task != project.task:
                raise ValueError(f"선택한 모델 {model_id}은 {project.task} 태스크와 맞지 않습니다.")
            if cfg.in_channels not in spec.input_channels:
                raise ValueError(f"선택한 모델 {model_id}은 입력 채널 {cfg.in_channels}을 지원하지 않습니다.")
            # Container-only catalog entries must never fall through to the
            # legacy Custom CSP engine.  The installed pack is deliberately a
            # project setting so a saved project can be reproduced offline.
            if require_runnable and "container" in spec.runtimes and "windows_native" not in spec.runtimes:
                pack_path = getattr(project.model, "pack_path", "")
                if not isinstance(pack_path, str) or not pack_path.strip():
                    raise ValueError(
                        f"{spec.display_name}은 설치된 Docker 모델 팩에서만 학습할 수 있습니다. "
                        "모델 팩을 설치하고 pack_path를 지정하세요."
                    )
                pack_root = Path(pack_path).expanduser()
                if not pack_root.is_absolute() or pack_root.is_symlink() or not pack_root.is_dir():
                    raise ValueError("모델 팩 경로는 검증된 절대 디렉터리여야 합니다.")
                try:
                    pack_root = pack_root.resolve(strict=True)
                    manifest_path = pack_root / "manifest.json"
                    if manifest_path.is_symlink() or not manifest_path.is_file():
                        raise ValueError("설치된 모델 팩의 manifest.json이 없습니다.")
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                    raise ValueError("설치된 모델 팩 manifest.json을 읽을 수 없습니다.") from exc
                if not isinstance(manifest, dict) or manifest.get("model_id") != model_id:
                    raise ValueError("프로젝트 모델 ID와 설치된 모델 팩이 일치하지 않습니다.")
    original_size = getattr(cfg, "original_size_training", False)
    if type(original_size) is not bool:
        raise ValueError("원본 크기 학습 옵션은 boolean 필요")
    if original_size:
        if model_id in SAM2_ADAPTER_IDS and getattr(cfg, "patchcore_crop_enabled", False):
            raise ValueError("SAM2 원본 크기 학습에는 중앙 크롭을 끄고 같은 크기의 이미지와 마스크를 사용하세요.")
        if getattr(cfg, "patch_training", False):
            raise ValueError("원본 크기 학습과 패치 학습은 함께 사용할 수 없습니다.")
        if not capabilities.get("original_size_training", False):
            raise ValueError("선택한 모델은 원본 크기 학습을 지원하지 않습니다.")
    if getattr(cfg, "patch_training", False):
        if not capabilities.get("patch_training", False):
            raise ValueError("이 모델의 학습 경로는 패치 학습을 지원하지 않습니다")
        if capabilities["engine"] == "upstream":
            from dataset.native_patches import patch_contract
            from models.upstream_models import get_upstream_spec
            patch_contract(project.task, get_upstream_spec(model_id).input_size, cfg.patch_scale, cfg.batch_size)
    if type(getattr(cfg, "patches_per_image", 0)) is not int or not 0 <= cfg.patches_per_image <= 256:
        raise ValueError("이미지당 학습 패치는 0~256 정수 필요")
    coverage = getattr(cfg, "small_object_coverage", False)
    foreground = getattr(cfg, "detection_foreground_supervision", False)
    if type(coverage) is not bool or type(foreground) is not bool:
        raise ValueError("객체 탐지 학습 옵션은 boolean 필요")
    if coverage and (not capabilities.get("small_object_coverage", False) or
                     not getattr(cfg, "patch_training", False) or not cfg.patches_per_image):
        raise ValueError("작은 물체가 포함된 패치 우선 선택은 지원되는 탐지 모델의 패치 개수를 지정해야 사용할 수 있습니다.")
    if foreground and not capabilities.get("detection_foreground_supervision", False):
        raise ValueError("전경 보조 학습은 Custom CSP와 VMamba 객체 탐지에서 지원합니다.")
    if type(cfg.efficientnet_no_decay) is not bool:
        raise ValueError("EfficientNet weight decay 제외 옵션은 boolean 필요")
    if capabilities["engine"] == "efficientnet" and cfg.efficientnet_model not in capabilities["models"]:
        raise ValueError("EfficientNet B0 또는 B1 선택 필요")
    c2psa = getattr(cfg, "unet_c2psa", False)
    if type(c2psa) is not bool or (c2psa and not capabilities.get("unet_c2psa")):
        raise ValueError("C2PSA는 U-Net Lite와 U-Net ResNet18에서만 지원합니다.")
    if cfg.normalization_mode not in ("imagenet", "train"):
        raise ValueError("입력 정규화는 imagenet 또는 train을 선택하세요.")
    if cfg.normalization_mode == "train" and not capabilities.get("domain_normalization"):
        raise ValueError("학습 영상 정규화는 내장 분할 모델에서 지원합니다.")
    if type(cfg.layer_debug_per_epoch) is not bool:
        raise ValueError("에폭별 레이어 관찰 설정을 확인하세요.")
    if type(cfg.layer_debug_enabled) is not bool:
        raise ValueError("레이어 관찰 활성화는 boolean 필요")
    if type(cfg.layer_debug_batches) is not int or not 1 <= cfg.layer_debug_batches <= 10:
        raise ValueError("레이어 관찰 배치는 1~10 정수 필요")
    if not isinstance(cfg.layer_debug_patterns, str) or len(cfg.layer_debug_patterns) > 1024:
        raise ValueError("레이어 패턴은 1024자 이하 문자열 필요")
    patterns = [part.strip() for part in cfg.layer_debug_patterns.split(",") if part.strip()]
    if cfg.layer_debug_enabled:
        if not capabilities["layer_debug"]:
            raise ValueError(capabilities["layer_debug_reason"])
        if not patterns or len(patterns) > 16:
            raise ValueError("레이어 이름 패턴을 1~16개 입력하세요")
    if not capabilities["resume"] and not (project.task == "anomaly" and cfg.anomaly_method == "patchcore"):
        if cfg.augmentation.vertical_flip or cfg.augmentation.mixup_alpha:
            raise ValueError("현재 학습 엔진의 수직 반전과 Mixup은 미지원입니다. 저장된 두 값을 0으로 변경하세요.")
    return capabilities
