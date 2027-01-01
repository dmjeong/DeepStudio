"""Headless model-specific training choices for the Windows desktop form."""

from copy import deepcopy
from dataclasses import asdict
import math
from pathlib import Path
from types import SimpleNamespace

from core.model_registry import installed_model_path, registry_with_installed_packs
from core.model_selection import LABELS, available_metrics, selection_policy
from core.project import AugmentationConfig, ModelConfig, TrainingConfig
from core.training_modes import (
    BUILTIN_ADAPTER_IDS, BUILTIN_SCRATCH_ONLY_IDS, MODE_HELP, MODE_LABELS, SAM2_ADAPTER_IDS, UPSTREAM_ADAPTER_IDS,
    training_capabilities, validate_training_options,
)
from models.vmamba_catalog import DENSE_IDS, HYBRID_IDS, MODELS as VMAMBA_MODELS
from models.builtin_assets import ASSET_FILES, builtin_asset_path, required_pretrained_asset


EFFICIENTNET_IDS = frozenset({"efficientnet_b0", "efficientnet_b1"})
# Native workers use the catalog canvas (also for patches) unless training at original size.
FIXED_INPUT_IDS = UPSTREAM_ADAPTER_IDS | SAM2_ADAPTER_IDS
PATCHCORE_BACKBONES = {
    "patchcore_resnet18": "resnet18",
    "patchcore_wide_resnet50_2": "wide_resnet50_2",
}
MODEL_OPTIONS = ("model_id", "pretrained_weights", "freeze_backbone", "backbone_lr_mult")
OPTION_DEFAULTS = {**asdict(TrainingConfig()),
                   **{key: getattr(ModelConfig(), key) for key in MODEL_OPTIONS}}
POSITIVE_INTS = {"batch_size", "epochs", "input_size", "in_channels", "mask2former_num_queries",
                 "patchcore_crop_height", "patchcore_crop_width", "patchcore_max_candidates",
                 "patchcore_max_memory_bank", "patchcore_n_neighbors", "layer_debug_batches"}
NONNEGATIVE_INTS = {"early_stop_patience", "warmup_epochs", "patches_per_image", "patchcore_augmentation_views"}


def _native_modes(task, model_id):
    if task == "obb":
        return ()
    if model_id in EFFICIENTNET_IDS or (not model_id and task == "classify"):
        modes = ("efficientnet_finetune", "efficientnet_transfer", "efficientnet_resume", "efficientnet_scratch")
        return modes if model_id else (*modes, "custom")
    if model_id in DENSE_IDS:
        modes = ("vmamba_scratch", "vmamba_transfer")
        return modes if model_id in HYBRID_IDS else ("vmamba_finetune", *modes)
    if model_id in UPSTREAM_ADAPTER_IDS:
        return ("upstream_finetune", "upstream_transfer", "upstream_resume", "upstream_scratch")
    if model_id in SAM2_ADAPTER_IDS:
        return ("sam2_finetune", "sam2_transfer")
    if model_id == "dinomaly_vits14":
        return ("builtin_finetune", "builtin_transfer", "builtin_resume")
    if model_id in BUILTIN_SCRATCH_ONLY_IDS or model_id == "segformer_b2":
        return ("builtin_scratch", "builtin_transfer", "builtin_resume")
    if model_id == "dinov3_vitb16_seg":
        return ("builtin_transfer", "builtin_scratch", "builtin_resume")
    if model_id in BUILTIN_ADAPTER_IDS:
        keys = ("builtin_finetune", "builtin_transfer", "builtin_scratch", "builtin_resume")
        return tuple(key for key in keys if _accept_mode(task, key, model_id))
    if model_id in PATCHCORE_BACKBONES or (not model_id and task in {"detect", "segment", "anomaly"}):
        return ("custom",)
    return ()


def _accept_mode(task, mode, model_id):
    try:
        training_capabilities(task, mode, model_id=model_id)
    except ValueError:
        return False
    return True


def _extension_pack(spec):
    if not spec:
        return False
    return (("container" in spec.runtimes and "windows_native" not in spec.runtimes)
            or spec.metadata.get("runtime_requirements", {}).get("windows_api") == 1)


def _has_training(spec):
    return bool({"train", "fit"} & spec.capabilities)


def _models(project, registry):
    values = registry.list(project.task, surface="desktop")
    models = []
    for spec in values:
        extension = _extension_pack(spec)
        pack = installed_model_path(spec.model_id) if extension else None
        operation = "pack_train" if extension else "train"
        runnable = _has_training(spec) and bool(pack if extension else _native_modes(project.task, spec.model_id))
        models.append({"model_id": spec.model_id, "display_name": spec.display_name, "operation": operation,
                       "runnable": runnable, "pack_path": str(pack) if pack else None,
                       "reason": "" if runnable else "설치된 학습 실행기 또는 모델 팩을 확인하세요."})
    if project.task == "detect" or (project.task != "obb" and not project.model.model_id):
        models.append({"model_id": "", "display_name": "Custom CSP" if project.task == "detect" else "기존 기본 모델",
                       "operation": "train", "runnable": True, "pack_path": None, "reason": ""})
    return models


def _configure_selection(project, model_id, spec):
    cfg, model = project.training, project.model
    changed = model_id != model.model_id
    if changed:
        model.pretrained_weights = ""
        model.pack_path = ""
        cfg.teacher_checkpoint = ""
        cfg.layer_debug_enabled = False
        cfg.unet_c2psa = False
        if project.task != "segment" or model_id not in BUILTIN_ADAPTER_IDS:
            cfg.normalization_mode = "imagenet"
        cfg.patch_training = False
        cfg.small_object_coverage = False
        cfg.detection_foreground_supervision = False
    if spec and (changed or model_id in FIXED_INPUT_IDS):
        cfg.input_size = spec.input_size[0]
    model.model_id = model_id
    if spec and cfg.in_channels not in spec.input_channels:
        cfg.in_channels = spec.input_channels[0]
    if model_id in VMAMBA_MODELS and changed:
        # A batch of 16 from a small CNN can exhaust GPU memory with an SS2D encoder.
        cfg.batch_size = min(cfg.batch_size, 2 if model_id not in HYBRID_IDS else 8)
        model.freeze_backbone = False
    if model_id in DENSE_IDS and project.task == "anomaly":
        cfg.anomaly_method = "reconstruction"
    if model_id in EFFICIENTNET_IDS:
        cfg.efficientnet_model = model_id
    if model_id in PATCHCORE_BACKBONES and (changed or cfg.anomaly_method != "reconstruction"):
        cfg.anomaly_method = "patchcore"
        if cfg.patchcore_backbone != PATCHCORE_BACKBONES[model_id]:
            # Loading a previous bank would silently restore the old backbone.
            cfg.patchcore_weights = ""
            cfg.patchcore_append = False
        cfg.patchcore_backbone = PATCHCORE_BACKBONES[model_id]
    if model_id == "dinomaly_vits14":
        cfg.anomaly_method = "dinomaly"


def _configure_patchcore_fit(project):
    # Legacy projects may have an empty model ID or a PatchCore ID with reconstruction.
    cfg = project.training
    if project.task != "anomaly" or cfg.anomaly_method != "patchcore":
        return False
    cfg.epochs, cfg.use_amp = 1, False
    if cfg.patchcore_weight_source == "imagenet":
        cfg.patchcore_weights = ""
    return True


def _validate_patchcore(cfg):
    from dataset.center_crop import configured_center_crop

    configured_center_crop(cfg)
    if not 0 < cfg.patchcore_sampling_ratio <= 1:
        raise ValueError("PatchCore 코어셋 비율은 0보다 크고 1 이하여야 합니다.")
    if not 0 <= cfg.patchcore_augmentation_views <= 10 or cfg.patchcore_seed < 0:
        raise ValueError("PatchCore 정상 증강 반복은 0~10, 시드는 0 이상의 정수여야 합니다.")
    if cfg.patchcore_augmentation_views:
        from dataset.patchcore_augmentation import augmentation_config

        augmentation_config(cfg.augmentation)
    source = cfg.patchcore_weight_source
    if source not in ("imagenet", "backbone", "patchcore"):
        raise ValueError("지원하지 않는 PatchCore 가중치 소스입니다.")
    if cfg.patchcore_append and source != "patchcore":
        raise ValueError("메모리 뱅크에 추가하려면 기존 PatchCore 체크포인트를 선택하세요.")
    if source != "imagenet":
        path = Path(cfg.patchcore_weights)
        if not path.is_absolute() or not path.is_file():
            raise ValueError("PatchCore 학습 상세 설정에서 로컬 가중치 파일을 선택하세요.")


def training_asset_id(project, mode):
    cfg, model = project.training, project.model
    return required_pretrained_asset(project.task, mode, model.model_id, efficientnet_model=cfg.efficientnet_model,
                                     anomaly_method=cfg.anomaly_method, patchcore_source=cfg.patchcore_weight_source,
                                     patchcore_backbone=cfg.patchcore_backbone)


def _mode_asset(project, mode):
    key = training_asset_id(project, mode)
    if not key:
        return None
    try:
        path = str(builtin_asset_path(key, verify=False))
    except (OSError, RuntimeError, ValueError):
        path = None
    from studio_bridge.weights import offline_install_root
    return {"id": key, "path": path, "file": Path(ASSET_FILES[key]).name,
            "offline": bool(offline_install_root()),
            "status": "present_unverified" if path else "missing"}


def _best_choices(task, mode, capabilities):
    """Send both the persisted key and the engine's actual selection rule to WPF."""
    engine = capabilities["engine"]
    fixed = None
    if capabilities.get("patchcore"):
        fixed = "정상 특징을 한 번 수집합니다. 에폭별 Best 비교가 없습니다."
    elif engine == "sam2":
        fixed = "검증 Prompt Dice가 가장 높은 에폭을 저장합니다."
    elif engine == "upstream" and task == "classify":
        # The native worker consumes event.is_best. It cannot override the
        # upstream classifier's decision using a metric computed afterwards.
        fixed = "LibreYOLO가 선택한 Best 체크포인트를 저장합니다."
    if fixed:
        return [{"id": "engine_default", "label": LABELS["engine_default"], "description": fixed}]
    choices = []
    for metric in available_metrics(engine, task):
        policy = selection_policy(SimpleNamespace(selection_metric=metric, training_mode=mode), engine, task)
        label = LABELS[metric]
        if metric == "engine_default":
            label += " · " + LABELS[policy.metric]
        choices.append({"id": metric, "label": label, "description": policy.describe()})
    return choices


def training_region_index(project, cancelled):
    """Measure only train labels in the active crop. Do not read a holdout mask."""
    import numpy as np
    from core.class_management import IMAGE_EXTENSIONS, _walk_files
    from core.dataset_editor import sidecars, split_root
    from core.dataset_regions import _components
    from core.mask_annotations import load_mask_document
    from dataset.center_crop import center_crop_box, configured_center_crop

    records = []
    if project.task != "segment":
        return {"images": records}
    crop = configured_center_crop(project.training)
    for path in _walk_files(split_root(project, "train")):
        if cancelled():
            raise InterruptedError("학습 결함 크기 분석 취소")
        if path.suffix.lower() not in IMAGE_EXTENSIONS or not sidecars(project, path, "train"):
            continue
        try:
            document = load_mask_document(project, path, "train")
            document.ensure_object_ids(str(path.resolve()))
            pixels = document.render(copy_pixels=False)
            x, y, right, bottom = center_crop_box((document.width, document.height), crop)
            pixels = pixels[y:bottom, x:right]
            owners = document._owners[y:bottom, x:right] if document.shapes else None
            regions = []
            for cls in np.unique(pixels):
                if cls not in (0, 255):
                    regions.extend({**item, "class": project.data.class_names[int(cls)]}
                                   for item in _components(pixels, owners, int(cls), document))
            records.append({"path": str(path), "size": [right-x, bottom-y], "region_items": regions})
        except (ValueError, OSError) as error:
            raise ValueError(f"학습 정답을 확인하세요. {path.name} · {error}") from error
    return {"images": records}


def training_options(project, model_id=None):
    """Describe existing native/pack execution choices and selected model form defaults."""
    project = deepcopy(project)
    registry, warnings = registry_with_installed_packs()
    model_id = project.model.model_id if model_id is None else model_id
    if not isinstance(model_id, str):
        raise ValueError("모델 ID 형식 오류")
    models = _models(project, registry)
    selected = next((row for row in models if row["model_id"] == model_id), None)
    if selected is None:
        reason = ("OBB는 회전 박스 데이터 편집을 지원합니다." if project.task == "obb"
                  else "현재 태스크에 설치된 모델을 선택하세요.")
        return {"task": project.task, "models": models, "model_id": model_id, "runnable": False,
                "reason": reason, "modes": [], "defaults": {}, "input_channels": [], "input_size": [],
                "allowed_options": [], "constraints": {}, "warnings": warnings}
    spec = registry.get(model_id) if model_id else None
    _configure_selection(project, model_id, spec)
    cfg, model = project.training, project.model
    patchcore = _configure_patchcore_fit(project)
    modes = []
    for key in _native_modes(project.task, model_id) if selected["operation"] == "train" else ():
        capabilities = training_capabilities(project.task, key, cfg.anomaly_method, model_id=model_id)
        capabilities["patchcore"] = patchcore
        capabilities["best_choices"] = _best_choices(project.task, key, capabilities)
        needs_checkpoint = key.endswith(("_resume", "_transfer"))
        if key.endswith("_resume"):
            extensions = [".pt", ".pth", ".tar"]
        elif model_id == "dinov3_vitb16_seg" and key == "builtin_transfer":
            extensions = [".pt", ".pth", ".safetensors"]
        else:
            extensions = [".pt", ".pth", ".tar"] if needs_checkpoint else []
        label = MODE_LABELS[key]
        if project.task == "anomaly" and key == "custom":
            label = "정상 이미지의 PatchCore 특징 수집" if patchcore else "재구성 기반 이상 탐지"
        modes.append({"id": key, "label": label, "help": MODE_HELP[key] if label == MODE_LABELS[key] else "",
                      "capabilities": capabilities,
                      "requires_checkpoint": needs_checkpoint, "pretrained_asset": _mode_asset(project, key),
                      "checkpoint_extensions": extensions})
    if modes and cfg.training_mode not in {row["id"] for row in modes}:
        cfg.training_mode = modes[0]["id"]
    default_mode = next((row for row in modes if row["id"] == cfg.training_mode), None)
    if default_mode:
        caps = default_mode["capabilities"]
        if cfg.selection_metric not in {row["id"] for row in caps["best_choices"]}:
            cfg.selection_metric = "engine_default"
        if caps.get("layer_debug") and not cfg.layer_debug_enabled:
            cfg.layer_debug_patterns = caps["default_layer_patterns"]
        if not caps["patch_training"]:
            cfg.patch_training = False
        if not caps["original_size_training"]:
            cfg.original_size_training = False
        if not caps["distillation"]:
            cfg.teacher_checkpoint = ""
    from .weights import weight_folder
    return {"task": project.task, "models": models, "model_id": model_id, "runnable": selected["runnable"],
            "weights_folder": str(weight_folder() or ""),
            "reason": selected["reason"], "modes": modes, "warnings": warnings,
            "defaults": {**asdict(cfg), **{key: getattr(model, key) for key in MODEL_OPTIONS}},
            "input_channels": spec.input_channels if spec else [1, 3],
            "input_size": spec.input_size if spec else [cfg.input_size, cfg.input_size],
            "allowed_options": sorted(OPTION_DEFAULTS) if modes else [],
            "constraints": {"original_size_and_patch_exclusive": True,
                            "fixed_input_size": spec.input_size[0] if model_id in FIXED_INPUT_IDS else None,
                            "mask2former_queries": [1, 100] if model_id == "mask2former_swin_small" else None}}


def _validated(value, default, name):
    if isinstance(default, dict):
        if not isinstance(value, dict) or set(value) - set(default):
            raise ValueError(f"지원하지 않는 설정 형식: {name}")
        return {key: _validated(item, default[key], f"{name}.{key}") for key, item in value.items()}
    if isinstance(default, list):
        if not isinstance(value, list) or len(value) != len(default):
            raise ValueError(f"설정 값 개수 오류: {name}")
        return [_validated(item, exemplar, name) for item, exemplar in zip(value, default)]
    if type(default) is float:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"유한한 숫자가 필요합니다: {name}")
        return float(value)
    if type(value) is not type(default):
        raise ValueError(f"지원하지 않는 설정 형식: {name}")
    if (name in POSITIVE_INTS and value < 1) or (name in NONNEGATIVE_INTS and value < 0):
        raise ValueError(f"설정 범위 오류: {name}")
    return value


def apply_training_options(project, options):
    """Apply a WPF form to a loaded project snapshot using the canonical validator."""
    if not isinstance(options, dict) or set(options) - set(OPTION_DEFAULTS):
        raise ValueError("지원하지 않는 학습 설정입니다.")
    checked = {key: _validated(value, OPTION_DEFAULTS[key], key) for key, value in options.items()}
    registry, _ = registry_with_installed_packs()
    model_id = checked.get("model_id", project.model.model_id)
    spec = registry.get(model_id) if model_id else None
    if spec and (spec.task != project.task or not _has_training(spec)):
        raise ValueError("프로젝트 태스크의 학습 모델을 선택하세요.")
    if _extension_pack(spec):
        raise ValueError("이 학습은 설치된 모델 팩의 pack_train 작업을 사용하세요.")
    _configure_selection(project, model_id, spec)
    cfg = project.training
    modes = _native_modes(project.task, model_id)
    if not modes:
        raise ValueError("선택한 모델의 학습 실행 경로가 없습니다.")
    mode = checked.get("training_mode", cfg.training_mode)
    if "training_mode" not in checked and mode not in modes:
        mode = modes[0]
    if mode not in modes:
        raise ValueError("선택한 모델은 이 학습 모드를 지원하지 않습니다.")
    cfg.training_mode = mode
    if checked.get("layer_debug_enabled") and not cfg.layer_debug_enabled and "layer_debug_patterns" not in checked:
        cfg.layer_debug_patterns = "auto"
    if checked.get("patchcore_weight_source", cfg.patchcore_weight_source) != cfg.patchcore_weight_source:
        cfg.patchcore_weights = ""
        cfg.patchcore_append = False
    for key, value in checked.items():
        if key == "augmentation":
            cfg.augmentation = AugmentationConfig(**{**asdict(cfg.augmentation), **value})
            continue
        if key in {"pretrained_weights", "teacher_checkpoint", "patchcore_weights"} and value:
            if not Path(value).is_absolute() or not Path(value).is_file():
                raise ValueError(f"존재하는 모델 파일의 절대 경로가 필요합니다: {key}")
        setattr(project.model if key in MODEL_OPTIONS else cfg, key, value)
    if model_id in DENSE_IDS and mode != "vmamba_transfer":
        project.model.pretrained_weights = ""
    if _configure_patchcore_fit(project):
        _validate_patchcore(cfg)
    caps = training_capabilities(project.task, mode, cfg.anomaly_method, model_id=model_id)
    if cfg.selection_metric not in {row["id"] for row in _best_choices(project.task, mode, caps)}:
        if "selection_metric" in checked:
            raise ValueError(f"이 모델에서 지원하지 않는 Best 기준입니다. {cfg.selection_metric}")
        cfg.selection_metric = "engine_default"
    if model_id in EFFICIENTNET_IDS and cfg.efficientnet_model != model_id:
        raise ValueError("EfficientNet 모델 ID와 백본 선택이 다릅니다.")
    if model_id in FIXED_INPUT_IDS and not cfg.original_size_training and cfg.input_size != spec.input_size[0]:
        raise ValueError(f"이 모델의 입력 크기는 {spec.input_size[0]} px로 고정됩니다. 원본 크기 학습은 별도로 선택하세요.")
    if project.task == "segment" and cfg.patchcore_crop_enabled:
        from dataset.center_crop import configured_center_crop

        if model_id in SAM2_ADAPTER_IDS:
            raise ValueError("SAM2 학습에는 이미지 전체를 사용합니다. 중앙 판정 영역 사용(중앙 크롭)을 해제하세요.")
        configured_center_crop(cfg)
    if not cfg.patch_training and "small_object_coverage" not in checked:
        cfg.small_object_coverage = False
    if cfg.training_mode.endswith(("_resume", "_transfer")) and not project.model.pretrained_weights:
        raise ValueError("선택한 학습 모드에 사용할 로컬 체크포인트를 지정하세요.")
    validate_training_options(project)


def dashboard_selections(project):
    from core.best_metrics import best_epoch_metrics, selection_value_for_display

    return {run.run_id: {
        "metrics": best_epoch_metrics(run, project.task),
        "value": selection_value_for_display(run, project.task) if run.best_metric_name != "unavailable" else None,
    } for run in project.runs if run.best_epoch > 0}
