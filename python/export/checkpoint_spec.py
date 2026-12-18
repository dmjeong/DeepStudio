"""Restore model architecture, tensor shapes and preprocessing from a training checkpoint."""

import math

import numpy as np

from train.checkpoint import checkpoint_original_size_region

OUTPUT_NAMES = {
    "classify": "class_logits", "segment": "seg_mask",
    "detect": "detections", "anomaly": "reconstruction",
}

RE_DETR_VARIANTS = frozenset({"Small", "Medium", "Large"})
UPSTREAM_FAMILIES = frozenset({"mobilenetv4", "yolo9", "rtdetrv4", "dfine"})


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name}: 양의 정수 필요")
    return int(value)


def checkpoint_backend(checkpoint):
    """가중치 포맷을 확인하고 지원하지 않는 포맷은 즉시 거부한다."""
    if not isinstance(checkpoint, dict):
        raise ValueError("체크포인트는 메타데이터를 포함하는 사전이어야 합니다.")
    if checkpoint.get("type") == "dinomaly":
        return "dinomaly"
    if checkpoint.get("type") == "patchcore" or checkpoint.get("backend") == "patchcore":
        return "patchcore"
    if checkpoint.get("type") == "builtin_model" or checkpoint.get("backend") == "builtin":
        return "builtin"
    if checkpoint.get("type") in {"redetr_v4", "redetr"} or checkpoint.get("backend") == "redetr_v4":
        return "redetr_v4"
    if checkpoint.get("type") == "sam2" or checkpoint.get("backend") == "sam2":
        return "sam2"
    if (checkpoint.get("model_family") in UPSTREAM_FAMILIES and
            checkpoint.get("task") in {"classify", "detect"}):
        return "libreyolo"
    if "model_state_dict" in checkpoint:
        if checkpoint.get("engine") == "efficientnet":
            return "efficientnet"
        return "custom"
    raise ValueError("지원하지 않는 체크포인트 포맷")


def _upstream_spec(checkpoint):
    """Read the schema written by the shipped LibreYOLO trainers."""
    family = checkpoint.get("model_family")
    task = checkpoint.get("task")
    if family not in UPSTREAM_FAMILIES or task not in {"classify", "detect"}:
        raise ValueError("지원하지 않는 LibreYOLO 체크포인트 메타데이터")
    num_classes = _positive_int(checkpoint.get("nc"), "nc")
    names = checkpoint.get("names")
    if isinstance(names, dict):
        class_names = [str(names.get(index, names.get(str(index), f"Class {index}")))
                       for index in range(num_classes)]
    elif isinstance(names, (list, tuple)) and len(names) == num_classes:
        class_names = [str(value) for value in names]
    else:
        raise ValueError("LibreYOLO 체크포인트의 names 메타데이터 오류")
    from dataset.upstream_original_size import checkpoint_region
    region = checkpoint_region(checkpoint)
    size = _positive_int(checkpoint.get("imgsz"), "imgsz")
    height, width = region[::-1] if region else (size, size)
    if task == "classify" and family != "mobilenetv4":
        raise ValueError("기본 제공 LibreYOLO 분류 체크포인트 모델군 불일치")
    if task == "detect" and family not in {"yolo9", "rtdetrv4", "dfine"}:
        raise ValueError("기본 제공 LibreYOLO 검출 체크포인트 모델군 불일치")
    if task == "classify":
        from models.libreyolo_classification import preprocessing_contract
        from dataset.center_crop import checkpoint_center_crop
        preprocessing = preprocessing_contract((height, width), checkpoint.get("studio_preprocessing"),
                                               original_size_region=region)
        preprocessing["center_crop"] = checkpoint_center_crop(checkpoint)
    else:
        from models.native_detection import preprocessing_contract
        from dataset.center_crop import checkpoint_center_crop
        preprocessing = preprocessing_contract(family, (height, width))
        if region:
            preprocessing["original_size_region"] = list(region)
        preprocessing["center_crop"] = checkpoint_center_crop(checkpoint)
    return {"family": family, "task": task, "num_classes": num_classes,
            "class_names": class_names, "input_height": height, "input_width": width,
            "in_channels": 3,
            "preprocessing": preprocessing}


def resolve_checkpoint_spec(checkpoint, overrides=None):
    """체크포인트를 기준으로 모델 구조와 전처리 규약을 복원한다.

    CLI 값은 메타데이터가 없는 구형 체크포인트에만 보충할 수 있다.
    기존 메타데이터와 충돌하는 값은 암묵적으로 덮어쓰지 않는다.
    """
    backend = checkpoint_backend(checkpoint)
    if backend == "sam2":
        raise ValueError("SAM2 multi-graph checkpoint uses export_sam2_checkpoint")
    if backend not in {"custom", "efficientnet", "builtin", "redetr_v4"}:
        raise ValueError("커스텀 또는 기본 모델 체크포인트 필요")
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    preprocessing = dict(checkpoint.get("preprocessing") or {})
    from dataset.center_crop import checkpoint_center_crop
    crop = checkpoint_center_crop(checkpoint)
    if crop:
        preprocessing["center_crop"] = crop
    model_config = dict(checkpoint.get("model_config") or {})
    if backend == "redetr_v4":
        if checkpoint.get("task", "detect") != "detect":
            raise ValueError("Re-DETR v4 checkpoint는 detect 태스크여야 합니다.")
        variant = checkpoint.get("variant", model_config.get("variant"))
        if variant not in RE_DETR_VARIANTS:
            raise ValueError("Re-DETR v4 variant는 Small, Medium 또는 Large여야 합니다.")
        model_config["variant"] = variant
        model_config.setdefault("boxes_format", checkpoint.get("boxes_format", "normalized_cxcywh"))
        if model_config["boxes_format"] not in {"normalized_cxcywh", "normalized_xyxy"}:
            raise ValueError("Re-DETR boxes_format은 normalized_cxcywh 또는 normalized_xyxy여야 합니다.")
        model_config.setdefault("score_activation", checkpoint.get("score_activation", "sigmoid"))
        if model_config["score_activation"] not in {"sigmoid", "softmax"}:
            raise ValueError("Re-DETR score_activation은 sigmoid 또는 softmax여야 합니다.")
    if backend == "builtin":
        from models.builtin_models import get_builtin_spec
        model_id = checkpoint.get("model_id") or model_config.get("model_id")
        if not isinstance(model_id, str):
            raise ValueError("기본 모델 체크포인트의 model_id 메타데이터 누락")
        builtin = get_builtin_spec(model_id)
        stored_task = checkpoint.get("task")
        if stored_task is not None and stored_task != builtin.task:
            raise ValueError("기본 모델 task와 model_id가 일치하지 않습니다.")
        model_config["model_id"] = model_id
        if model_id == "mask2former_swin_small":
            from models.transformer_segmenters import checkpoint_query_count
            model_config["num_queries"] = checkpoint_query_count(checkpoint)
    names = checkpoint.get("class_names") or []
    if not isinstance(names, (list, tuple)) or any(not isinstance(n, str) for n in names):
        raise ValueError("class_names: 문자열 목록 필요")

    def select(key, fallback=None):
        stored = checkpoint.get(key, preprocessing.get(key, model_config.get(key)))
        supplied = overrides.get(key)
        if stored is not None and supplied is not None and stored != supplied:
            raise ValueError(f"{key}: 체크포인트 설정과 명령행 설정 불일치")
        value = stored if stored is not None else supplied
        if value is None:
            value = fallback
        if value is None:
            raise ValueError(f"구형 체크포인트의 {key} 메타데이터 누락: CLI에서 명시 필요")
        return value

    task = select("task", "detect" if backend == "redetr_v4" else None)
    if task not in OUTPUT_NAMES:
        raise ValueError(f"지원하지 않는 태스크: {task}")
    classes = select("num_classes", len(names) or (1 if task == "anomaly" else None))
    # Reconstruction learns one anomaly score; unlabeled projects can store zero named classes.
    if task == "anomaly" and backend == "custom" and type(classes) is int and classes == 0 and not names:
        classes = 1
    num_classes = _positive_int(classes, "num_classes")
    channels = _positive_int(select("in_channels"), "in_channels")
    if channels not in (1, 3):
        raise ValueError("입력 채널은 1 또는 3만 지원합니다.")
    if backend == "efficientnet":
        from models.efficientnet_contract import checkpoint_input_contract
        contract = checkpoint_input_contract(checkpoint, channels)
        model_config.update(contract)
        if channels == 1:
            preprocessing["grayscale_adapter"] = contract["input_adapter"]
    size = select("input_size", preprocessing.get("size"))
    if isinstance(size, (int, np.integer)):
        size = [size, size]
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        raise ValueError("input_size: 정수 또는 [높이, 너비] 필요")
    height, width = (_positive_int(v, "input_size") for v in size)
    original_size_region = checkpoint_original_size_region(checkpoint)
    if original_size_region is not None and task == "segment" and backend not in {"custom", "builtin"}:
        raise ValueError("원본 크기로 학습한 분할 모델의 체크포인트가 필요합니다.")
    if original_size_region is not None and task in {"classify", "detect", "anomaly"}:
        preprocessing["original_size_region"] = list(original_size_region)
    mean_default = [0.449] if channels == 1 else [0.485, 0.456, 0.406]
    std_default = [0.226] if channels == 1 else [0.229, 0.224, 0.225]
    mean = preprocessing.get("normalize_mean", preprocessing.get("mean", mean_default))
    std = preprocessing.get("normalize_std", preprocessing.get("std", std_default))
    if len(mean) != channels or len(std) != channels:
        raise ValueError("정규화 계수 개수와 입력 채널 불일치")
    if not all(math.isfinite(float(x)) for x in [*mean, *std]) or any(float(x) <= 0 for x in std):
        raise ValueError("정규화 값은 유한해야 하며 std는 양수여야 합니다.")
    if names and len(names) != num_classes:
        raise ValueError("클래스 이름 개수와 num_classes 불일치")
    from dataset.opencv_preprocess import resize_contract
    preprocessing = resize_contract(preprocessing)
    preprocessing.update({"input_size": [height, width], "in_channels": channels,
                          "normalize_mean": list(mean), "normalize_std": list(std),
                          "color_order": "GRAY" if channels == 1 else "RGB"})
    return {"task": task, "num_classes": num_classes, "in_channels": channels,
            "input_height": height, "input_width": width, "model_config": model_config,
            "preprocessing": preprocessing, "class_names": list(names),
            "original_size_region": original_size_region}


def load_custom_model(checkpoint, spec=None):
    spec = spec or resolve_checkpoint_spec(checkpoint)
    config = spec["model_config"]
    backend = checkpoint_backend(checkpoint)
    if backend == "redetr_v4":
        import torch.nn as nn
        model = checkpoint.get("model")
        if not isinstance(model, nn.Module):
            raise ValueError("Re-DETR checkpoint는 export 가능한 nn.Module을 model 필드에 포함해야 합니다.")
        return model.cpu().eval()
    if backend == "efficientnet":
        from models.efficientnet import EfficientNet, VARIANTS
        from models.efficientnet_contract import checkpoint_input_contract, LEGACY_GRAY_INPUT, channel_description
        contract = checkpoint_input_contract(checkpoint, spec["in_channels"])
        architecture = config.get("architecture")
        if spec["task"] != "classify" or architecture not in VARIANTS:
            raise ValueError("EfficientNet 모델 정의 또는 버전 불일치")
        model = EfficientNet(architecture, spec["num_classes"], spec["in_channels"], config.get("dropout", .2),
                             input_adapter=contract["input_adapter"])
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if contract["input_adapter"] == LEGACY_GRAY_INPUT:
            import warnings
            warnings.warn(channel_description(contract) + ": 기존 판정을 유지하는 호환 모드입니다. "
                          "새 1ch Conv 학습은 ImageNet 사전학습 모드를 선택하세요.", UserWarning, stacklevel=2)
        if spec.get("original_size_region") is not None:
            model.original_size_region = spec["original_size_region"]
        return model.cpu().eval()
    if backend == "builtin":
        from models.builtin_models import load_builtin_checkpoint
        model = load_builtin_checkpoint(checkpoint)
    else:
        from models.model import CustomCSP
        kwargs = {key: config[key] for key in ("backbone_channels", "csp_depth", "dropout", "vmamba_model_id") if key in config}
        if spec["task"] == "detect":
            # 구형 가중치를 새 좌표식으로 해석하지 않는다.
            kwargs["detection_box_encoding"] = config.get("detection_box_encoding", "legacy_raw")
        model = CustomCSP(task=spec["task"], in_channels=spec["in_channels"],
                          num_classes=spec["num_classes"], **kwargs)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.cpu().eval()
    if spec.get("original_size_region") is not None:
        model.original_size_region = spec["original_size_region"]
    return model
