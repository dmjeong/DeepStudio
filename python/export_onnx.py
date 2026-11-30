"""체크포인트를 검증된 ONNX 모델과 배포 설정으로 내보낸다."""

import argparse
import json
import inspect
import math
import os
from pathlib import Path
import tempfile

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

import numpy as np
from checkpoint import checkpoint_original_size_region, padded_region_size

OUTPUT_NAMES = {
    "classify": "class_logits", "segment": "seg_mask",
    "detect": "detections", "anomaly": "reconstruction",
}

RE_DETR_VARIANTS = frozenset({"Small", "Medium", "Large"})
UPSTREAM_FAMILIES = frozenset({"mobilenetv4", "yolo9", "rtdetrv4", "dfine"})


class ExportVerificationError(ValueError):
    def __init__(self, message, diagnostic):
        super().__init__(message)
        self.numerical_diagnostic = diagnostic

# CPU FP32 ONNX kernels may reassociate fused convolution/normalization
# operations. A 1e-3 absolute floor is the usual FP32 deployment parity
# boundary; top-1 is checked separately so this does not hide a class change.
# Every task uses the same bounded FP32 floor unless a task has a stricter
# contract (classification additionally requires top-1 agreement).
VERIFY_TOLERANCES = {
    # ONNX Runtime may fuse/reassociate FP32 kernels differently from
    # PyTorch.  A 1e-3 absolute floor is still far below a meaningful logit,
    # while avoiding false failures for valid exports around zero.
    "default": {"atol": 1e-3, "rtol": 1e-3},
    "classify": {"atol": 1e-3, "rtol": 5e-4},
    "segment": {"atol": 1e-3, "rtol": 1e-3},
    "detect": {"atol": 1e-3, "rtol": 1e-3},
    "anomaly": {"atol": 1e-3, "rtol": 1e-3},
}


def verification_tolerances(task="classify"):
    """Return the explicit numerical parity profile for an exported task."""
    profile = VERIFY_TOLERANCES.get(task, VERIFY_TOLERANCES["default"])
    return dict(profile)


def validate_classification_outputs(expected, actual, *, atol=None, rtol=None):
    """Validate logits and require the same top-1 class for every sample."""
    tolerances = verification_tolerances("classify")
    if atol is not None:
        tolerances["atol"] = atol
    if rtol is not None:
        tolerances["rtol"] = rtol
    expected_array, actual_array = np.asarray(expected), np.asarray(actual)
    if expected_array.shape != actual_array.shape or expected_array.ndim != 2:
        raise ValueError("분류 ONNX 출력은 [batch, classes] 형태여야 합니다.")
    if not np.isfinite(expected_array).all() or not np.isfinite(actual_array).all():
        raise ValueError("ONNX 검증 실패: 분류 출력에 NaN 또는 무한대가 있습니다.")
    expected_top = np.argmax(expected_array, axis=1)
    actual_top = np.argmax(actual_array, axis=1)
    if not np.array_equal(expected_top, actual_top):
        raise ValueError(f"ONNX 검증 실패: 분류 top-1 불일치 "
                         f"(PyTorch={expected_top.tolist()}, ONNX={actual_top.tolist()}); "
                         f"출력 범위 PyTorch=[{expected_array.min():.8g}, {expected_array.max():.8g}], "
                         f"ONNX=[{actual_array.min():.8g}, {actual_array.max():.8g}]")
    validate_outputs(expected_array, actual_array, **tolerances)
    return True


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
    from upstream_original_size import checkpoint_region
    region = checkpoint_region(checkpoint)
    size = _positive_int(checkpoint.get("imgsz"), "imgsz")
    height, width = region[::-1] if region else (size, size)
    if task == "classify" and family != "mobilenetv4":
        raise ValueError("기본 제공 LibreYOLO 분류 체크포인트 모델군 불일치")
    if task == "detect" and family not in {"yolo9", "rtdetrv4", "dfine"}:
        raise ValueError("기본 제공 LibreYOLO 검출 체크포인트 모델군 불일치")
    if task == "classify":
        from libreyolo_classification import preprocessing_contract
        from center_crop import checkpoint_center_crop
        preprocessing = preprocessing_contract((height, width), checkpoint.get("studio_preprocessing"),
                                               original_size_region=region)
        preprocessing["center_crop"] = checkpoint_center_crop(checkpoint)
    else:
        from native_detection import preprocessing_contract
        from center_crop import checkpoint_center_crop
        preprocessing = preprocessing_contract(family, (height, width))
        if region:
            preprocessing["original_size_region"] = list(region)
        preprocessing["center_crop"] = checkpoint_center_crop(checkpoint)
    return {"family": family, "task": task, "num_classes": num_classes,
            "class_names": class_names, "input_height": height, "input_width": width,
            "in_channels": 3,
            "preprocessing": preprocessing}


def _upstream_reference_outputs(model, family, dummy):
    """Return the exact tensor schema selected by LibreYOLO's ONNX exporter."""
    import torch
    network = model.model.cpu().eval()
    region = getattr(model, "studio_original_size_region", None)
    if region and family != "mobilenetv4":
        from upstream_original_size import detector_size, input_hw
        height, width = region[::-1]
        canvas_h, canvas_w = input_hw(detector_size(family, height, width))
        dummy = torch.nn.functional.pad(dummy, (0, canvas_w - width, 0, canvas_h - height),
                                        value=114 / 255 if family == "yolo9" else 0.)
    head = getattr(network, "head", None)
    old_export = getattr(head, "export", None)
    if family == "yolo9" and old_export is not None:
        head.export = True
    try:
        with torch.no_grad():
            value = network(dummy.cpu())
    finally:
        if family == "yolo9" and old_export is not None:
            head.export = old_export
    if family in {"rtdetrv4", "dfine"}:
        if not isinstance(value, dict) or not {"pred_logits", "pred_boxes"} <= set(value):
            raise ValueError("LibreYOLO Re-DETR v4 PyTorch 출력 형식 오류")
        outputs = [value["pred_logits"], value["pred_boxes"]]
    elif isinstance(value, (tuple, list)):
        raise ValueError("LibreYOLO ONNX 단일 출력 모델 형식 오류")
    else:
        outputs = [value]
    if region and family != "mobilenetv4":
        from native_detection import source_frame_outputs
        outputs = source_frame_outputs(family, region, outputs)
    return outputs


def verify_upstream_onnx(onnx_path, model, spec, dummy):
    """Compare every raw exported tensor with the public native checkpoint."""
    import onnxruntime as ort
    from onnx_session import cpu_session_options
    session = ort.InferenceSession(str(onnx_path), cpu_session_options(), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError("LibreYOLO ONNX 입출력 개수 오류: 이미지 입력 1개 필요")
    actual = session.run(None, {inputs[0].name: dummy.cpu().numpy()})
    expected = _upstream_reference_outputs(model, spec["family"], dummy)
    if len(actual) != len(expected):
        raise ValueError(f"LibreYOLO ONNX 출력 개수 불일치: PyTorch={len(expected)}, ONNX={len(actual)}")
    tolerances = verification_tolerances(spec["task"])
    if spec["family"] in {"rtdetrv4", "dfine"}:
        from detection_export_validation import validate_detection_sets
        return validate_detection_sets([v.detach().cpu().numpy() for v in expected], actual, **tolerances)
    for index, (reference, converted) in enumerate(zip(expected, actual)):
        reference = reference.detach().cpu().numpy()
        if spec["task"] == "classify":
            validate_classification_outputs(reference, converted, **tolerances)
        else:
            try:
                validate_outputs(reference, converted, **tolerances)
            except ValueError as exc:
                raise ValueError(f"LibreYOLO ONNX 출력 {index} 검증 실패: {exc}") from exc
    return True


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name}: 양의 정수 필요")
    return int(value)


def whole_image_contract(spec, model, region=None):
    """분할 모델의 C++ 고정 입력 계약. 데스크톱과 같은 판정 영역을 한 번에 넣는다.

        판정 영역 W×H ─▶ 배율 s로 축소(학습과 같은 보간) ─▶ 오른쪽·아래를 0으로 채워 32의 배수 ─▶ 모델
                                                                       ─▶ 채운 부분을 잘라 내고 W×H로 확대

    패치 학습에서 전역 문맥 모델은 타일로 배포한다. 원본 크기 학습은 저장된 판정 영역을 사용한다.
    """
    original_size_region = spec.get("original_size_region")
    if original_size_region is not None and spec["task"] == "segment":
        if region is not None and (not isinstance(region, (list, tuple))
                                   or tuple(region) != original_size_region):
            width, height = original_size_region
            raise ValueError(f"원본 크기 학습 모델의 판정 영역은 {width}×{height} px로 고정되어 있습니다.")
        return {"region": list(original_size_region), "scaled": list(original_size_region), "original_size": True,
                **({"calibration": "full_input"} if getattr(model, "global_attention", False) else {}),
                "interpolation": "INTER_LINEAR_EXACT", "pad": "zero_after_normalize",
                "input": list(padded_region_size(original_size_region))}
    tiling = (spec.get("preprocessing") or {}).get("tiling")
    if spec["task"] != "segment" or not tiling or getattr(model, "global_attention", False):
        return None
    region = region or tiling.get("region")
    if not region:
        raise ValueError("패치 학습 모델은 판정 영역 크기(가로×세로 px)가 있어야 C++에서 한 번에 추론할 수 있습니다. "
                         "내보내기 화면에서 판정 영역 크기를 입력하세요.")
    width, height = (_positive_int(v, "region") for v in region)
    from dataset import scaled_size
    scaled_w, scaled_h = scaled_size(width, height, float(tiling.get("scale", 1.0)))
    return {"region": [width, height], "scaled": [scaled_w, scaled_h],
            "interpolation": tiling.get("interpolation", "INTER_LINEAR_EXACT"), "pad": "zero_after_normalize",
            "input": list(padded_region_size((scaled_w, scaled_h)))}


def deployment_defect_rules(checkpoint_path, class_names):
    """모델 옆 판정 기준(best.rules.json) → C++ SDK 계약 (클래스 번호별). 없으면 None.

    {"min_area", "min_score", "classes": [{"class_id", "class_name", "min_area", "min_score"}, ...]}
    """
    path = Path(checkpoint_path)
    path = path.with_name(path.stem + ".rules.json")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"판정 기준 파일을 읽을 수 없습니다: {path} ({exc})") from exc
    rules = value.get("rules") if isinstance(value, dict) and value.get("schema_version") == 1 else None
    if not isinstance(rules, dict):
        raise ValueError(f"판정 기준 파일 형식이 올바르지 않습니다: {path}")
    min_area, min_score = max(1, int(rules.get("min_area", 1))), float(rules.get("min_score", 0.0))
    classes = []
    for name, rule in (rules.get("per_class") or {}).items():
        if name not in class_names:
            raise ValueError(f"판정 기준의 클래스 '{name}'가 모델 클래스에 없습니다: {path}")
        classes.append({"class_id": class_names.index(name), "class_name": name,
                        "min_area": max(1, int(rule.get("min_area", min_area))),
                        "min_score": float(rule.get("min_score", min_score))})
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in [min_score, *(c["min_score"] for c in classes)]):
        raise ValueError("판정 기준 점수는 0~1이어야 합니다")
    return {"min_area": min_area, "min_score": min_score, "classes": sorted(classes, key=lambda c: c["class_id"])}


def deployment_preview(checkpoint_path):
    """내보내기 화면의 판정 영역과 함께 담길 판정 기준을 읽는다."""
    import torch
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception:
        return {}
    if not isinstance(checkpoint, dict):
        return {}
    preprocessing = checkpoint.get("preprocessing") or {}
    tiling = checkpoint.get("tiling") or preprocessing.get("tiling") or {}
    model_id = checkpoint.get("model_id") or (checkpoint.get("model_config") or {}).get("model_id") or ""
    task = checkpoint.get("task")
    has_global_attention = str(model_id).startswith("dinov2_") or model_id in {
        "mask2former_swin_small", "segformer_b2", "efficientvit_b0_seg", "efficientvit_b1_seg",
        "sctnet_s", "eomt_dinov2_small", "cracksegnet",
    }
    preview = {"task": task, "patch": bool(tiling) and task == "segment", "vit": has_global_attention,
               "region": tiling.get("region"), "scale": float(tiling.get("scale", 1.0)), "rules": None}
    try:
        if checkpoint.get("model_family") in UPSTREAM_FAMILIES:
            from upstream_original_size import checkpoint_region
            native = checkpoint_region(checkpoint)
        elif checkpoint.get("type") == "sam2":
            native = checkpoint.get("original_size_region")
            if native is not None:
                padded_region_size(native)
        elif checkpoint.get("type") in {"dinomaly", "patchcore"}:
            from patchcore_data import anomaly_input_shape
            size = checkpoint.get("input_size")
            native = anomaly_input_shape(size)[::-1] if isinstance(size, (tuple, list)) else None
        else:
            native = checkpoint_original_size_region(checkpoint)
        preview["original_size_region"] = tuple(native) if native is not None else None
    except ValueError as exc:
        preview["region_error"] = str(exc)
    if task == "segment":
        try:
            preview["rules"] = deployment_defect_rules(checkpoint_path, list(checkpoint.get("class_names") or []))
        except ValueError as exc:
            preview["rules_error"] = str(exc)
    return preview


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
    from center_crop import checkpoint_center_crop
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
        from builtin_models import get_builtin_spec
        model_id = checkpoint.get("model_id") or model_config.get("model_id")
        if not isinstance(model_id, str):
            raise ValueError("기본 모델 체크포인트의 model_id 메타데이터 누락")
        builtin = get_builtin_spec(model_id)
        stored_task = checkpoint.get("task")
        if stored_task is not None and stored_task != builtin.task:
            raise ValueError("기본 모델 task와 model_id가 일치하지 않습니다.")
        model_config["model_id"] = model_id
        if model_id == "mask2former_swin_small":
            from transformer_segmenters import checkpoint_query_count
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
        from efficientnet_contract import checkpoint_input_contract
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
    from opencv_preprocess import resize_contract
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
        from efficientnet import EfficientNet, VARIANTS
        from efficientnet_contract import checkpoint_input_contract, LEGACY_GRAY_INPUT, channel_description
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
        from builtin_models import load_builtin_checkpoint
        model = load_builtin_checkpoint(checkpoint)
    else:
        from model import CustomCSP
        kwargs = {key: config[key] for key in ("backbone_channels", "csp_depth", "dropout") if key in config}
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


def validate_outputs(expected, actual, atol=1e-4, rtol=1e-4):
    """출력 모양, 유한성, 수치 허용 오차를 확인하며 실패 시 예외를 낸다."""
    expected, actual = np.asarray(expected), np.asarray(actual)
    if expected.shape != actual.shape:
        raise ValueError(f"ONNX 출력 형태 불일치: {expected.shape} != {actual.shape}")
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("ONNX 검증 실패: NaN 또는 무한대 출력 "
                         f"(PyTorch={np.count_nonzero(~np.isfinite(expected))}, "
                         f"ONNX={np.count_nonzero(~np.isfinite(actual))})")
    if not np.allclose(expected, actual, atol=atol, rtol=rtol):
        reference, converted = expected.astype(np.float64), actual.astype(np.float64)
        difference = np.abs(reference - converted)
        # Match np.allclose's reference operand; report the most out-of-tolerance
        # element, which need not be the element with the largest absolute error.
        limit = atol + rtol * np.abs(converted)
        with np.errstate(over="ignore"):
            ratio = difference / np.maximum(limit, np.finfo(np.float64).tiny)
        index = tuple(int(value) for value in np.unravel_index(int(np.argmax(ratio)), ratio.shape))
        raise ValueError(
            f"ONNX 검증 실패: 최대 오차 {difference.max():.8g} (atol={atol}, rtol={rtol}); "
            f"실패 원소 {index}: PyTorch={reference[index]:.8g}, ONNX={converted[index]:.8g}, "
            f"허용 오차의 {ratio[index]:.4g}배; "
            f"출력 범위 PyTorch=[{reference.min():.8g}, {reference.max():.8g}], "
            f"ONNX=[{converted.min():.8g}, {converted.max():.8g}]")
    return True


def export_to_onnx(model, dummy_input, output_path, opset_version=17,
                   dynamic_batch=False, task="classify", output_names=None,
                   constant_folding=True):
    import torch
    from torch.onnx import _constants
    maximum = getattr(_constants, "ONNX_MAX_OPSET", 17)
    minimum = getattr(model, "minimum_onnx_opset", 11)
    if type(opset_version) is int and opset_version < minimum:
        raise ValueError(f"선택 모델은 ONNX opset {minimum} 이상이 필요합니다. 기본값 17을 사용하세요.")
    if type(opset_version) is not int or not 11 <= opset_version <= maximum:
        raise ValueError(f"설치된 PyTorch의 ONNX opset 범위: 11~{maximum}. 기본값 17을 사용하세요.")
    output_name = OUTPUT_NAMES[task]
    names = list(output_names or [output_name])
    axes = ({"input_image": {0: "batch_size"},
             **{name: {0: "batch_size"} for name in names}} if dynamic_batch else None)
    retain_spatial_shapes = task == "segment" and getattr(model, "export_dynamic_spatial", False)
    if retain_spatial_shapes:
        axes = axes or {}
        for name in ["input_image", *names]:
            axes.setdefault(name, {}).update({2: "height", 3: "width"})
    model.cpu().eval()
    # 명시적 legacy exporter로 버전별 기본값 변화와 외부 데이터 분리를 피한다.
    exporter_options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    if "external_data" in inspect.signature(torch.onnx.export).parameters:
        exporter_options["external_data"] = False
    from contextlib import nullcontext
    prepare = getattr(model, "prepare_onnx_export", None)
    export_context = prepare(dummy_input.shape) if prepare is not None else nullcontext()
    with export_context, torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
        torch.onnx.export(model, dummy_input.cpu(), str(output_path), export_params=True,
                          opset_version=opset_version, do_constant_folding=constant_folding,
                          input_names=["input_image"], output_names=names,
                          dynamic_axes=axes, **exporter_options)
    if retain_spatial_shapes:
        # Keep dynamic internal Reshape calculations, but publish the same
        # fixed input/output size expected by the native segmentation SDK.
        import onnx
        graph = onnx.load(str(output_path))
        for value in [graph.graph.input[0], *graph.graph.output]:
            for axis, size in ((2, dummy_input.shape[-2]), (3, dummy_input.shape[-1])):
                dim = value.type.tensor_type.shape.dim[axis]
                dim.ClearField("dim_param")
                dim.dim_value = int(size)
        onnx.save(graph, str(output_path))
    return str(output_path)


def verify_onnx(onnx_path, dummy_input, pytorch_model, task="classify", atol=None,
                runtime_settings=None, reference_model=None):
    import torch
    import onnxruntime as ort
    from onnx_session import cpu_session_options
    options = cpu_session_options(**(runtime_settings or {}))
    session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
    reference = reference_model if reference_model is not None else pytorch_model
    reference.cpu().eval()
    with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
        expected = reference(dummy_input.cpu()).detach().numpy()
    actual = session.run(None, {session.get_inputs()[0].name: dummy_input.cpu().numpy()})
    if len(actual) != 1:
        raise ValueError("커스텀 모델은 출력 텐서 하나만 지원합니다.")
    if task == "classify":
        return validate_classification_outputs(expected, actual[0], atol=atol)
    tolerances = verification_tolerances(task)
    # Preserve an explicit caller override for compatibility with tooling that
    # asks for a stricter absolute floor.  ``None`` selects the task profile.
    if atol is not None:
        tolerances["atol"] = atol
    return validate_outputs(expected, actual[0], **tolerances)


def verify_redetr_onnx(onnx_path, dummy_input, pytorch_model):
    """Verify both Re-DETR outputs and their required tensor shapes."""
    import torch
    import onnxruntime as ort
    from onnx_session import cpu_session_options
    pytorch_model.cpu().eval()
    with torch.no_grad():
        expected = pytorch_model(dummy_input.cpu())
    if not isinstance(expected, (tuple, list)) or len(expected) != 2:
        raise ValueError("Re-DETR model must return (pred_boxes, pred_logits)")
    actual = ort.InferenceSession(str(onnx_path), cpu_session_options(), providers=["CPUExecutionProvider"]).run(
        None, {"input_image": dummy_input.cpu().numpy()})
    if len(actual) != 2:
        raise ValueError("Re-DETR ONNX must contain pred_boxes and pred_logits outputs")
    expected_boxes, expected_logits = (value.detach().numpy() for value in expected)
    actual_boxes, actual_logits = actual
    if expected_boxes.ndim != 3 or expected_boxes.shape[-1] != 4:
        raise ValueError("Re-DETR boxes must have shape [batch, queries, 4]")
    if expected_logits.ndim != 3 or expected_logits.shape[:2] != expected_boxes.shape[:2]:
        raise ValueError("Re-DETR logits must have shape [batch, queries, classes]")
    tolerances = verification_tolerances("detect")
    validate_outputs(expected_boxes, actual_boxes, **tolerances)
    validate_outputs(expected_logits, actual_logits, **tolerances)
    return True


def simplify_onnx(onnx_path):
    import onnx
    from onnxsim import simplify
    simplified, valid = simplify(onnx.load(str(onnx_path)))
    if not valid:
        raise ValueError("ONNX 단순화 검증 실패")
    onnx.save(simplified, str(onnx_path))


def create_inference_config(output_dir, task, num_classes, input_size,
                            in_channels, onnx_filename, class_names=None,
                            preprocessing=None, backend="custom", verification="passed",
                            config_filename="inference_config.json", input_name="input_image",
                            output_names=None, detection_box_encoding=None, architecture=None,
                            model_config=None):
    size = [input_size, input_size] if isinstance(input_size, int) else list(input_size)
    preprocessing = dict(preprocessing or {})
    upstream_backends = {"libreyolo_mobilenetv4", "libreyolo_yolo9", "libreyolo_rtdetrv4", "libreyolo_dfine"}
    if backend not in {"custom", "builtin", "efficientnet", "patchcore", "redetr_v4", *upstream_backends}:
        raise ValueError("지원하지 않는 모델 형식입니다. 등록된 모델 체크포인트를 선택하세요.")
    if backend in {"redetr_v4", "libreyolo_rtdetrv4", "libreyolo_dfine", "libreyolo_yolo9"} and task != "detect":
        raise ValueError("Re-DETR v4 backend는 detect 태스크만 지원합니다.")
    if backend in {"redetr_v4", "libreyolo_rtdetrv4", "libreyolo_dfine"} and (output_names is None or len(output_names) != 2):
        raise ValueError("Re-DETR v4는 pred_boxes와 pred_logits 두 출력 이름이 필요합니다.")
    detection_cpp_supported = task != "detect" or detection_box_encoding in {
        "grid_sigmoid_xywh", "normalized_cxcywh"
    }
    if backend in {"redetr_v4", "libreyolo_rtdetrv4", "libreyolo_dfine"}:
        detection_cpp_supported = detection_box_encoding in {None, "normalized_cxcywh", "normalized_xyxy"}
    if backend == "libreyolo_yolo9":
        detection_cpp_supported = detection_box_encoding == "pixel_xyxy"
    config = {
        "schema_version": 1, "backend": backend, "model_path": onnx_filename,
        "task": task, "num_classes": num_classes, "input_channels": in_channels,
        "input_height": size[0], "input_width": size[1], "input_name": input_name,
        "output_name": (output_names or [OUTPUT_NAMES.get(task, "output")])[0],
        "output_names": output_names or [OUTPUT_NAMES.get(task, "output")],
        "normalize_mean": preprocessing.get("normalize_mean", [0.449] if in_channels == 1 else [0.485, 0.456, 0.406]),
        "normalize_std": preprocessing.get("normalize_std", [0.226] if in_channels == 1 else [0.229, 0.224, 0.225]),
        "class_names": list(class_names or []), "preprocessing": preprocessing,
        "verification": verification,
        "cpp_supported": ((backend in {"custom", "builtin"} and task in ("classify", "segment", "detect", "anomaly") and
                            detection_cpp_supported) or
                          (backend == "patchcore" and task == "anomaly")) or
                         (backend in {"efficientnet", "libreyolo_mobilenetv4"} and task == "classify") or
                         (backend in {"redetr_v4", "libreyolo_rtdetrv4", "libreyolo_dfine", "libreyolo_yolo9"} and
                          task == "detect" and detection_cpp_supported),
    }
    if architecture is not None:
        config["architecture"] = architecture
    if backend in {"efficientnet", "libreyolo_mobilenetv4"}:
        config["postprocessing"] = {"output": "logits", "softmax_axis": 1}
        if backend == "efficientnet" and model_config is not None:
            from efficientnet_contract import model_input_contract
            config["model_config"] = {**model_config, **model_input_contract(model_config, in_channels)}
        elif model_config is not None:
            config["model_config"] = dict(model_config)
    elif backend == "builtin" and model_config is not None:
        config["model_config"] = dict(model_config)
    elif backend in {"redetr_v4", "libreyolo_rtdetrv4", "libreyolo_dfine"}:
        config["postprocessing"] = {
            "box_format": detection_box_encoding or "normalized_cxcywh",
            "objectness": "none", "class_scores": "sigmoid",
            "confidence": "class_score", "class_aware_nms": True,
            "confidence_threshold": .25, "iou_threshold": .5, "max_detections": 300,
        }
        if model_config is not None:
            config["model_config"] = dict(model_config)
            if "variant" in model_config:
                config["variant"] = model_config["variant"]
    if preprocessing.get("center_crop"):
        # Older C++ readers must reject this contract instead of ignoring the ROI.
        config["schema_version"] = 2
    if config["cpp_supported"]:
        from opencv_preprocess import resize_contract
        preprocessing = resize_contract(preprocessing)
        config["schema_version"] = 5
        config["preprocessing"] = {**preprocessing,
            "color_order": "GRAY" if in_channels == 1 else "RGB",
            "center_crop": preprocessing.get("center_crop")}
    if backend == "custom" and task == "detect":
        config["postprocessing"] = {"box_format": "normalized_cxcywh", "objectness": "sigmoid",
                                    "class_scores": "sigmoid", "confidence": "objectness_times_class",
                                    "class_aware_nms": True, "confidence_threshold": .25,
                                    "iou_threshold": .5, "max_detections": 300,
                                    "box_encoding": detection_box_encoding or "legacy_raw"}
    if backend == "custom" and task == "anomaly":
        config["postprocessing"] = {"score": "mean_absolute_reconstruction_error",
                                    "threshold": 0.0, "map": "per_pixel_mean_absolute_error"}
    from model_version import stamp_model_version
    stamp_model_version(config)
    path = Path(output_dir) / config_filename
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return str(path)


def _upstream_onnx_tensor_names(onnx_path, family):
    """Read the names shipped to SDKs; preserve upstream output semantic order."""
    import onnx
    graph = onnx.load(str(onnx_path), load_external_data=False).graph
    # Older ONNX exporters can list stored weights among graph inputs. They are
    # not runtime image feeds and must not replace the actual input in JSON.
    initializers = {value.name for value in graph.initializer}
    initializers.update(value.values.name for value in graph.sparse_initializer)
    inputs = [value.name for value in graph.input if value.name not in initializers]
    outputs = [value.name for value in graph.output]
    expected_outputs = 2 if family in {"rtdetrv4", "dfine"} else 1
    if len(inputs) != 1 or len(outputs) != expected_outputs:
        raise ValueError(f"LibreYOLO ONNX 입출력 개수 오류: 입력 1개·출력 {expected_outputs}개 필요 "
                         f"(실제 입력 {len(inputs)}개·출력 {len(outputs)}개)")
    return inputs[0], outputs


def _export_upstream_checkpoint(checkpoint_path, output, checkpoint, *, opset_version,
                                dynamic_batch, simplify, verify, log):
    """Export shipped LibreYOLO checkpoints without rebuilding them as CustomCSP."""
    import onnx
    import onnxruntime as ort
    import torch
    from upstream_models import load_upstream_checkpoint

    ort.disable_telemetry_events()  # Also applies to sessions created by the native exporter.
    spec = _upstream_spec(checkpoint)
    family = spec["family"]
    backend = {"mobilenetv4": "libreyolo_mobilenetv4", "yolo9": "libreyolo_yolo9",
               "rtdetrv4": "libreyolo_rtdetrv4", "dfine": "libreyolo_dfine"}[family]
    output = Path(output)
    config_name = output.with_suffix(".json").name
    with tempfile.TemporaryDirectory(prefix=".onnx-export-", dir=output.parent) as temporary:
        stage = Path(temporary)
        staged_model = stage / output.name
        log(f"내보내기 시작: LibreYOLO {family}")
        if family == "mobilenetv4":
            log("LibreYOLO 분류: 전체 입력 영역 크기 조정, 자동 중앙 자르기 없음")
            if checkpoint.get("studio_preprocessing") is None:
                log("기존 가중치를 전체 영상 전처리로 내보냅니다. 이전 중앙 자르기 추론과 판정이 달라질 수 있습니다.")
        model = load_upstream_checkpoint(checkpoint_path, device="cpu")
        height, width = spec["input_height"], spec["input_width"]
        region = spec["preprocessing"].get("original_size_region")
        export_backend = "libreyolo_public_api"
        if family == "mobilenetv4" and height != width and region:
            # LibreYOLO 1.5's public exporter rejects rectangles for MobileNetV4.
            # Its classifier module directly returns the logits used in native predict.
            export_to_onnx(model.model.cpu().eval(), torch.zeros(1, 3, height, width),
                           staged_model, opset_version, dynamic_batch, "classify")
            if simplify:
                simplify_onnx(staged_model)
            exported = staged_model
            export_backend = "studio_full_frame_classifier"
        else:
            from upstream_original_size import detector_size
            canvas = detector_size(family, height, width) if region and spec["task"] == "detect" else (height, width)
            # The DETR decoder only repeats anchors when its trace input contains
            # multiple samples. That branch also runs correctly for a single sample.
            trace_batch = {"batch": 2} if dynamic_batch and family in {"dfine", "rtdetrv4"} else {}
            exported = Path(model.export(format="onnx", output_path=str(staged_model),
                                         imgsz=canvas, opset=opset_version, dynamic=dynamic_batch,
                                         simplify=simplify, device="cpu", **trace_batch))
        if exported.resolve() != staged_model.resolve() or not staged_model.is_file():
            raise ValueError("LibreYOLO ONNX exporter가 요청한 출력 파일을 생성하지 않았습니다")
        if region and spec["task"] == "detect":
            from native_detection_export import add_source_frame_interface
            add_source_frame_interface(staged_model, family, region, spec["num_classes"], opset_version)
        onnx.checker.check_model(str(staged_model))
        input_name, output_names = _upstream_onnx_tensor_names(staged_model, family)
        if verify:
            generator = torch.Generator().manual_seed(42)
            dummy = torch.randn(1, 3, spec["input_height"], spec["input_width"], generator=generator)
            log("ONNX Runtime 검증: LibreYOLO가 내보낸 원본 PyTorch 텐서와 비교 (seeded+zero)")
            verify_upstream_onnx(staged_model, model, spec, dummy)
            verify_upstream_onnx(staged_model, model, spec, torch.zeros_like(dummy))
            if dynamic_batch:
                verify_upstream_onnx(staged_model, model, spec, dummy.repeat(2, 1, 1, 1))
        detection_encoding = ("pixel_xyxy" if family == "yolo9" else "normalized_cxcywh")
        staged_config = create_inference_config(
            stage, spec["task"], spec["num_classes"],
            [spec["input_height"], spec["input_width"]], 3, output.name,
            spec["class_names"], preprocessing=spec["preprocessing"], backend=backend,
            verification="passed" if verify else "skipped", config_filename=config_name,
            input_name=input_name, output_names=output_names, detection_box_encoding=detection_encoding,
            model_config={"model_family": family, "upstream_export": export_backend})
        manifest = json.loads(Path(staged_config).read_text(encoding="utf-8"))
        from native_patches import validate_patches
        patches = validate_patches(checkpoint.get("studio_patches"), spec["task"])
        if patches:
            if patches["size"] != spec["input_height"]:
                raise ValueError("패치 크기와 모델 입력 크기가 다릅니다")
            manifest["patches"] = patches
        if patches or spec["task"] == "detect":
            manifest["schema_version"] = 7
        manifest["export"] = {"opset": opset_version, "precision": "float32",
                              "dynamic_batch": dynamic_batch,
                              "verification_tolerance": verification_tolerances(spec["task"]),
                              "verification_reference": "libreyolo_exported_pytorch_graph"}
        if family in {"dfine", "rtdetrv4"}:
            manifest["postprocessing"].update(selection="query_class_topk", class_aware_nms=False)
            if verify:
                from detection_export_validation import CONFIDENCE_FLOOR
                manifest["postprocessing"]["validated_confidence_floor"] = CONFIDENCE_FLOOR
                manifest["export"]["verification_policy"] = "detr_detection_set_v1"
                manifest["export"]["verification_scope"] = "seeded_and_zero_probes; detections >= confidence floor"
        if family == "yolo9":
            manifest["postprocessing"] = {
                "box_format": "pixel_xyxy", "objectness": "none",
                "class_scores": "probabilities", "confidence": "class_score",
                "class_aware_nms": True, "confidence_threshold": .25,
                "iou_threshold": .5, "max_detections": 300,
            }
        Path(staged_config).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(staged_model, output)
        config_path = output.with_suffix(".json")
        os.replace(staged_config, config_path)
    result = {"output_path": str(output), "config_path": str(config_path),
              "file_size_mb": output.stat().st_size / (1024 * 1024), "backend": backend,
              "verification": "passed" if verify else "skipped", "task": spec["task"],
              "cpp_supported": manifest["cpp_supported"],
              "model_version": manifest["model_version"], "model_exported_at": manifest["model_exported_at"]}
    log(f"내보내기 완료: {output}\n배포 설정: {config_path}\n검증: {result['verification']}")
    return result


def _export_checkpoint(checkpoint_path, output_path, opset_version=17, dynamic_batch=False,
                      simplify=False, verify=True, overrides=None, log=print, *,
                      validation_dir=None, allow_precision_fallback=False, fp16_reference=False):
    """검증 완료 후 ONNX와 동일 이름의 .json을 대상 폴더에 배치한다."""
    import torch
    import onnx
    output = Path(output_path).resolve()
    if output.suffix.lower() != ".onnx":
        raise ValueError("출력 파일 확장자는 .onnx여야 합니다.")
    output.parent.mkdir(parents=True, exist_ok=True)
    # 사용자 선택 체크포인트를 로드한다.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    backend = checkpoint_backend(checkpoint)
    if fp16_reference and backend == "sam2":
        raise ValueError("SAM2 인코더·디코더 두 그래프의 FP16 내보내기는 지원하지 않습니다.")
    if fp16_reference and backend != "efficientnet":
        # The final FP16 comparison consumes the corpus using its deployment preprocessing.
        validation_dir = None
    if validation_dir and backend != "efficientnet":
        raise ValueError("실제 이미지 분류 검증은 현재 EfficientNet 내보내기에서 지원합니다")
    if backend not in {"custom", "efficientnet", "builtin", "patchcore", "dinomaly", "redetr_v4", "sam2", "libreyolo"}:
        raise ValueError("지원하지 않는 모델 형식입니다. 등록된 모델 체크포인트를 선택하세요.")
    if output.resolve() == Path(checkpoint_path).resolve():
        raise ValueError("체크포인트와 ONNX 출력 경로가 같을 수 없습니다.")
    if backend == "dinomaly":
        from dinomaly_runtime import export_dinomaly_checkpoint
        if dynamic_batch:
            log("Dinomaly는 고정 batch 1로 내보냅니다")
        return export_dinomaly_checkpoint(checkpoint_path, output_path, verify=verify, opset=opset_version, log=log)
    if backend == "patchcore":
        from export_patchcore_onnx import export_patchcore_checkpoint
        return export_patchcore_checkpoint(checkpoint_path, output_path, verify=verify,
                                           opset=opset_version, simplify=simplify, log=log)
    if backend == "sam2":
        if checkpoint.get("type") == "sam2_finetune":
            from export_sam2_onnx import export_official_sam2_checkpoint
            model_id = checkpoint.get("model_id")
            if not isinstance(model_id, str) or not model_id:
                raise ValueError("SAM2 미세조정 체크포인트에 model_id가 없습니다.")
            return export_official_sam2_checkpoint(model_id, checkpoint_path, output.parent,
                                                    verify=verify, opset=opset_version, log=log)
        from export_sam2_onnx import export_sam2_checkpoint
        return export_sam2_checkpoint(checkpoint_path, output.parent, verify=verify,
                                      opset=opset_version, log=log)
    if backend == "libreyolo":
        return _export_upstream_checkpoint(checkpoint_path, output, checkpoint,
                                           opset_version=opset_version, dynamic_batch=dynamic_batch,
                                           simplify=simplify, verify=verify, log=log)
    config_name = output.with_suffix(".json").name
    with tempfile.TemporaryDirectory(prefix=".onnx-export-", dir=output.parent) as temp:
        stage = Path(temp)
        staged_model = stage / output.name
        runtime_settings = None
        runtime_attempts = []
        classification_validation = None
        log(f"내보내기 시작: {backend}")
        if backend in {"custom", "efficientnet", "builtin", "redetr_v4"}:
            spec = resolve_checkpoint_spec(checkpoint, overrides)
            model = load_custom_model(checkpoint, spec)
            whole = whole_image_contract(spec, model, (overrides or {}).get("region_size"))
            if whole is not None:
                spec = {**spec, "input_height": whole["input"][0], "input_width": whole["input"][1],
                        "preprocessing": {**spec["preprocessing"], "whole_image": whole}}
                mode = "원본 크기 학습 모델" if spec["original_size_region"] is not None else "패치 학습 모델"
                region_label = f"{whole['region'][0]}×{whole['region'][1]} px"
                if whole["scaled"] != whole["region"]:
                    region_label += f" → {whole['scaled'][0]}×{whole['scaled'][1]} px"
                log(f"{mode}: 판정 영역 {region_label} · ONNX 입력 {whole['input'][1]}×{whole['input'][0]} px")
            defect_rules = (deployment_defect_rules(checkpoint_path, list(spec["class_names"]))
                            if spec["task"] == "segment" else None)
            if defect_rules is not None:
                log("판정 기준 포함: 기본 면적 ≥ {min_area}px · 점수 ≥ {min_score:.2f}".format(**defect_rules)
                    + "".join(f" | {c['class_name']} 면적 ≥ {c['min_area']}px · 점수 ≥ {c['min_score']:.2f}"
                              for c in defect_rules["classes"]))
            reference_model = model if backend == "efficientnet" else None
            verification_profile = verification_tolerances(spec["task"])
            if backend == "efficientnet":
                from efficientnet import prepare_for_inference
                model = prepare_for_inference(model)
                log(f"추론 최적화: {model.inference_optimization}")
            generator = torch.Generator().manual_seed(42)
            dummy = torch.randn(1, spec["in_channels"], spec["input_height"], spec["input_width"], generator=generator)
            if backend == "efficientnet":
                from classification_export_validation import classification_image_probe, classification_center_probe
                dummy = classification_image_probe(dummy.shape, spec["preprocessing"])
                log("분류 검증 입력: 0~255 픽셀 생성 후 체크포인트의 정규화 적용 (이미지 범위 보존)")
            log(f"ONNX 그래프 생성: opset={opset_version}, 입력={tuple(dummy.shape)}")
            redetr_outputs = ["pred_boxes", "pred_logits"] if backend == "redetr_v4" else None
            export_kwargs = {} if redetr_outputs is None else {"output_names": redetr_outputs}
            if backend == "efficientnet" and validation_dir and verify:
                from classification_export_validation import export_validated_fp32
                model, runtime_settings, classification_validation = export_validated_fp32(
                    reference_model, spec, staged_model, dummy, validation_dir=validation_dir,
                    opset=opset_version, dynamic_batch=dynamic_batch, log=log,
                    allow_precision_fallback=allow_precision_fallback)
                runtime_attempts = classification_validation["attempts"]
            else:
                export_to_onnx(model, dummy, staged_model, opset_version, dynamic_batch,
                               spec["task"], **export_kwargs)
            if simplify and classification_validation is None:
                simplify_onnx(staged_model)
            if verify and classification_validation is None:
                # Fusion is itself a numerical transformation. Every EfficientNet
                # candidate must agree with one original checkpoint reference.
                log("ONNX Runtime 검증: 원본 체크포인트 PyTorch 출력과 비교 "
                    f"(atol={verification_profile['atol']}, rtol={verification_profile['rtol']}, probes=seeded+zero)")
                failed_probe, failed_probe_name = dummy, "seeded"
                def verify_candidate(candidate, settings=None):
                    nonlocal failed_probe, failed_probe_name
                    probes = [("seeded", dummy), ("zero", torch.zeros_like(dummy))]
                    if backend == "efficientnet":
                        probes[1] = ("zero", classification_center_probe(dummy.shape, spec["preprocessing"]))
                    if dynamic_batch:
                        probes.append(("dynamic_batch_2", dummy.repeat(2, 1, 1, 1)))
                    for probe_name, probe in probes:
                        failed_probe, failed_probe_name = probe, probe_name
                        kwargs = {} if settings is None else {"runtime_settings": settings}
                        if reference_model is not None:
                            kwargs["reference_model"] = reference_model
                        verified = (verify_redetr_onnx(staged_model, probe, candidate)
                                    if backend == "redetr_v4"
                                    else verify_onnx(staged_model, probe, candidate, task=spec["task"], **kwargs))
                        if not verified:
                            raise ValueError("ONNX 검증 실패")
                try:
                    verify_candidate(model)
                except ValueError as optimized_error:
                    if backend != "efficientnet":
                        raise
                    log(f"고속 FP32 후보 제외 — 다른 실행 방식 검사 중: {optimized_error}")
                    log("원본 FP32 그래프로 재시도: Conv/BN 사전 융합·상수 폴딩·단순화 제외")
                    model = load_custom_model(checkpoint, spec).cpu().float().eval()
                    model.inference_optimization = {
                        "conv_bn_fused": 0, "channels_last": False,
                        "constant_folding": False, "simplified": False,
                        "fallback": "unfused_fp32",
                    }
                    export_to_onnx(model, dummy, staged_model, opset_version, dynamic_batch,
                                   spec["task"], constant_folding=False)
                    try:
                        verify_candidate(model)
                    except ValueError as original_error:
                        threads = max(1, min(torch.get_num_threads(), 4))
                        # Keep strict parity first: it is stronger and remains valid
                        # even when a model has a naturally tiny class margin.
                        for level in ("all", "basic", "disabled"):
                            settings = {"graph_optimization_level": level, "num_threads": threads}
                            log(f"원본 그래프 실행 설정 재시도: 최적화={level}, CPU {threads} threads")
                            try:
                                verify_candidate(model, settings)
                            except ValueError as runtime_error:
                                runtime_attempts.append({**settings, "passed": False,
                                                         "probe": failed_probe_name, "error": str(runtime_error)})
                            else:
                                runtime_settings = settings
                                runtime_attempts.append({**settings, "passed": True})
                                log(f"모든 입력 검증 통과: 최적화={level}, CPU {threads} threads. 배포 JSON에 설정 저장")
                                break
                        if runtime_settings is None:
                            from efficientnet import prepare_native_bn_export
                            log("BatchNorm 계수 고정 그래프로 재시도: PyTorch 정규화 계수 보존, Conv 융합 제외")
                            for emulate_fma in (False, True):
                                model = prepare_native_bn_export(reference_model, emulate_fma=emulate_fma)
                                graph_name = model.inference_optimization["fallback"]
                                log(f"BatchNorm 연산 방식: {graph_name}")
                                export_to_onnx(model, dummy, staged_model, opset_version, dynamic_batch,
                                               spec["task"], constant_folding=False)
                                for count in dict.fromkeys((threads, 1)):
                                    settings = {"graph_optimization_level": "disabled", "num_threads": count}
                                    try:
                                        verify_candidate(model, settings)
                                    except ValueError as runtime_error:
                                        runtime_attempts.append({**settings, "graph": graph_name,
                                                                 "passed": False, "probe": failed_probe_name,
                                                                 "error": str(runtime_error)})
                                    else:
                                        runtime_settings = settings
                                        runtime_attempts.append({**settings, "graph": graph_name, "passed": True})
                                        log("BatchNorm 계수 고정 그래프: 모든 입력 원본 출력 비교 통과")
                                        break
                                if runtime_settings is not None:
                                    break
                        if runtime_settings is None and spec["task"] == "classify":
                            from classification_export_validation import export_validated_synthetic_fp32, SYNTHETIC_POLICY
                            try:
                                model, runtime_settings, classification_validation = export_validated_synthetic_fp32(
                                    reference_model, spec, staged_model, dummy, opset=opset_version,
                                    dynamic_batch=dynamic_batch, log=log)
                            except Exception as decision_error:
                                details = getattr(decision_error, "validation_attempts", [])
                                if details:
                                    runtime_attempts.extend(details)
                                else:
                                    runtime_attempts.append({"graph": SYNTHETIC_POLICY,
                                        "passed": False, "error": str(decision_error)})
                                log(f"분류 판정 기반 FP32 후보 없음: {decision_error}")
                            else:
                                runtime_attempts.extend(classification_validation["attempts"])
                                log("분류 판정 기반 FP32 검증 통과: 선택 그래프와 실행 설정을 배포 JSON에 저장")
                        if runtime_settings is None and allow_precision_fallback:
                            from efficientnet_precision import prepare_precision_export
                            log("고정밀 ONNX 재시도: 내부 FP64 계산, 입출력 FP32 유지. 추론 속도는 느려질 수 있습니다")
                            model = prepare_precision_export(reference_model)
                            settings = {"graph_optimization_level": "disabled", "num_threads": threads}
                            try:
                                export_to_onnx(model, dummy, staged_model, opset_version,
                                               dynamic_batch, spec["task"], constant_folding=False)
                                verify_candidate(model, settings)
                            except Exception as precision_error:
                                runtime_attempts.append({**settings, "graph": "portable_fp64",
                                    "passed": False, "probe": failed_probe_name, "error": str(precision_error)})
                            else:
                                runtime_settings = settings
                                runtime_attempts.append({**settings, "graph": "portable_fp64", "passed": True})
                                log("고정밀 ONNX: 모든 검사 입력이 원본 FP32 출력 비교 통과")
                                from efficientnet_precision_tuning import tune_precision_export
                                log("검증을 유지하며 FP64 범위 축소·추론 속도 측정 중")
                                model, runtime_settings = tune_precision_export(
                                    reference_model, model, staged_model, dummy, runtime_settings,
                                    verify_candidate, opset=opset_version, dynamic_batch=dynamic_batch,
                                    attempts=runtime_attempts, log=log)
                        if runtime_settings is None:
                            # Diagnose the original graph, not a differently
                            # lowered rescue graph against an altered reference.
                            export_to_onnx(reference_model, dummy, staged_model, opset_version,
                                           dynamic_batch, spec["task"], constant_folding=False)
                            _raise_efficientnet_verification_error(
                                reference_model, staged_model, failed_probe, failed_probe_name, opset_version,
                                optimized_error, original_error, runtime_attempts, log)
            metadata = {"task": spec["task"], "num_classes": spec["num_classes"],
                        "input_size": [spec["input_height"], spec["input_width"]],
                        "in_channels": spec["in_channels"], "class_names": spec["class_names"],
                        "preprocessing": spec["preprocessing"]}
            if backend == "efficientnet":
                metadata["architecture"] = spec["model_config"]["architecture"]
                metadata["model_config"] = model.checkpoint_config()
            if backend == "builtin":
                metadata["architecture"] = spec["model_config"]["model_id"]
                metadata["model_config"] = {"model_id": spec["model_config"]["model_id"]}
                if metadata["architecture"] == "mask2former_swin_small":
                    metadata["model_config"]["num_queries"] = spec["model_config"]["num_queries"]
            if backend == "redetr_v4":
                metadata["model_config"] = dict(spec["model_config"])
                metadata["model_config"]["output_names"] = ["pred_boxes", "pred_logits"]
                metadata["detection_box_encoding"] = metadata["model_config"].get(
                    "boxes_format", "normalized_cxcywh")
            if spec["task"] == "detect":
                metadata.setdefault("detection_box_encoding",
                                    spec["model_config"].get("detection_box_encoding", "legacy_raw"))
        else:
            raise ValueError(f"내보내기 미지원: {backend}")
        onnx.checker.check_model(str(staged_model))
        staged_config = create_inference_config(stage, onnx_filename=output.name,
            backend=backend, verification="passed" if verify else "skipped",
            config_filename=config_name, output_names=(redetr_outputs if backend == "redetr_v4" else None),
            **metadata)
        manifest = json.loads(Path(staged_config).read_text(encoding="utf-8"))
        manifest["export"] = {"opset": opset_version, "precision": "float32", "dynamic_batch": dynamic_batch}
        if backend in {"custom", "efficientnet", "builtin", "redetr_v4"}:
            manifest["export"]["verification_tolerance"] = verification_profile
        if backend == "efficientnet":
            manifest["export"]["optimization"] = model.inference_optimization
            manifest["export"]["io_precision"] = "float32"
            manifest["export"]["compute_precision"] = model.inference_optimization.get("compute_precision", "float32")
            manifest["export"]["verification_reference"] = "original_checkpoint_pytorch"
            if verify:
                manifest["export"]["verification_input_domain"] = "normalized_pixels_0_to_1"
            if classification_validation is not None:
                manifest["export"]["classification_validation"] = classification_validation
                manifest["export"]["strict_logit_tolerance_diagnostic_only"] = manifest["export"].pop("verification_tolerance")
                manifest["export"]["verification_policy"] = classification_validation["policy"]
                manifest["export"]["verification_input_domain"] = classification_validation["input_domain"]
            if runtime_settings is not None:
                # Earlier SDKs must reject this contract instead of silently
                # enabling ALL again and undoing the verified fallback.
                manifest["schema_version"] = 6
                manifest["onnxruntime"] = {"graph_optimization_level": runtime_settings["graph_optimization_level"]}
                manifest["num_threads"] = runtime_settings["num_threads"]
                manifest["export"]["verified_runtime_settings"] = runtime_settings
                manifest["export"]["runtime_attempts"] = runtime_attempts
        if backend in {"custom", "builtin"} and spec["task"] == "segment":
            if spec["preprocessing"].get("tiling") and "whole_image" not in spec["preprocessing"]:
                manifest["schema_version"] = 8
                manifest["cpp_supported"] = True
                manifest["export"]["spatial_execution"] = "fixed_tiles_v1"
            if defect_rules is not None:
                # C++ SDK가 Segment에서 기준 미달 덩어리를 마스크에서 지운다 (설비 코드 변경 없음)
                manifest.setdefault("postprocessing", {})["defect_rules"] = defect_rules
        if backend == "redetr_v4":
            manifest["export"]["output_names"] = ["pred_boxes", "pred_logits"]
            manifest["postprocessing"]["class_scores"] = spec["model_config"].get("score_activation", "sigmoid")
        Path(staged_config).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        # 검증 실패 시 기존 파일은 그대로 유지된다. 각 파일은 같은 파일시스템에서 교체한다.
        os.replace(staged_model, output)
        config_path = output.with_suffix(".json")
        os.replace(staged_config, config_path)
    result = {"output_path": str(output), "config_path": str(config_path),
              "file_size_mb": output.stat().st_size / (1024 * 1024),
              "backend": backend, "verification": "passed" if verify else "skipped",
              "task": metadata["task"], "cpp_supported": manifest["cpp_supported"],
              "model_version": manifest["model_version"], "model_exported_at": manifest["model_exported_at"]}
    if runtime_settings is not None:
        result["runtime_settings"] = runtime_settings
    if backend == "efficientnet":
        result["optimization"] = manifest["export"]["optimization"]
        if classification_validation is not None:
            result["classification_validation"] = classification_validation
    log(f"내보내기 완료: {output}\n배포 설정: {config_path}\n검증: {result['verification']}")
    return result


def _raise_efficientnet_verification_error(model, path, probe, probe_name, opset,
                                         optimized_error, original_error, attempts, log):
    log("ONNX 수치 원인 진단: 실행 최적화·FP64·중간 레이어 비교 중")
    try:
        from onnx_diagnostics import diagnose_efficientnet
        numeric = diagnose_efficientnet(model, path, probe, probe_name=probe_name, opset=opset)
        summary = numeric["summary"]
        if numeric.get("first_divergent_stage"):
            summary += f"; 진단 그래프 최초 차이: {numeric['first_divergent_stage']}"
        operator = numeric.get("operator_diagnostic", {})
        if operator.get("first_local_difference"):
            summary += f"; 동일 입력 연산 비교 실패: {operator['first_local_difference']}"
        elif operator.get("first_propagated_difference"):
            summary += f"; 누적 차이 관측: {operator['first_propagated_difference']} (단일 연산 원인 미확정)"
    except Exception as diagnostic_error:
        numeric = {"diagnostic_error": str(diagnostic_error)}
        summary = f"추가 수치 진단 실패: {diagnostic_error}"
    numeric["runtime_attempts"] = attempts
    numeric["initial_failures"] = {"optimized": str(optimized_error), "unfused_fp32": str(original_error)}
    # The full candidate list belongs in JSON, not in a multi-screen error
    # popup. Prefer an observed class change over a generic numeric mismatch.
    failures = [item for item in attempts if not item.get("passed", False)]
    representative = next((item for item in failures
        if any(word in item.get("error", item.get("reason", ""))
               for word in ("판정 불일치", "top-1 불일치"))), failures[-1] if failures else {})
    reason = str(representative.get("error", representative.get("reason", original_error)))
    checked = representative.get("probe", representative.get("checking", probe_name))
    log("수치 진단: " + summary)
    raise ExportVerificationError(
        f"최적화·원본 그래프 및 실행 설정 모두 ONNX 검증 실패.\n"
        f"대표 실패 (입력={checked}): {reason[:300]}\n"
        f"수치 진단: {summary}\n"
        f"실행 후보 {len(attempts)}개 및 최초 실패의 상세 결과는 진단 JSON에 기록합니다.", numeric
    ) from original_error


def _paths_alias(first, second):
    """Include hard links as well as symlinks when protecting source files."""
    first, second = Path(first), Path(second)
    if first.resolve() == second.resolve():
        return True
    try:
        return first.samefile(second)
    except OSError:
        return False


def _destination_lock(output_path):
    """Serialize independently launched exports of the same model/config pair."""
    import hashlib
    from filelock import FileLock

    output = Path(output_path).resolve()
    identity = os.path.normcase(os.fspath(output))
    digest = hashlib.sha256(os.fsencode(identity)).hexdigest()
    lock_dir = Path(tempfile.gettempdir()) / "deep-vision-studio-export-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    return FileLock(lock_dir / (digest + ".lock"), timeout=0)


def export_checkpoint(checkpoint_path, output_path, opset_version=17, dynamic_batch=False,
                      simplify=False, verify=True, overrides=None, log=print,
                      bundle_output=None, validation_dir=None, allow_precision_fallback=False,
                      encryption_key_path=None, sam2_model_id="", precision="float32",
                      calibration_dir=None, calibration_count=16):
    """실패 단계와 환경을 자동 기록한다. 검증 실패한 모델은 배포하지 않는다.

    ``bundle_output`` is optional so existing callers can keep the historical
    ``.onnx + .json`` output while release tooling can atomically produce a
    self-contained ``.dvdeploy`` directory for the native SDK.
    """
    import importlib.metadata
    import platform
    import traceback
    events = []
    sources = [checkpoint_path]
    if encryption_key_path:
        sources.append(encryption_key_path)
    diagnostic_path = Path(output_path).with_suffix(".export-error.json")
    # Diagnostics must never overwrite/delete a checkpoint, key, deployment, or
    # a symlink target. Unusual filenames are valid; do not assume key suffixes.
    if diagnostic_path.is_symlink() or any(
        _paths_alias(diagnostic_path, path) for path in [*sources, output_path, Path(output_path).with_suffix(".json")]
    ):
        diagnostic_path = None
    def report(message):
        events.append(str(message))
        try:
            log(message)
        except UnicodeEncodeError:
            if log is not print:
                raise  # Application callbacks must retain their original error contract.
            import sys
            encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
            # Legacy Windows redirected consoles may be CP1252/CP949. Keep the
            # original Unicode in diagnostics; escape only unsupported console text.
            print(str(message).encode(encoding, errors="backslashreplace").decode(encoding))
    from filelock import Timeout
    lock = _destination_lock(output_path)
    try:
        lock.acquire()
    except Timeout as exc:
        # Diagnostics belong to the active export as well.
        raise ValueError("같은 경로에 모델을 내보내는 작업이 이미 진행 중입니다.") from exc
    try:
        report("체크포인트 및 ONNX 의존성 로드")
        if any(_paths_alias(output_path, path) for path in sources):
            raise ValueError("출력 파일은 체크포인트 또는 암호키와 다른 경로에 저장해야 합니다.")
        if validation_dir and not verify:
            raise ValueError("실제 이미지 검증을 사용하려면 출력 검증을 켜세요")
        if precision not in {"float32", "float16", "int8"}:
            raise ValueError("내보내기 정밀도는 float32, float16 또는 int8이어야 합니다")
        if precision == "float16":
            if not verify:
                raise ValueError("FP16 배포 내보내기에는 출력 검증이 필요합니다.")
            if allow_precision_fallback:
                raise ValueError("FP16 변환에는 FP32 기준 그래프가 필요합니다. FP64 호환 옵션을 해제하세요.")
            if sam2_model_id:
                raise ValueError("SAM2 인코더·디코더 두 그래프의 FP16 내보내기는 지원하지 않습니다.")
            if not encryption_key_path:
                model, config = Path(output_path), Path(output_path).with_suffix(".json")
                if (model.is_symlink() or config.is_symlink() or _paths_alias(model, config)
                        or any(_paths_alias(config, source) for source in sources)):
                    raise ValueError("FP16 모델과 JSON은 원본 파일 및 링크와 다른 경로에 저장해야 합니다.")
        if precision == "int8" and (not calibration_dir or not verify):
            raise ValueError("INT8은 출력 검증과 실제 보정 이미지 폴더가 필요합니다")
        if precision == "int8" and (type(calibration_count) is not int or calibration_count < 1):
            raise ValueError("INT8 보정 이미지 수는 1 이상의 정수여야 합니다")
        def fp32_export(destination):
            if sam2_model_id:
                if dynamic_batch or simplify:
                    report("SAM2는 고정 image batch와 dynamic prompt 계약을 사용합니다. 동적 배치/단순화 옵션은 적용하지 않습니다.")
                from export_sam2_onnx import export_official_sam2_checkpoint
                return export_official_sam2_checkpoint(sam2_model_id, checkpoint_path,
                    Path(destination).parent, verify=verify, opset=opset_version, log=report)
            return _export_checkpoint(checkpoint_path, destination, opset_version, dynamic_batch,
                                      simplify, verify, overrides, report, validation_dir=validation_dir,
                                      allow_precision_fallback=allow_precision_fallback and precision == "float32",
                                      fp16_reference=precision == "float16")
        def run_export(destination):
            if precision == "float32":
                return fp32_export(destination)
            if precision == "float16":
                from export_fp16_onnx import export_fp16
                return export_fp16(fp32_export, destination, validation_dir=validation_dir, log=report)
            import tempfile
            from quantize_onnx import quantize_segment
            with tempfile.TemporaryDirectory(prefix=".int8-export-", dir=Path(destination).parent) as directory:
                fp32 = fp32_export(Path(directory) / "reference.onnx")
                output_json = quantize_segment(fp32["config_path"], calibration_dir, count=calibration_count,
                                               output_json=Path(destination).with_suffix(".json"), log=report)
                result = dict(fp32, output_path=str(Path(destination)), config_path=str(output_json),
                              precision="int8", verification="int8_compared", file_size_mb=Path(destination).stat().st_size/1024**2)
                manifest = json.loads(output_json.read_text(encoding="utf-8"))
                result["quantization_comparison"] = manifest["export"]["quantization"].get("comparison", {})
                # The converted model has its own timestamp, not the FP32 reference's.
                result.update(model_version=manifest["model_version"], model_exported_at=manifest["model_exported_at"])
                return result
        if encryption_key_path:
            if bundle_output is not None:
                raise ValueError("암호화 파일 자체가 배포 번들입니다. --bundle과 함께 사용할 수 없습니다.")
            from model_crypto import encrypted_export
            result = encrypted_export(run_export, output_path, encryption_key_path, report)
        else:
            result = run_export(output_path)
        if result.get("model_version"):
            report(f"모델 버전: {result['model_version']} (내보낸 시각: {result['model_exported_at']})")
        if bundle_output is not None:
            from model_runtime.deployment_bundle import build_deployment_bundle
            source = result.get("output_dir") or result.get("output_path")
            if not source:
                raise ValueError("export result has no deployment source")
            bundle = build_deployment_bundle(source, bundle_output)
            result["bundle_path"] = str(bundle)
            report(f"배포 번들 생성: {bundle}")
    except Exception as error:
        versions = {"python": platform.python_version()}
        try:
            from core.version import APP_VERSION
            versions["studio"] = APP_VERSION
        except ImportError:
            versions["studio"] = "unavailable"
        for name in ("torch", "torchvision", "onnx", "onnxruntime", "onnxsim"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = "not installed"
        diagnostic = {"stage": events[-1], "error": str(error), "versions": versions,
                      "opset": opset_version, "dynamic_batch": dynamic_batch,
                      "platform": {"system": platform.system(), "machine": platform.machine()},
                      "events": events, "traceback": traceback.format_exc()}
        if hasattr(error, "numerical_diagnostic"):
            diagnostic["numerical_diagnostic"] = error.numerical_diagnostic
        report_location = ""
        try:
            if diagnostic_path is None:
                report(json.dumps(diagnostic, ensure_ascii=False))
            else:
                diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
                diagnostic_path.write_text(json.dumps(diagnostic, ensure_ascii=False, indent=2), encoding="utf-8")
                report(f"내보내기 진단 저장: {diagnostic_path}")
                report_location = f"\n상세 진단 파일: {diagnostic_path}"
        except OSError:
            report(json.dumps(diagnostic, ensure_ascii=False))
        # Structured verification failures already contain the diagnostic
        # summary. Repeating the last log line here makes that popup redundant.
        stage = "" if hasattr(error, "numerical_diagnostic") else f" [{diagnostic['stage']}]"
        raise ValueError(f"ONNX 내보내기 실패{stage}: {error}{report_location}") from error
    else:
        try:
            if diagnostic_path is not None:
                diagnostic_path.unlink(missing_ok=True)
        except OSError:
            report("이전 진단 파일 삭제 실패: ONNX 내보내기는 완료되었습니다.")
    finally:
        lock.release()
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="체크포인트 ONNX 내보내기")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="efficientnet.onnx")
    parser.add_argument("--task", choices=list(OUTPUT_NAMES))
    parser.add_argument("--num_classes", type=int)
    parser.add_argument("--in_channels", type=int)
    parser.add_argument("--input_size", type=int)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dynamic_batch", action="store_true")
    parser.add_argument("--simplify", action="store_true")
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--precision", choices=("float32", "float16", "int8"), default="float32")
    parser.add_argument("--calibration-dir", help="INT8 보정용 실제 학습 영상 폴더")
    parser.add_argument("--encryption-key", help="32-byte key file; output must use .dvsenc")
    parser.add_argument("--bundle", help="optional .dvdeploy output directory for C++/C# SDK")
    parser.add_argument("--validation-dir", help="원본 이미지만 담은 폴더 (평면·하위 폴더 가능). EfficientNet FP32 또는 분류·분할 FP16 출력 비교")
    parser.add_argument("--allow-precision-fallback", action="store_true", help="explicitly allow slow FP64 compatibility export")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    export_checkpoint(args.checkpoint, args.output, args.opset, args.dynamic_batch,
                      args.simplify, args.verify,
                      {key: getattr(args, key) for key in ("task", "num_classes", "in_channels", "input_size")},
                      bundle_output=args.bundle, validation_dir=args.validation_dir,
                      allow_precision_fallback=args.allow_precision_fallback,
                      encryption_key_path=args.encryption_key, precision=args.precision, calibration_dir=args.calibration_dir)


if __name__ == "__main__":
    main()
