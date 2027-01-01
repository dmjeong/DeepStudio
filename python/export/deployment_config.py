"""Prepare deployment metadata for the export screen, manifest and native SDKs."""

import json
import math
from pathlib import Path

from export.checkpoint_spec import OUTPUT_NAMES, UPSTREAM_FAMILIES, _positive_int
from train.checkpoint import checkpoint_original_size_region, padded_region_size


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
    from dataset.loaders import scaled_size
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
    c2psa = (checkpoint.get("model_config") or {}).get("unet_c2psa") is True
    has_global_attention = c2psa or str(model_id).startswith(("dinov2_", "dinov3_", "vmamba_")) or model_id in {
        "mask2former_swin_small", "segformer_b2", "efficientvit_b0_seg", "efficientvit_b1_seg",
        "sctnet_s", "eomt_dinov2_small", "cracksegnet",
    }
    preview = {"task": task, "patch": bool(tiling) and task == "segment", "vit": has_global_attention,
               "region": tiling.get("region"), "scale": float(tiling.get("scale", 1.0)), "rules": None}
    try:
        if checkpoint.get("model_family") in UPSTREAM_FAMILIES:
            from dataset.upstream_original_size import checkpoint_region
            native = checkpoint_region(checkpoint)
        elif checkpoint.get("type") == "sam2":
            native = checkpoint.get("original_size_region")
            if native is not None:
                padded_region_size(native)
        elif checkpoint.get("type") in {"dinomaly", "patchcore"}:
            from dataset.patchcore_data import anomaly_input_shape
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
            from models.efficientnet_contract import model_input_contract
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
        from dataset.opencv_preprocess import resize_contract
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
    from export.model_version import stamp_model_version
    stamp_model_version(config)
    path = Path(output_dir) / config_filename
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return str(path)
