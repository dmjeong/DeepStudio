"""모델을 독립적으로 복원하기 위한 체크포인트 메타데이터."""

# 패치 배율 s < 1로 판정 영역을 줄일 때의 이미지 보간 (학습·추론 공통, tiling 규칙에 기록).
# 9.33 첫 구현은 전체 이미지 학습과 같은 INTER_LINEAR_EXACT였다. 이 보간은 줄일 때 주변 2×2 픽셀만 본다:
# 25%면 픽셀 4개 중 2개만 쓰고 2개를 버려, 버려지는 자리에 놓인 1px 크랙이 영상에서 사라졌다(마스크에는 남음).
# INTER_AREA는 모든 픽셀을 평균하므로 1px 크랙이 어느 위치에 있어도 1/4 대비의 선으로 남는다.
PATCH_SCALE_INTERPOLATION = "INTER_AREA"
WHOLE_IMAGE_MULTIPLE = 32


def padded_region_size(region):
    """Return padded (H, W) for a native region stored as (W, H)."""
    if (not isinstance(region, (tuple, list)) or len(region) != 2
            or any(type(value) is not int or value < 1 for value in region)):
        raise ValueError("원본 학습 영역에는 양의 정수 [가로, 세로]가 필요합니다.")
    width, height = region
    step = WHOLE_IMAGE_MULTIPLE
    return ((height + step - 1) // step * step, (width + step - 1) // step * step)


def checkpoint_original_size_region(checkpoint):
    """Read and validate the unpadded region of a native-size checkpoint."""
    enabled = checkpoint.get("original_size_training", False)
    region = checkpoint.get("original_size_region")
    if enabled is False and region is None:
        return None
    task = checkpoint.get("task")
    if enabled is not True or task not in {"classify", "detect", "segment", "anomaly"}:
        raise ValueError("원본 크기 학습 체크포인트 설정이 올바르지 않습니다.")
    preprocessing = checkpoint.get("preprocessing") or {}
    if checkpoint.get("tiling") or preprocessing.get("tiling"):
        raise ValueError("원본 크기 학습 체크포인트에 타일 설정을 함께 저장할 수 없습니다.")
    size = checkpoint.get("input_size")
    size = (size, size) if type(size) is int else size
    expected = padded_region_size(region)
    if task in {"classify", "detect", "anomaly"}:
        expected = (region[1], region[0])
        recorded = preprocessing.get("original_size_region")
        if recorded is not None and recorded != list(region):
            raise ValueError("전처리 원본 학습 영역과 체크포인트가 다릅니다.")
    if not isinstance(size, (tuple, list)) or tuple(size) != expected:
        raise ValueError("원본 학습 영역과 체크포인트 입력 크기가 일치하지 않습니다.")
    crop = checkpoint.get("center_crop") or preprocessing.get("center_crop")
    if crop:
        from dataset.center_crop import validate_center_crop
        crop = validate_center_crop(crop)
        if (crop["width"], crop["height"]) != tuple(region):
            raise ValueError("원본 학습 영역과 저장된 중앙 크롭 크기가 일치하지 않습니다.")
    return tuple(region)


def record_original_size_training(checkpoint, region):
    if region is not None:
        checkpoint["original_size_training"] = True
        checkpoint["original_size_region"] = list(region)
        if checkpoint.get("task") in {"classify", "detect", "anomaly"}:
            checkpoint["preprocessing"]["original_size_region"] = list(region)
        checkpoint_original_size_region(checkpoint)


def previous_best_path(resume_path):
    """Locate the real Best after the desktop publisher renames best.pt."""
    import json
    from pathlib import Path

    resume_path = Path(resume_path)
    folder = resume_path.parent.resolve()
    fixed = folder / "best.pt"
    if fixed.is_file():
        return fixed
    selection = folder / "best_selection.json"
    if selection.is_file():
        metadata = json.loads(selection.read_text(encoding="utf-8-sig"))
        selected = (folder / metadata["checkpoint"]).resolve()
        if not selected.is_relative_to(folder) or not selected.is_file():
            raise ValueError("Best 선정 기록의 체크포인트가 없거나 실행 폴더 밖에 있습니다")
        return selected
    if resume_path.name.startswith("best_") and resume_path.is_file():
        return resume_path
    return None


def tiling_contract(patch_size, scale=1.0, region=None):
    """패치 학습 모델의 추론 규칙: 원본 해상도에서 tile×tile 창을 overlap만큼 겹쳐 민다.

    겹침은 타일의 1/4. 각 타일은 이미지 안쪽으로 난 가장자리 overlap/2 띠를 거의 믿지 않고(가중치 1e-4),
    이웃 타일의 안쪽이 그 자리를 채운다 (blend = center_weighted_softmax). None이면 전체 이미지 리사이즈 모델.
    """
    if not patch_size:
        return None
    tile = int(patch_size)
    if tile < 32:
        raise ValueError("타일 크기는 32px 이상이어야 합니다")
    scale = float(scale)
    if not 0 < scale <= 1:
        raise ValueError("패치 학습 배율은 0보다 크고 1 이하여야 합니다")
    # scale: 추론 전에 판정 영역을 줄이는 배율 (학습 패치를 자르기 전에 줄인 것과 같다). 1 = 원본 해상도.
    # interpolation: 그때 쓰는 보간. 이 키가 없는 규칙(9.33 첫 빌드)은 INTER_LINEAR_EXACT로 학습됐다.
    contract = {"tile": tile, "overlap": tile // 4, "blend": "center_weighted_softmax", "scale": scale,
                "interpolation": PATCH_SCALE_INTERPOLATION}
    # region: 학습 영상의 (가로, 세로). C++ 배포는 이 크기의 판정 영역을 한 번에 넣는 고정 입력으로 내보낸다.
    if region:
        width, height = (int(v) for v in region)
        if width < 1 or height < 1:
            raise ValueError("판정 영역 크기가 올바르지 않습니다")
        contract["region"] = [width, height]
    return contract


def make_checkpoint_metadata(task, num_classes, class_names, input_size,
                             in_channels, model_config=None, center_crop=None, tiling=None,
                             original_size_region=None):
    """기존 키를 유지하면서 모델 구조와 전처리 규칙을 함께 저장한다."""
    from dataset.center_crop import validate_center_crop
    center_crop = validate_center_crop(center_crop)
    if in_channels not in (1, 3):
        raise ValueError("입력 채널은 1 또는 3만 지원")
    size = ([int(input_size), int(input_size)]
            if isinstance(input_size, (int, float)) else list(input_size))
    if len(size) != 2 or any(int(v) <= 0 for v in size):
        raise ValueError("입력 크기는 양수 (H, W) 필요")
    size = [int(v) for v in size]
    architecture = {
        "backbone_channels": [32, 64, 128, 256, 512],
        "csp_depth": [1, 2, 3, 2],
        "dropout": 0.2,
    }
    architecture.update(model_config or {})
    if task == "detect":
        architecture.setdefault("detection_box_encoding", "grid_sigmoid_xywh")
    mean, std = ([0.449], [0.226]) if in_channels == 1 else (
        [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    result = {
        "schema_version": 1, "engine": "custom", "task": task,
        "architecture_name": "Custom CSP",
        "num_classes": int(num_classes), "class_names": list(class_names),
        "input_size": size[0] if size[0] == size[1] else size,
        "in_channels": int(in_channels), "model_config": architecture,
        "preprocessing": {
            "input_size": size, "in_channels": int(in_channels),
            "mean": mean, "std": std, "resize": "bilinear",
            "resize_implementation": "opencv_linear_exact_v1", "antialias": False,
            "interpolation": "INTER_LINEAR_EXACT",
            "layout": "NCHW",
            "color_order": "GRAY" if in_channels == 1 else "RGB",
            "value_scale": 255.0,
        },
    }
    if tiling:
        if task != "segment":
            raise ValueError("타일 추론은 분할 모델만 지원합니다")
        result["tiling"] = dict(tiling)
        result["preprocessing"]["tiling"] = dict(tiling)
    if task == "anomaly":
        result.update(anomaly_threshold=None,
                      score_definition="reconstruction_mse_mean",
                      threshold_comparator=">=")
    if center_crop is not None:
        result["center_crop"] = center_crop
        result["preprocessing"]["center_crop"] = center_crop
    record_original_size_training(result, original_size_region)
    return result
