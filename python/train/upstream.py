"""Training dispatch, validation metrics and progress events for native LibreYOLO models."""

from __future__ import annotations

from collections.abc import Callable
import json
import math
from pathlib import Path
import tempfile

from dataset.upstream_data import (
    _classification_images,
    prepare_classification_dataset,
    write_detection_dataset_yaml,
)
from models import upstream_models


_DETECTION_METRIC_NAMES = {
    "mAP_50": ("mAP_50", "metrics/mAP50", "metrics/mAP50(B)"),
    "mAP_50_95": ("mAP_50_95", "metrics/mAP50-95", "metrics/mAP50-95(B)"),
    "AR100": ("AR100", "metrics/AR100", "metrics/ar_100"),
}
_DETECTION_POINT_METRICS = (
    "precision", "recall", "detection_tp", "detection_fp", "detection_fn",
    "detection_support", "detection_confidence", "detection_iou",
)


def detection_validation_metrics(raw_metrics):
    """Map pinned LibreYOLO metrics without its deprecated P/R aliases."""
    metrics = {}
    for name, keys in _DETECTION_METRIC_NAMES.items():
        value = next((raw_metrics[key] for key in keys if key in raw_metrics), None)
        if value is not None and math.isfinite(value) and 0 <= value <= 1:
            metrics[name] = float(value)
    for name in _DETECTION_POINT_METRICS:
        value = raw_metrics.get(name)
        if value is not None and math.isfinite(value):
            metrics[name] = value
    return metrics


class _ProgressCallback:
    def __init__(self, emit: Callable[[dict], None]):
        self.emit = emit
        self.elapsed_seconds = 0.0
        self.detection_validation = None

    def on_detection_validation(self, result):
        self.detection_validation = result

    def on_missing_detection_best(self):
        self.emit({"event": "preprocessing_configured", "message":
                   "이전 Best 체크포인트를 찾지 못했습니다. 재개 후 검증 결과에서 Best를 다시 고릅니다."})

    def on_train_start(self, event) -> None:
        self.emit({"event": "training_started", "epoch": int(event.start_epoch),
                   "total_epochs": int(event.total_epochs), "family": str(event.model_family),
                   "size": event.model_size, "task": str(event.task),
                   "save_dir": str(event.save_dir)})

    def on_train_epoch_end(self, event) -> None:
        metrics = dict(getattr(event, "val_metrics", {}) or {})
        metric_name = getattr(event, "current_metric_name", None) or "metric"
        metric = getattr(event, "current_metric", None)
        if metric is not None:
            metrics[metric_name] = float(metric)
        # LibreYOLO reports validation values with names such as
        # ``metrics/val_loss``.  Do not substitute the training loss here:
        # that made the graph look complete while hiding a broken validator.
        val_loss = next((metrics[key] for key in
                         ("metrics/val_loss", "val_loss", "metrics/loss")
                         if key in metrics), None)
        if val_loss is None:
            raise RuntimeError("upstream validator가 val_loss를 보고하지 않았습니다")
        if metric is None:
            raise RuntimeError("upstream validator가 선택 검증 지표를 보고하지 않았습니다")
        is_detect = getattr(event, "task", None) == "detect"
        details = {}
        if is_detect:
            metric_name = next((name for name, aliases in _DETECTION_METRIC_NAMES.items()
                                if metric_name in aliases), metric_name)
            metrics = detection_validation_metrics(metrics)
            metrics[metric_name] = float(metric)
            validation = self.detection_validation
            if validation and validation["epoch"] == event.epoch:
                details["detection_per_class"] = validation["per_class"]
        epoch_seconds = float(event.epoch_seconds)
        self.elapsed_seconds += epoch_seconds
        metrics["epoch_time_sec"] = epoch_seconds
        metrics["elapsed_time_sec"] = self.elapsed_seconds
        self.emit({"event": "epoch_finished", "epoch": int(event.epoch),
                   "total_epochs": int(event.total_epochs),
                   "train_loss": float(event.train_loss),
                   "val_loss": float(val_loss),
                   "metric": float(metric),
                   "metric_name": metric_name, "metrics": metrics,
                   "epoch_time_sec": epoch_seconds, "elapsed_time_sec": self.elapsed_seconds,
                   "learning_rate": min((float(value) for value in event.lr.values()), default=0.0),
                   "is_best": bool(event.is_best),
                   "best_metric": float(event.best_metric) if event.best_metric is not None else None,
                   "best_epoch": int(event.best_epoch) if event.best_epoch is not None else None,
                   **details})

    def on_train_exception(self, event) -> None:
        self.emit({"event": "training_exception", "message": str(event.exception_message)})


def train_upstream_model(model_id: str, *, data_root: str | Path, class_names: list[str],
                         output_dir: str | Path, epochs: int, batch_size: int,
                         learning_rate: float, device: str, weights: str | None, pretrained: bool = False,
                         resume: bool, use_amp: bool, patience: int,
                         val_split: float = 0.2, seed: int = 0, center_crop=None,
                         augmentation=None, patch_training=False, patch_scale=1., patches_per_image=0,
                         small_object_coverage=False, original_size_training=False,
                         emit: Callable[[dict], None]) -> dict:
    """Run an upstream native trainer and return its documented result map."""
    spec = upstream_models.get_upstream_spec(model_id)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if resume and not weights:
        raise ValueError("학습 재개에는 같은 모델의 last.pt 또는 best.pt가 필요합니다")
    from dataset.native_patches import patch_contract
    from dataset.studio_augmentation import augmentation_contract
    augmentation = augmentation_contract(augmentation)
    if type(original_size_training) is not bool or original_size_training and patch_training:
        raise ValueError("원본 크기 학습과 패치 학습은 동시에 사용할 수 없습니다.")
    patches = patch_contract(spec.task, spec.input_size, patch_scale, batch_size) if patch_training else None
    if type(small_object_coverage) is not bool or (
        small_object_coverage and (spec.task != "detect" or not patches or not patches_per_image)
    ):
        raise ValueError("작은 객체 우선에는 탐지 패치 학습과 이미지당 패치 수 1 이상이 필요합니다")
    if center_crop is not None:
        from dataset.crop_dataset import prepare_crop_dataset
        data_root = prepare_crop_dataset(data_root, output.parent / "generated", spec.task,
                                         center_crop, num_classes=len(class_names))
    common = {"epochs": int(epochs), "batch": int(batch_size), "imgsz": spec.input_size,
                  "lr0": float(learning_rate), "device": device, "project": str(output.parent), "name": output.name,
                  "exist_ok": True, "amp": bool(use_amp), "patience": int(patience),
                  "callbacks": _ProgressCallback(emit), "val_loss": True, "eval_interval": 1, "seed": int(seed)}
    emit({"event": "preprocessing_configured", "policy": "native_patches_v1" if patches else ("libreyolo_full_frame_v1" if spec.task == "classify" else "studio_detector_v1"),
          "message": f"증강 적용: {augmentation} | " +
          (f"{spec.input_size}px 패치 / 배율 {patch_scale:g} / " +
           ("원본 한 장 단위 분류" if spec.task == "classify" else "검증 mAP는 패치 단위")
           if patches else "전체 입력 영역 사용")})
    if spec.task == "detect":
        from libreyolo.data.utils import IMG_FORMATS
        from train.native_detection_training import train_detector
        from dataset.spatial_data import validate_spatial_dataset
        validation = validate_spatial_dataset(data_root, "detect", len(class_names), extensions=IMG_FORMATS)["val"]
        with tempfile.TemporaryDirectory(prefix="studio-detect-", dir=output.parent) as temp:
            if patches:
                from dataset.detection_patch_dataset import prepare_detection_patches
                data_root = prepare_detection_patches(data_root, Path(temp) / "patches", patches,
                    num_classes=len(class_names), patches_per_image=patches_per_image, seed=seed,
                    small_object_coverage=small_object_coverage)
                validation = validate_spatial_dataset(data_root, "detect", len(class_names))["val"]
                if small_object_coverage:
                    coverage = json.loads((data_root / "patches.json").read_text(encoding="utf-8"))["small_object_coverage"]
                    emit({"event": "preprocessing_configured", "policy": "small_object_patch_coverage_v1",
                          "message": "완전히 포함된 작은 객체 (패치 수가 제한된 학습 이미지) "
                                     f"{coverage['randomly_covered']} → {coverage['selected_covered']} / {coverage['small_targets']}",
                          **coverage})
            unit = "패치" if patches else "이미지"
            emit({"event": "preprocessing_configured", "message":
                  f"탐지 검증 {validation['images']}개 {unit} · 정답 박스 {validation['objects']}개"})
            source = str(write_detection_dataset_yaml(data_root, class_names, output / "dataset.yaml"))
            if original_size_training:
                from dataset.loaders import native_image_size
                from dataset.spatial_data import image_files
                from dataset.upstream_original_size import detector_size, input_hw
                height, width = native_image_size(path for split in ("train", "val") for path in
                                                  image_files(Path(data_root) / "images" / split, extensions=IMG_FORMATS))
                common["imgsz"] = detector_size(spec.family, height, width)
                common["studio_original_size_region"] = (width, height)
                message = f"원본 크기 탐지 학습: {width}×{height} px"
                canvas_h, canvas_w = input_hw(common["imgsz"])
                if (height, width) != (canvas_h, canvas_w):
                    message += f" · 오른쪽·아래 여백 포함 입력 {canvas_w}×{canvas_h} px"
                emit({"event": "preprocessing_configured", "message": message})
            model = upstream_models.build_upstream_model(
                model_id, num_classes=len(class_names), device=device, weights=weights, pretrained=pretrained,
            )
            result = train_detector(model, data=source, resume=resume, center_crop=center_crop,
                                  augmentation=augmentation, patches=patches,
                                  small_object_coverage=small_object_coverage, train_patch_limit=patches_per_image,
                                  **common)
            if original_size_training:
                result["input_size"] = [height, width]
            return result
    with prepare_classification_dataset(
        data_root, class_names, output.parent, val_split=val_split, seed=seed,
    ) as (prepared_root, summary):
        emit({"event": "dataset_prepared", **summary})
        if original_size_training:
            from dataset.loaders import native_image_size
            height, width = native_image_size(path for split in ("train", "val") for name in class_names
                                              for path in _classification_images(prepared_root / split, name))
            # Native config takes a scalar; Studio supplies the exact transform to both loaders.
            common["studio_original_size_region"] = (width, height)
            emit({"event": "preprocessing_configured", "message": f"원본 크기 분류 학습: {width}×{height} px"})
        model = upstream_models.build_upstream_model(
            model_id, num_classes=len(class_names), device=device, weights=weights, pretrained=pretrained,
        )
        from train.libreyolo_training import train_classifier
        result = train_classifier(model, data=str(prepared_root), resume=resume,
                                center_crop=center_crop, augmentation=augmentation, patches=patches, **common)
        if original_size_training:
            result["input_size"] = [height, width]
        return result
