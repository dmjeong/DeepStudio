"""Model specifications, construction and checkpoint loading for native LibreYOLO adapters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dataset.upstream_data import prepare_classification_dataset, write_detection_dataset_yaml
    from train.upstream import detection_validation_metrics, train_upstream_model


@dataclass(frozen=True)
class UpstreamModelSpec:
    model_id: str
    family: str
    task: str
    size: str
    input_size: int
    pretrained_name: str


UPSTREAM_MODELS: dict[str, UpstreamModelSpec] = {
    "libreyolo_classify_mobilenetv4_small": UpstreamModelSpec(
        "libreyolo_classify_mobilenetv4_small", "mobilenetv4", "classify", "s", 224,
        "LibreMobileNetV4s-cls.pt"),
    "libreyolo_classify_mobilenetv4_medium": UpstreamModelSpec(
        "libreyolo_classify_mobilenetv4_medium", "mobilenetv4", "classify", "m", 224,
        "LibreMobileNetV4m-cls.pt"),
    "libreyolo_detect_dfine_nano": UpstreamModelSpec(
        "libreyolo_detect_dfine_nano", "dfine", "detect", "n", 640, "LibreDFINEn.pt"),
    "libreyolo_detect_9t": UpstreamModelSpec(
        "libreyolo_detect_9t", "yolo9", "detect", "t", 640, "LibreYOLO9t.pt"),
    "re_detr_v4_small": UpstreamModelSpec(
        "re_detr_v4_small", "rtdetrv4", "detect", "s", 640, "LibreRTDETRv4s.pt"),
    "re_detr_v4_medium": UpstreamModelSpec(
        "re_detr_v4_medium", "rtdetrv4", "detect", "m", 640, "LibreRTDETRv4m.pt"),
    "re_detr_v4_large": UpstreamModelSpec(
        "re_detr_v4_large", "rtdetrv4", "detect", "l", 640, "LibreRTDETRv4l.pt"),
}


def get_upstream_spec(model_id: str) -> UpstreamModelSpec:
    try:
        return UPSTREAM_MODELS[model_id]
    except KeyError as exc:
        raise ValueError(f"native upstream adapter is unavailable for {model_id}") from exc


def upstream_model_ids() -> frozenset[str]:
    return frozenset(UPSTREAM_MODELS)


def is_upstream_checkpoint(checkpoint: object) -> bool:
    """Return whether a trusted checkpoint uses one of the shipped APIs."""
    return (isinstance(checkpoint, dict) and
            checkpoint.get("model_family") in {"mobilenetv4", "yolo9", "rtdetrv4", "dfine"} and
            checkpoint.get("task") in {"classify", "detect"})


def load_upstream_checkpoint(path: str | Path, *, device: str):
    """Load an app-produced LibreYOLO checkpoint through its public factory."""
    try:
        from libreyolo import LibreYOLO
    except ImportError as exc:
        raise RuntimeError(
            "기본 제공 모델 런타임이 없습니다. 설치본을 다시 설치하거나 "
            "python -m pip install -r gui/requirements-upstream-models.txt 를 실행하세요."
        ) from exc
    model = LibreYOLO(str(path), device=device)
    family = str(getattr(model, "FAMILY", getattr(model, "family", ""))).lower()
    if family not in {"mobilenetv4", "yolo9", "rtdetrv4", "dfine"}:
        raise ValueError(f"Deep Vision Studio 기본 LibreYOLO 모델이 아닙니다: {family or 'unknown'}")
    if family == "mobilenetv4":
        from models.libreyolo_classification import configure_classifier
        configure_classifier(model)
    else:
        from models.native_detection import configure_detector
        configure_detector(model)
        # The factory can return an inner module still in training mode.
        # Detection inference must use the saved BatchNorm statistics and
        # the evaluation branch of the decoder before the first frame.
        model.model.eval()
    import torch
    from dataset.native_patches import validate_patches
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model.studio_patches = validate_patches(saved.get("studio_patches"), saved.get("task"))
    from dataset.upstream_original_size import checkpoint_region
    model.studio_original_size_region = checkpoint_region(saved)
    return model


def _api():
    """Import only when the selected model needs the optional native runtime."""
    try:
        from libreyolo import LibreMobileNetV4, LibreRTDETRv4, LibreYOLO9
    except ImportError as exc:
        raise RuntimeError(
            "기본 제공 모델 런타임이 없습니다. 설치본을 다시 설치하거나 "
            "python -m pip install -r gui/requirements-upstream-models.txt 를 실행하세요."
        ) from exc
    return LibreMobileNetV4, LibreYOLO9, LibreRTDETRv4


def build_upstream_model(model_id: str, *, num_classes: int, device: str,
                         weights: str | None = None, pretrained: bool = False):
    """Create the exact public upstream wrapper for training or export.

    ``weights=None`` means random initialization.  Passing a local path is a
    transfer/resume request; the caller owns validation that the path belongs
    to the same selected family.
    """
    spec = get_upstream_spec(model_id)
    if pretrained:
        if weights is not None:
            raise ValueError("기본 제공 사전학습 가중치와 로컬 가중치를 동시에 사용할 수 없습니다")
        from models.builtin_assets import builtin_asset_path
        weights = str(builtin_asset_path(model_id))
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    LibreMobileNetV4, LibreYOLO9, LibreRTDETRv4 = _api()
    def construct(cls, **kwargs):
        if weights is None and hasattr(cls, "_from_scratch"):
            model = cls._from_scratch(size=spec.size, nb_classes=num_classes, device=device, **kwargs)
        else:
            model = cls(model_path=weights, size=spec.size, nb_classes=num_classes, device=device, **kwargs)
        if spec.task == "detect":
            from models.native_detection import configure_detector
            model = configure_detector(model)
        return model
    if spec.family == "mobilenetv4":
        from models.libreyolo_classification import configure_classifier
        return configure_classifier(construct(LibreMobileNetV4))
    if spec.family == "yolo9":
        return construct(LibreYOLO9, task="detect")
    if spec.family == "dfine":
        from libreyolo import LibreDFINE
        return construct(LibreDFINE, task="detect")
    if spec.family == "rtdetrv4":
        return construct(LibreRTDETRv4, task="detect")
    raise AssertionError(f"unhandled upstream family: {spec.family}")


# Older integrations import these APIs through the flat upstream_models module,
# which aliases this module. Loading a model should not initialize a trainer.
__all__ = (
    "UPSTREAM_MODELS", "UpstreamModelSpec", "build_upstream_model", "get_upstream_spec",
    "is_upstream_checkpoint", "load_upstream_checkpoint", "upstream_model_ids",
    "write_detection_dataset_yaml", "prepare_classification_dataset",
    "detection_validation_metrics", "train_upstream_model",
)


def __getattr__(name):
    if name in {"prepare_classification_dataset", "write_detection_dataset_yaml",
                "_classification_images", "_link_classification_images", "_CLASSIFICATION_IMAGE_EXTENSIONS"}:
        from dataset import upstream_data
        return getattr(upstream_data, name)
    if name in {"train_upstream_model", "detection_validation_metrics",
                "_ProgressCallback", "_DETECTION_METRIC_NAMES"}:
        from train import upstream
        return getattr(upstream, name)
    raise AttributeError(name)
