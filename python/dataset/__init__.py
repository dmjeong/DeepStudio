"""Image datasets and preprocessing. Legacy loader names are resolved on demand."""

__all__ = (
    "IMAGENET_MEAN_1CH",
    "IMAGENET_STD_1CH",
    "IMAGENET_MEAN_3CH",
    "IMAGENET_STD_3CH",
    "PATCH_SCALE_INTERPOLATION",
    "get_normalize_params",
    "get_classification_transforms",
    "ClassificationDataset",
    "resize_label_mask",
    "SegmentationDataset",
    "native_image_size",
    "OriginalSizeSegmentationDataset",
    "common_image_size",
    "scaled_size",
    "scale_image",
    "patch_origins",
    "PatchSegmentationDataset",
    "AnomalyDataset",
    "DetectionDataset",
    "create_classification_loaders",
    "unlabeled_message",
    "create_segmentation_loaders",
    "create_anomaly_loaders",
    "create_detection_loaders",
    "SCALE_INTERPOLATIONS",
)


def __getattr__(name):
    if name in __all__ or name == "_TransformOverrideSubset":
        from . import loaders

        return getattr(loaders, name)
    raise AttributeError(name)
