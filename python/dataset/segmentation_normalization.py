"""Built-in segmentation input statistics, shared by training and checkpoint reload."""

import math

import numpy as np

from dataset.opencv_preprocess import read_image


def train_image_statistics(dataset, *, should_stop=lambda: False):
    """Count each original train ROI pixel once, before patching, resampling or augmentation."""
    if not dataset.is_train or dataset.in_channels not in (1, 3):
        raise ValueError("정규화 통계에는 학습용 흑백 또는 RGB 원본이 필요합니다.")
    channels = dataset.in_channels
    # These are uint8, so histograms are exact, bounded and independent of file order.
    # Work in strips to bound bincount's temporary intp allocation on large originals.
    counts = np.zeros((channels, 256), dtype=np.int64)
    for path, _ in dataset.pairs:
        if should_stop is not None and should_stop():
            raise InterruptedError("학습 이미지 정규화 통계 계산을 중지했습니다.")
        pixels = read_image(path, channels).reshape(-1, channels)
        for start in range(0, len(pixels), 262144):
            strip = pixels[start:start + 262144]
            for channel in range(channels):
                counts[channel] += np.bincount(strip[:, channel], minlength=256)
        del pixels
    total = int(counts[0].sum())
    if not total:
        raise ValueError("정규화 통계를 계산할 학습 픽셀이 없습니다.")
    values = np.arange(256, dtype=np.float64)
    mean = (counts @ values) / total
    variance = (counts * (values - mean[:, None]) ** 2).sum(axis=1) / total
    # A constant channel centers to zero. Unit scale avoids amplifying unseen noise.
    std = np.where(variance > 0, np.sqrt(variance) / 255, 1.0)
    return (mean / 255).tolist(), std.tolist()


def checkpoint_normalization(checkpoint, channels):
    """Older built-ins used the fixed ImageNet/project grayscale preprocessing."""
    from dataset.loaders import get_normalize_params

    prep = checkpoint.get("preprocessing") or {}
    config = checkpoint.get("training_config") or {}
    mode = prep.get("normalization_mode", config.get("normalization_mode", "imagenet"))
    if mode not in ("imagenet", "train") or config.get("normalization_mode", mode) != mode:
        raise ValueError("체크포인트의 입력 정규화 설정이 올바르지 않습니다.")
    default_mean, default_std = get_normalize_params(channels) if mode == "imagenet" else (None, None)
    mean = prep.get("normalize_mean", prep.get("mean", default_mean))
    std = prep.get("normalize_std", prep.get("std", default_std))
    if (not isinstance(mean, (list, tuple)) or not isinstance(std, (list, tuple))
            or len(mean) != channels or len(std) != channels
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in [*mean, *std])
            or min(std) <= 0):
        raise ValueError("체크포인트에 채널별 정규화 평균과 양수 표준편차가 필요합니다.")
    if mode == "train" and (config.get("normalization_mean", mean) != mean
                            or config.get("normalization_std", std) != std):
        raise ValueError("체크포인트의 학습 통계와 배포 정규화 값이 다릅니다.")
    return mode, list(mean), list(std)
