"""Validate built-in patch segmentation on original, once-counted ROI pixels.

Use the deployed window planner and blend weights. Keep just one row of
overlapping windows on the CPU, even when the source image has many rows.
"""
from __future__ import annotations

from itertools import groupby
from math import ceil

import numpy as np
import torch
from torch.nn import functional as F

from dataset.opencv_preprocess import read_image
from dataset.spatial_data import load_semantic_mask
from runtime.dense_deployment import PreparedWindows, origins, region_pixels
from train.checkpoint import padded_region_size, tiling_contract
from train.segmentation_loss import IGNORE_INDEX, SegmentationLoss


def validation_metadata(model, *, force_tiles=False):
    tiles = force_tiles or getattr(model, "global_attention", False)
    return {"validation_basis": "stitched_original_v1" if tiles else "whole_original_v1",
            "validation_loss_basis": "stitched_mean_per_image_v1" if tiles else "whole_mean_per_image_v1",
            "validation_inference": "tiles" if tiles else "whole_preferred"}


def check_resume_basis(checkpoint, current):
    """Never compare a historical tile-level Best against a stitched score."""
    saved = checkpoint.get("training_config") or {}
    old = (saved.get("patch_training") or {}).get("tiling") or checkpoint.get("tiling")
    new = (current.get("patch_training") or {}).get("tiling")
    if not (old or new):
        return
    keys = ("tile", "scale", "overlap", "interpolation", "blend")
    if (not old or not new or any(old.get(k) != new.get(k) for k in keys)
            or saved.get("validation_basis") != current.get("validation_basis")
            or saved.get("validation_loss_basis") != current.get("validation_loss_basis")):
        raise ValueError("패치 검증 기준이 달라 이전 Best와 비교할 수 없습니다. "
                         "같은 설정으로 재개하거나 로컬 가중치로 새 학습을 시작하세요.")


def _batch_size(loader):
    return min(4, loader.batch_size or 1)


def batch_count(loader):
    dataset = loader.dataset
    tile = dataset.patch_size
    stride = tile - tile // 4
    return sum(len(origins(h, tile, stride)) * ceil(len(origins(w, tile, stride)) / _batch_size(loader))
               for w, h in dataset._sizes)


def _strips(model, config, pixels, batch_size, device, check_stop, on_batch):
    """Yield only rows which no subsequent window can change."""
    windows = PreparedWindows(config, pixels)
    channels = config["num_classes"]
    height, width = pixels.shape[1:]
    tile = windows.shape[0]
    # Final plane is accumulated weight. Origin spacing can be shorter at the end.
    sums = np.zeros((channels + 1, tile, windows.pixels.shape[2]), np.float32)
    for y, indices in groupby(range(len(windows)), key=lambda i: windows.positions[i][0]):
        indices = list(indices)
        for start in range(0, len(indices), batch_size):
            check_stop()
            group = [windows[i] for i in indices[start:start + batch_size]]
            inputs = torch.from_numpy(np.concatenate([item[2] for item in group]))
            logits = model(inputs.to(device))
            if logits.shape != (len(group), channels, tile, tile):
                raise ValueError("분할 검증 출력이 클래스 수 또는 패치 크기와 다릅니다.")
            probabilities = logits.float().softmax(1).cpu().numpy()
            del logits
            if not np.isfinite(probabilities).all():
                raise ValueError("분할 패치 검증 확률에 유한하지 않은 값이 있습니다.")
            for (_, x, _, weight), probability in zip(group, probabilities):
                sums[:-1, :, x:x + tile] += probability * weight
                sums[-1, :, x:x + tile] += weight
            on_batch()
        after = indices[-1] + 1
        end = windows.positions[after][0] if after < len(windows) else height
        advance = end - y
        ready = sums[:-1, :advance, :width]
        ready /= sums[-1, :advance, :width]
        yield y, end, ready
        if end < height:
            sums[:, :tile - advance] = sums[:, advance:].copy()
            sums[:, tile - advance:] = 0


def _whole(model, pixels, classes, device):
    # Match the dense ONNX whole_image contract, including normalized right/bottom padding.
    _, height, width = pixels.shape
    h, w = padded_region_size((width, height))
    inputs = torch.from_numpy(pixels).unsqueeze(0)
    if (height, width) != (h, w):
        inputs = F.pad(inputs, (0, w - width, 0, h - height))
    logits = model(inputs.to(device))
    if logits.shape != (1, classes, h, w):
        raise ValueError("분할 전체 검증 출력이 클래스 수 또는 판정 영역 크기와 다릅니다.")
    probabilities = logits[0, :, :height, :width].float().softmax(0).cpu().numpy()
    if not np.isfinite(probabilities).all():
        raise ValueError("분할 전체 검증 결과에 유한하지 않은 값이 있습니다.")
    return [(0, height, probabilities)]


def _score_image(strips, shape, mask, criterion, confusion, check_stop):
    """Reduce CE (+ soft Dice) per image without a full-resolution one-hot tensor.

    Nearest lookup is exactly the desktop label-map lookup. Gathering probabilities
    at those same indices before argmax also gives a loss against original labels.
    """
    from core.segment_defects import _nearest_index

    height, width = mask.shape
    rows, cols = _nearest_index(height, shape[0]), _nearest_index(width, shape[1])
    channels = len(confusion)
    counts = np.zeros(channels, np.int64)
    mass = np.zeros(channels, np.float64)
    hits = np.zeros_like(mass)
    weight = None if criterion.weight is None else criterion.weight.detach().float().cpu()
    dice = getattr(criterion, "loss", "ce") == "ce_dice" and channels > 1
    ce_sum = 0.
    chunk = max(1, (1 << 20) // (width * channels))
    for top, bottom, strip in strips:
        first, last = rows.searchsorted([top, bottom])
        for start in range(first, last, chunk):
            check_stop()
            labels = mask[start:min(last, start + chunk)]
            yi, xi = np.nonzero(labels != IGNORE_INDEX)
            if not len(yi):
                continue
            truth = labels[yi, xi].astype(np.int64)
            probabilities = strip[:, rows[start + yi] - top, cols[xi]].T
            predicted = probabilities.argmax(1)
            confusion += np.bincount(truth * channels + predicted, minlength=channels**2).reshape(confusion.shape)
            counts += np.bincount(truth, minlength=channels)
            if dice:
                mass += probabilities.sum(0, dtype=np.float64)
                hits += np.bincount(truth, weights=probabilities[np.arange(len(truth)), truth], minlength=channels)
            # The blend is a distribution, not logits. Log first to avoid a second softmax on probabilities.
            log_probs = torch.from_numpy(probabilities).clamp_min_(torch.finfo(torch.float32).tiny).log_()
            ce_sum += F.cross_entropy(log_probs, torch.from_numpy(truth), weight=weight,
                                      label_smoothing=criterion.label_smoothing, reduction="sum").item()
    if not counts.any():
        return None
    loss = ce_sum / (counts.sum() if weight is None else counts @ weight.numpy())
    if dice:
        loss += 1. - ((2 * hits[1:] + 1.) / (mass[1:] + counts[1:] + 1.)).mean()
    return float(loss)


@torch.inference_mode()
def validate_patches(model, loader, criterion, device, check_stop, progress):
    if not isinstance(criterion, (SegmentationLoss, torch.nn.CrossEntropyLoss)):
        raise ValueError("패치 검증은 CE 또는 CE+Dice 손실을 지원합니다.")
    dataset = loader.dataset
    tile = dataset.patch_size
    contract = tiling_contract(tile, dataset.scale)
    contract["interpolation"] = dataset.interpolation
    classes = int(dataset.num_classes)
    config = dict(task="segment", input_height=tile, input_width=tile, num_classes=classes,
                  input_channels=dataset.in_channels, normalize_mean=dataset.mean, normalize_std=dataset.std,
                  preprocessing={"tiling": contract})
    confusion = np.zeros((classes, classes), np.int64)
    total_loss, images, batches = 0., 0, 0
    tiles = getattr(model, "global_attention", False) or getattr(dataset, "validation_force_tiles", False)

    def on_batch():
        nonlocal batches
        batches += 1
        if progress is not None:
            progress(batches)

    # The worker already materialized any requested center crop. Never crop twice.
    for image_path, mask_path in dataset.pairs:
        check_stop()
        mask, _ = load_semantic_mask(image_path, mask_path, classes)
        image = read_image(image_path, dataset.in_channels)
        pixels = region_pixels(config, image[:, :, ::-1] if image.ndim == 3 else image)
        del image
        if tiles:
            strips = _strips(model, config, pixels, _batch_size(loader), device, check_stop, on_batch)
        else:
            strips = _whole(model, pixels, classes, device)
            on_batch()
        loss = _score_image(strips, pixels.shape[1:], mask, criterion, confusion, check_stop)
        del strips, pixels, mask
        if loss is not None:
            total_loss += loss
            images += 1
    if not images:
        raise ValueError("segmentation validation contains no labeled pixels")
    return total_loss / images, torch.from_numpy(confusion).double()
