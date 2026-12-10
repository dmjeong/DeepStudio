"""Windows-native SAM2 prompt-mask fine-tuning.

Deep Vision Studio's segmentation editor stores semantic class-index masks.
SAM2 is an interactive object-mask model, so this worker deterministically
turns every non-background semantic region into a binary target and supplies a
positive point from that region.  It fine-tunes SAM2's prompt encoder and mask
decoder while the Hiera image encoder stays frozen.  The generated checkpoint
contains the compatible Hiera ID and changed-module state, which the ONNX
exporter loads on top of the bundled official checkpoint.
"""

from __future__ import annotations

import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from dataset.loaders import create_segmentation_loaders
from models.sam2_assets import load_sam2_checkpoint


def _prompt_targets(masks: torch.Tensor, *, class_offset: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return binary masks, SAM pixel coordinates, and valid-batch indices.

    Pixels ``0`` and ``255`` are background and ignore respectively.
    Background-only images receive an empty target and a negative point.
    Ignore pixels remain 255 in the binary target, never negative supervision.  An image
    can contain several semantic classes; the deterministic offset rotates the
    selected class each epoch while preserving SAM2's one-object contract.
    """
    targets, points, valid = [], [], []
    for index, mask in enumerate(masks):
        classes = torch.unique(mask[(mask > 0) & (mask != 255)])
        valid_pixels = mask != 255
        if not valid_pixels.any():
            continue  # Ignore-only samples have no supervised pixels.
        foreground = (mask == classes[(class_offset + index) % len(classes)]
                      if len(classes) else torch.zeros_like(mask, dtype=torch.bool))
        target = foreground.to(torch.long).masked_fill(~valid_pixels, 255)
        coordinates = torch.nonzero(foreground if len(classes) else valid_pixels, as_tuple=False)
        # ``coordinates`` is y,x.  The middle foreground pixel is guaranteed
        # positive and avoids a centroid falling into a hollow object.
        y, x = coordinates[len(coordinates) // 2]
        targets.append(target)
        points.append(torch.stack((x, y)).to(dtype=torch.float32))
        valid.append(index)
    if not valid:
        empty = masks.new_empty((0, *masks.shape[-2:]), dtype=torch.long)
        return empty, masks.new_empty((0, 1, 2), dtype=torch.float32), masks.new_empty((0,), dtype=torch.long)
    return (torch.stack(targets), torch.stack(points).unsqueeze(1),
            torch.tensor(valid, dtype=torch.long, device=masks.device))


def _sam2_logits(model, images: torch.Tensor, point_coords: torch.Tensor, point_labels=None) -> torch.Tensor:
    """Run the official image path used by the paired ONNX exporter."""
    from models.sam2_native import image_embeddings
    image_embed, first, second = image_embeddings(model, images)
    if point_labels is None:
        point_labels = torch.ones(point_coords.shape[:2], device=images.device, dtype=torch.int32)
    sparse, dense = model.sam_prompt_encoder(
        points=(point_coords, point_labels), boxes=None, masks=None)
    logits, _, _, _ = model.sam_mask_decoder(
        image_embeddings=image_embed,
        image_pe=model.sam_prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
        repeat_image=False,
        high_res_features=[first, second],
    )
    return logits[:, 0]


def _loss_and_scores(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    # Pixel-centre sampling: "nearest" picks each block's top-left source pixel and
    # shifts the target ~0.38 low-res px right/down of the image the logits see.
    resized = F.interpolate(targets.unsqueeze(1).float(), size=logits.shape[-2:], mode="nearest-exact")[:, 0]
    valid = resized != 255
    if not valid.any():
        raise ValueError("SAM2 정답 마스크에 평가할 픽셀이 없습니다.")
    binary_targets = (resized > 0.5).to(dtype=logits.dtype)
    pixel_bce = F.binary_cross_entropy_with_logits(logits, binary_targets, reduction="none")
    bce = (pixel_bce * valid).sum() / valid.sum().clamp(min=1)
    probabilities = logits.sigmoid()
    probabilities = probabilities * valid
    binary_targets = binary_targets * valid
    intersection = (probabilities * binary_targets).sum(dim=(1, 2))
    denominator = probabilities.sum(dim=(1, 2)) + binary_targets.sum(dim=(1, 2))
    dice_loss = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()
    prediction = (probabilities >= 0.5) & valid
    truth = binary_targets >= 0.5
    discrete_intersection = (prediction & truth).sum(dim=(1, 2)).float()
    union = (prediction | truth).sum(dim=(1, 2)).float()
    dice = ((2.0 * discrete_intersection + 1.0) /
            (prediction.sum(dim=(1, 2)).float() + truth.sum(dim=(1, 2)).float() + 1.0)).mean()
    iou = ((discrete_intersection + 1.0) / (union + 1.0)).mean()
    return bce + dice_loss, float(dice.detach().cpu()), float(iou.detach().cpu())


def _validate_prompt_masks(loader, split: str, class_names: list[str] | None = None) -> dict:
    """Reject empty/misindexed SAM masks before loading the multi-GB model."""
    import numpy as np
    from dataset.spatial_data import load_semantic_mask

    pairs = getattr(getattr(loader, "dataset", None), "pairs", None)
    if not pairs:
        raise ValueError(f"SAM2 {split} 데이터에 이미지가 없습니다.")
    seen_foreground = set()
    annotated = background = excluded = automatic = 0
    for image_path, mask_path in pairs:
        values, _ = load_semantic_mask(image_path, mask_path,
                                       len(class_names) if class_names else None)
        valid = values[values != 255]
        automatic += mask_path is None
        if not valid.size:
            excluded += 1
            continue
        foreground = np.unique(valid[valid > 0])
        if foreground.size:
            annotated += 1
            seen_foreground.update(int(value) for value in foreground)
        else:
            background += 1
    if annotated + background == 0:
        raise ValueError(f"SAM2 {split} 마스크에 학습·평가할 픽셀이 없습니다. 모두 학습 제외(255)입니다.")
    return {"images": len(pairs), "annotated_images": annotated,
            "background_images": background, "automatic_background_images": automatic,
            "excluded_images": excluded, "foreground_class_ids": sorted(seen_foreground)}


def _checkpoint_payload(model, optimizer, *, model_id: str, epoch: int, best_dice: float,
                        history: list[dict], source_checkpoint: str | None,
                        class_names: list[str] | None = None) -> dict:
    return {
        "format_version": 1,
        "type": "sam2_finetune",
        "backend": "sam2",
        "task": "segment",
        "model_id": model_id,
        "class_names": list(class_names or []),
        "training_contract": "semantic-mask-positive-negative-point-v2",
        "unlabeled_policy": "background",
        "frozen_modules": ["image_encoder"],
        "epoch": epoch,
        "best_metric": best_dice,
        "metric_name": "prompt_dice",
        "metrics_history": history,
        "source_checkpoint": source_checkpoint or "bundled_official_sam2.1",
        "base_checkpoint": getattr(model, "dvs_base_checkpoint", None),
        # Keep only the modules this worker changes.  The immutable Hiera image
        # encoder remains the verified bundled asset, so a fine-tune result does
        # not duplicate hundreds of MB of pretrained parameters.
        "model_state_dict": {
            name: value.detach().cpu() for name, value in model.state_dict().items()
            if name.startswith(("sam_prompt_encoder.", "sam_mask_decoder."))
        },
        "optimizer_state_dict": optimizer.state_dict(),
    }


def _save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def train_sam2(model_id: str, data_root: str | Path, *, output_dir: str | Path,
               epochs: int, batch_size: int, learning_rate: float, weight_decay: float,
               device: str, use_amp: bool, input_size: int = 1024,
               class_names: list[str] | None = None,
               initial_checkpoint: str | Path | None = None, original_size_training: bool = False,
               horizontal_flip: float = 0.5, rotation: float = 0.0,
               color_jitter: float = 0.0, emit: Callable[[dict], None] | None = None,
               should_stop: Callable[[], bool] | None = None) -> dict:
    """Fine-tune one shipped SAM2.1 Hiera variant and return run artifacts."""
    if not original_size_training and int(input_size) != 1024:
        # SAM2.1 Hiera checkpoints and the official ONNX ABI use a fixed 1024
        # image side.  Do not silently resize to a different model contract.
        raise ValueError("SAM2 학습 입력 크기는 1024여야 합니다.")
    if epochs < 1 or batch_size < 1:
        raise ValueError("SAM2 epochs와 batch_size는 1 이상이어야 합니다.")
    if class_names is not None and len(class_names) < 2:
        raise ValueError(
            "SAM2 분할에는 클래스 ID 0의 배경과 ID 1 이상의 전경 클래스가 모두 필요합니다. "
            "클래스 목록 첫 항목을 배경으로 두고 전경 클래스를 하나 이상 추가하세요."
        )
    emit = emit or (lambda _event: None)
    should_stop = should_stop or (lambda: False)
    torch_device = torch.device(device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    options = {"original_size": True} if original_size_training else {}
    train_loader, val_loader = create_segmentation_loaders(
        str(data_root), input_size=(1024, 1024), batch_size=batch_size, in_channels=3,
        flip_prob=horizontal_flip, rotation=rotation, color_jitter=color_jitter,
        num_classes=len(class_names) if class_names else None, pin_memory=torch_device.type == "cuda", **options)
    native_region = tuple(reversed(train_loader.dataset.original_size)) if original_size_training else None
    train_data = _validate_prompt_masks(train_loader, "train", class_names)
    val_data = _validate_prompt_masks(val_loader, "val", class_names)
    from dataset.loaders import unlabeled_message
    emit({"event": "dataset_validated", "train": train_data, "val": val_data,
          "unlabeled": unlabeled_message(train_loader, val_loader)})

    # Check the data contract before allocating/downloading SAM2 weights. This
    # makes the common missing-mask/background-only error immediate and clear.
    model = load_sam2_checkpoint(model_id, checkpoint_path=initial_checkpoint, device=str(torch_device))
    if native_region:
        from models.sam2_native import configure_native_region
        configure_native_region(model, native_region)
    elif getattr(model, "dvs_original_size_region", None):
        from models.sam2_native import configure_native_region
        configure_native_region(model, (1024, 1024))
        del model.dvs_original_size_region
    # Train, validation and export must all use the trained single-mask token.
    model.dvs_multimask_output = False
    model.sam_mask_decoder.dynamic_multimask_via_stability = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in (model.sam_prompt_encoder, model.sam_mask_decoder):
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    model.train()
    model.image_encoder.eval()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate, weight_decay=weight_decay)
    amp_enabled = bool(use_amp and torch_device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    best_dice, best_epoch, history = -1.0, 0, []
    best_path, last_path = output / "best.pt", output / "last.pt"
    started = time.perf_counter()
    emit({"event": "training_started", "family": "SAM2.1", "size": model_id,
          "epoch": 1, "total_epochs": epochs, "input_size": list(reversed(native_region)) if native_region else 1024,
          "frozen_modules": ["image_encoder"]})

    for epoch in range(1, epochs + 1):
        if should_stop():
            break
        epoch_started = time.perf_counter()
        model.train()
        model.image_encoder.eval()
        train_loss, train_dice, train_count = 0.0, 0.0, 0
        for images, masks in train_loader:
            if should_stop():
                break
            targets, coords, indices = _prompt_targets(masks, class_offset=epoch - 1)
            if not len(indices):
                continue
            images = images.index_select(0, indices).to(torch_device, non_blocking=True)
            targets, coords = targets.to(torch_device), coords.to(torch_device)
            optimizer.zero_grad(set_to_none=True)
            with (torch.autocast(device_type="cuda", enabled=True) if amp_enabled else nullcontext()):
                logits = _sam2_logits(model, images, coords,
                                     ((targets == 1).flatten(1).any(1)).to(torch.int32).unsqueeze(1))
                loss, dice, _ = _loss_and_scores(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.detach().cpu()) * len(indices)
            train_dice += dice * len(indices)
            train_count += len(indices)
        if not train_count:
            raise RuntimeError("SAM2 학습 배치에 유효한 픽셀이 없습니다. 255는 학습 제외 픽셀입니다.")

        model.eval()
        val_loss, val_dice, val_iou, val_count = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for images, masks in val_loader:
                targets, coords, indices = _prompt_targets(masks)
                if not len(indices):
                    continue
                images = images.index_select(0, indices).to(torch_device, non_blocking=True)
                targets, coords = targets.to(torch_device), coords.to(torch_device)
                logits = _sam2_logits(model, images, coords,
                                     ((targets == 1).flatten(1).any(1)).to(torch.int32).unsqueeze(1))
                loss, dice, iou = _loss_and_scores(logits, targets)
                val_loss += float(loss.detach().cpu()) * len(indices)
                val_dice += dice * len(indices)
                val_iou += iou * len(indices)
                val_count += len(indices)
        if not val_count:
            raise RuntimeError("SAM2 검증 배치에 유효한 픽셀이 없습니다. images/val과 masks/val을 확인하세요.")
        event = {
            "event": "epoch_finished", "epoch": epoch, "total_epochs": epochs,
            "train_images": train_count, "val_images": val_count,
            "train_loss": train_loss / train_count, "val_loss": val_loss / val_count,
            "metric_name": "prompt_dice", "metric": val_dice / val_count,
            "metrics": {"prompt_dice": val_dice / val_count, "prompt_iou": val_iou / val_count},
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_time_sec": time.perf_counter() - epoch_started,
            "elapsed_time_sec": time.perf_counter() - started,
        }
        event["is_best"] = event["metric"] > best_dice
        if event["is_best"]:
            best_dice, best_epoch = event["metric"], epoch
        event["best_epoch"] = best_epoch
        history.append(event)
        payload = _checkpoint_payload(model, optimizer, model_id=model_id, epoch=epoch,
                                      best_dice=best_dice, history=history,
                                      source_checkpoint=str(initial_checkpoint) if initial_checkpoint else None,
                                      class_names=class_names)
        if original_size_training:
            payload["original_size_region"] = list(native_region)
        _save_checkpoint(last_path, payload)
        if event["is_best"]:
            _save_checkpoint(best_path, payload)
        emit(event)
    return {
        "input_size": list(reversed(native_region)) if native_region else 1024,
        "original_size_region": list(native_region) if native_region else None,
        "best_checkpoint": str(best_path) if best_path.is_file() else None,
        "last_checkpoint": str(last_path) if last_path.is_file() else None,
        "best_metric": best_dice if best_dice >= 0 else None,
        "best_epoch": best_epoch,
        "history": history,
        "cancelled": should_stop(),
    }
