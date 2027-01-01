"""Train built-in adapters and write deployable checkpoints.

This is deliberately a small, dependency-stable worker entry point.  It uses
the repository's existing image/mask loaders and emits the same metadata that
``export_onnx.py`` consumes, so a trained adapter never needs a second model
definition during export.
"""

from __future__ import annotations

# Accept direct invocation from a checkout as well as python -m.
if __name__ == "__main__" and not __package__:
    from pathlib import Path as _Path
    import sys as _sys

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Iterable

import torch
from torch import nn

from models.builtin_models import (CLASS_HEAD_PREFIX, HEAD_PREFIXES, build_builtin_model, get_builtin_spec,
                            make_builtin_checkpoint, checkpoint_c2psa, UNET_C2PSA_IDS)
from dataset.loaders import PatchSegmentationDataset, create_classification_loaders, create_segmentation_loaders


def _default_num_workers(device_type: str, original_size: bool) -> int:
    # Windows workers collate each prefetched batch in a committed file mapping.
    # Train and validation retain separate pools between epochs.
    if device_type != "cuda" or (original_size and sys.platform == "win32"):
        return 0
    return max(2, min((os.cpu_count() or 1) // 2, 8))


def _legacy_class_names(count: int) -> list[str]:
    """Placeholder names written by segmentation training before class names were passed."""
    return [str(index) for index in range(count)]


class _Stopped(Exception):
    """학습 중지 요청. 배치 사이에서 확인한다 (이전에는 에폭이 시작할 때만 봐서, 긴 에폭 중에는 중지가 먹지 않았다)."""


class _BatchProgress:
    """에폭 안의 진행을 로그로 남긴다 (데스크톱 요청만). 에폭이 끝날 때만 기록하면, 느린 학습과 멈춘 학습을 구분할 수 없다.

        첫 배치 완료 0.84초 (cuda)                       ← 이 줄이 안 나오면 데이터 로더·모델 준비에서 멈춘 것
        에폭 3 학습 120/688 · 배치당 0.08초 · 남은 시간 약 1분   ← 30초마다
    """

    INTERVAL = 30.0

    def __init__(self, log, label, total, device, clock=None):
        import time
        self.log, self.label, self.total, self.device = log, label, total, device
        self.clock = clock or time.perf_counter
        self.started = self.last = self.clock()

    def __call__(self, done):
        now = self.clock()
        per_batch = (now - self.started) / max(done, 1)
        if done == 1:
            self.log(f"  {self.label}: 첫 배치 완료 {now - self.started:.2f}초 ({self.device})")
            self.last = now
        elif now - self.last >= self.INTERVAL and done < self.total:
            left = per_batch * (self.total - done)
            remain = f"약 {left / 60:.0f}분" if left >= 60 else f"약 {left:.0f}초"
            self.log(f"  {self.label} {done}/{self.total} · 배치당 {per_batch:.2f}초 · 남은 시간 {remain}")
            self.last = now


def _optimizer_step(optimizer, loss, scaler):
    if scaler is None:
        loss.backward()
        optimizer.step()
    else:
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()


def _classification_epoch(model, loader, criterion, optimizer=None, device="cpu", metrics_out=None,
                          should_stop=None, progress=None, scaler=None, distiller=None, observer=None, observation_epoch=1):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    samples = 0
    confusion = None
    device_type = torch.device(device).type
    non_blocking = device_type == "cuda"
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for index, (images, labels) in enumerate(loader):
            if should_stop is not None and should_stop():
                raise _Stopped()
            images = images.to(device, non_blocking=non_blocking)
            labels = labels.to(device, non_blocking=non_blocking)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if observer is not None:
                    observer.begin(model, scaler.get_scale() if scaler is not None else 1.)
            with (torch.autocast(device_type, dtype=torch.float16) if scaler is not None else nullcontext()):
                logits = model(images)
                loss = criterion(logits, labels)
                if training and distiller is not None:
                    loss = distiller(images, logits, loss)
            if training:
                _optimizer_step(optimizer, loss, scaler)
                if observer is not None:
                    observer.capture(observation_epoch, index + 1)
            total_loss += float(loss.detach()) * labels.shape[0]
            correct += int(logits.argmax(dim=1).eq(labels).sum())
            if metrics_out is not None:
                classes = logits.shape[1]
                counts = torch.bincount((labels * classes + logits.argmax(1)).detach().cpu(),
                                        minlength=classes * classes).reshape(classes, classes)
                confusion = counts if confusion is None else confusion + counts
            samples += labels.shape[0]
            if progress is not None:
                progress(index + 1)
    if samples == 0:
        raise ValueError("classification loader contains no samples")
    if metrics_out is not None:
        counts = confusion.double()
        tp = counts.diag()
        support = counts.sum(1)
        evaluated = support > 0
        if not evaluated.any():
            raise ValueError("classification validation contains no labeled samples")
        precision = tp / counts.sum(0).clamp(min=1)
        recall = tp / support.clamp(min=1)
        f1 = 2 * tp / (counts.sum(0) + support).clamp(min=1)
        metrics_out.update(accuracy=correct / samples,
                           precision_macro=float(precision[evaluated].mean()),
                           recall_macro=float(recall[evaluated].mean()),
                           f1_macro=float(f1[evaluated].mean()), val_loss=total_loss / samples)
    return total_loss / samples, correct / samples


def _segmentation_epoch(model, loader, criterion, optimizer=None, device="cpu", metrics_out=None,
                        pixel_counts_out=None, class_report_out=None, should_stop=None, progress=None,
                        distiller=None, scaler=None, observer=None, observation_epoch=1):
    training = optimizer is not None
    model.train(training)
    if not training and isinstance(getattr(loader, "dataset", None), PatchSegmentationDataset):
        from train.patch_validation import validate_patches

        def check_stop():
            if should_stop is not None and should_stop():
                raise _Stopped()

        loss, confusion = validate_patches(model, loader, criterion, device, check_stop, progress)
        intersection = confusion.diag()
        predicted_area, gt_area = confusion.sum(0), confusion.sum(1)
        return _segmentation_scores(loss, intersection, gt_area + predicted_area - intersection,
                                    predicted_area, gt_area, metrics_out, pixel_counts_out, class_report_out)
    if training:
        # Freezing a pretrained backbone must also preserve its BN statistics.
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                affine = tuple(module.parameters(recurse=False))
                if affine and not any(p.requires_grad for p in affine):
                    module.eval()
    total_loss = 0.0
    samples = 0
    intersection = None
    union = None
    gt_area = None
    device_type = torch.device(device).type
    non_blocking = device_type == "cuda"
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for index, (images, masks, *patch_extents) in enumerate(loader):
            if should_stop is not None and should_stop():
                raise _Stopped()
            images = images.to(device, non_blocking=non_blocking)
            masks = masks.to(device, dtype=torch.long, non_blocking=non_blocking)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if observer is not None:
                    observer.begin(model, scaler.get_scale() if scaler is not None else 1.)
            with (torch.autocast(device_type, dtype=torch.float16) if scaler is not None else nullcontext()):
                if training and hasattr(model, "compute_training_loss"):
                    logits, loss = model.compute_training_loss(images, masks, criterion)
                elif training and hasattr(model, "forward_train"):
                    logits, auxiliary, boundary = model.forward_train(images)
                    loss = criterion(logits, masks)
                    config = model.training_loss_config
                    for aux_logits in auxiliary:
                        loss = loss + config["auxiliary_segmentation_weight"] * criterion(aux_logits, masks)
                    if boundary is not None:
                        from models.segmentation_models import boundary_loss
                        loss = loss + config["boundary_weight"] * boundary_loss(boundary, masks)
                else:
                    logits = model(images)
                    loss = criterion(logits, masks)
                if training and distiller is not None:
                    loss = distiller(images, logits, masks, loss, *patch_extents)
            if training:
                _optimizer_step(optimizer, loss, scaler)
                if observer is not None:
                    observer.capture(observation_epoch, index + 1)
            total_loss += float(loss.detach()) * images.shape[0]
            samples += images.shape[0]
            predicted = logits.argmax(dim=1)
            valid = masks != 255
            classes = logits.shape[1]
            if intersection is None:
                intersection = torch.zeros(classes, dtype=torch.float64)
                union = torch.zeros(classes, dtype=torch.float64)
                gt_area = torch.zeros(classes, dtype=torch.float64)
                predicted_area = torch.zeros(classes, dtype=torch.float64)
            for cls in range(classes):
                truth = valid & (masks == cls)
                guess = valid & (predicted == cls)
                intersection[cls] += (truth & guess).sum().item()
                union[cls] += (truth | guess).sum().item()
                gt_area[cls] += truth.sum().item()
                predicted_area[cls] += guess.sum().item()
            if progress is not None:
                progress(index + 1)
    if samples == 0 or intersection is None:
        raise ValueError("segmentation loader contains no samples")
    return _segmentation_scores(total_loss / samples, intersection, union, predicted_area, gt_area,
                                metrics_out, pixel_counts_out, class_report_out)


def _segmentation_scores(loss, intersection, union, predicted_area, gt_area,
                         metrics_out, pixel_counts_out, class_report_out):
    if class_report_out is not None:
        class_report_out.update(iou=(intersection / union.clamp(min=1)).tolist(),
                                predicted=predicted_area.tolist(), truth=gt_area.tolist())
    if pixel_counts_out is not None:  # 이 epoch에 본 클래스별 정답 픽셀 수 (255 제외)
        pixel_counts_out[:] = [int(value) for value in gt_area.tolist()]
    evaluated = gt_area > 0
    if not evaluated.any():
        raise ValueError("segmentation validation contains no labeled pixels")
    iou = intersection[evaluated] / union[evaluated].clamp(min=1)
    if metrics_out is not None:
        dice_denominator = union[evaluated] + intersection[evaluated]
        dice = 2 * intersection[evaluated] / dice_denominator.clamp(min=1)
        metrics_out.update(mIoU=float(iou.mean()), dice_score=float(dice.mean()), val_loss=loss)
    return loss, float(iou.mean())


RARE_PIXEL_FRACTION = 0.001


def _log_rare_class_hint(pixel_counts, class_names, log):
    """학습 크기 정답에서 0.1% 미만인 결함 클래스를 알린다 (추가 데이터 순회 없이 첫 epoch 집계 사용).

    합성 실험(4배 축소, 점 결함 0.02%)에서 CE + Dice만으로는 점 결함을 하나도 찾지 못했고,
    Sqrt 클래스 가중치를 더하면 검출률이 0.50이 되었다 (docs/RELEASE_9.33.md).
    """
    total = sum(pixel_counts)
    rare = [f"{class_names[i]} {count / total * 100:.3f}%" for i, count in enumerate(pixel_counts)
            if i > 0 and total and 0 < count < RARE_PIXEL_FRACTION * total]
    if rare:
        log("  희귀 결함 클래스(학습 픽셀 0.1% 미만): " + ", ".join(rare)
            + " — 결함을 놓치면 클래스 가중치 Sqrt를 사용해 보세요.")


def save_builtin_checkpoint(path: str | Path, model: nn.Module, *, model_id: str,
                            num_classes: int, input_size: int | Iterable[int],
                            in_channels: int, class_names: Iterable[str], epoch: int,
                            optimizer: torch.optim.Optimizer | None = None,
                            scheduler=None, metric: float | None = None,
                            training_config: dict | None = None,
                            metrics_history: list[dict] | None = None,
                            tiling: dict | None = None, center_crop: dict | None = None,
                            original_size_region: tuple[int, int] | None = None,
                            scaler=None) -> None:
    model.eval()
    state = make_builtin_checkpoint(model_id, model, num_classes=num_classes,
                                    input_size=input_size, in_channels=in_channels,
                                    class_names=class_names, tiling=tiling)
    if center_crop:
        # 학습 데이터를 중앙 크롭해 학습한 모델: 추론·내보내기도 같은 크롭을 먼저 한다 (checkpoint_center_crop이 읽는다).
        # 없으면 원본 전체를 추론해, 학습에서 본 적 없는 크롭 바깥이 불량으로 나온다.
        from dataset.center_crop import validate_center_crop
        state["center_crop"] = validate_center_crop(center_crop)
        state["preprocessing"]["center_crop"] = state["center_crop"]
    from train.checkpoint import record_original_size_training
    record_original_size_training(state, original_size_region)
    state["epoch"] = int(epoch)
    state["metric"] = None if metric is None else float(metric)
    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        state["scaler_state_dict"] = scaler.state_dict()
    state["training_config"] = dict(training_config or {})
    if optimizer is not None:
        from train.experiment_state import save_rng
        state["rng"] = save_rng(next(model.parameters()).device)
    state["metrics_history"] = list(metrics_history or [])
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output)


def _class_report(report, class_names):
    """검증의 결함 클래스별 IoU 한 줄과, 결함 픽셀을 하나도 예측하지 않았는지(전부 배경).

    학습 지표 mIoU는 배경을 포함해 평균한다. 모두 배경으로 예측해도 3클래스면 약 0.33이고, CE+Dice의 Dice 항은
    결함 없는 검증 패치에서 0이라 val loss도 낮다. 그래서 '결함을 못 찾는 상태'가 지표만으로 보이지 않는다.
    """
    names = list(class_names) or [str(index) for index in range(len(report["iou"]))]
    parts, foreground = [], []
    for index in range(1, len(report["iou"])):
        if report["truth"][index] <= 0:
            continue
        foreground.append(report["iou"][index])
        parts.append(f"{names[index] if index < len(names) else index} {report['iou'][index]:.3f}")
    if not foreground:
        return "", False
    collapsed = sum(report["predicted"][1:]) == 0
    line = (f"  결함 클래스 IoU (배경 제외): {' · '.join(parts)} | 평균 {sum(foreground) / len(foreground):.3f}"
            + (" | ⚠ 결함 픽셀 예측 0 (전부 배경)" if collapsed else ""))
    return line, collapsed


def _pixel_count_line(split, counts, names):
    total = sum(counts)
    parts = [f"{name} {int(count):,} ({count / total:.3%})" for name, count in zip(names, counts)]
    return f"  {split} 입력 마스크 정답 픽셀 (255 제외) | " + " · ".join(parts)


def _foreground_prediction_line(epoch, training, validation, names):
    def counts(report):
        return " · ".join(
            f"{names[i]} {int(report['truth'][i]):,}→{int(report['predicted'][i]):,}"
            for i in range(1, len(names))
        )

    return (f"  에폭 {epoch} 결함 픽셀 (정답→예측) | 학습 배치(증강 설정 반영) {counts(training)}"
            f" | 검증 {counts(validation)}")


def _collapse_help(class_weights):
    message = ("⚠ 검증 정답에 결함이 있지만 모델이 모든 픽셀을 배경으로 판정했습니다. "
               "학습·검증 입력 마스크의 결함 픽셀 수와 크롭·축소 후 결함 모양을 확인하세요. ")
    if class_weights == "none":
        return message + "희귀 결함 픽셀이 적으면 클래스 가중치 Sqrt를 비교해 보세요."
    return message + f"현재 클래스 가중치 {class_weights} 적용 중."


def train_builtin(model_id: str, data_root: str | Path, *, num_classes: int = 0,
                  input_size: int | tuple[int, int] | None = None, in_channels: int = 3,
                  epochs: int = 1, batch_size: int = 4, learning_rate: float = 1e-3,
                  weight_decay: float = 5e-4, optimizer_name: str = "adamw",
                  scheduler_name: str = "cosine", warmup_epochs: int = 0,
                  early_stop_patience: int = 0, label_smoothing: float = 0.0,
                  horizontal_flip: float = 0.5, rotation: float = 15.0,
                  color_jitter: float = 0.2, val_split: float = 0.2,
                  num_workers: int | None = None, freeze_backbone: bool = False,
                  backbone_lr_mult: float = 0.1,
                  output_dir: str | Path = "runs/builtin", device: str = "cpu",
                  resume: str | Path | None = None,
                  initial_weights: str | Path | None = None, pretrained: bool = False, log=print,
                  selection_metric: str = "engine_default",
                  class_names: Iterable[str] | None = None,
                  segmentation_loss: str = "ce_dice", class_weights: str = "none",
                  patch_training: bool = False, patches_per_image: int = 0, patch_scale: float = 1.0,
                  class_report: bool = False, should_stop=lambda: False,
                  center_crop: dict | None = None, teacher_checkpoint=None,
                  distillation_alpha=.3, distillation_temperature=2.,
                  original_size_training: bool = False, use_amp: bool = False,
                  mask2former_num_queries: int | None = None, observer=None,
                  normalization_mode: str = "imagenet", unet_c2psa: bool = False) -> Path:
    spec = get_builtin_spec(model_id)
    if type(unet_c2psa) is not bool or (unet_c2psa and model_id not in UNET_C2PSA_IDS):
        raise ValueError("C2PSA는 U-Net Lite와 U-Net ResNet18에서만 지원합니다.")
    if normalization_mode not in ("imagenet", "train"):
        raise ValueError("normalization_mode must be imagenet or train")
    if normalization_mode == "train" and spec.task != "segment":
        raise ValueError("학습 이미지 정규화는 기본 분할 모델에서만 지원합니다.")
    gui_path = str(Path(__file__).resolve().parents[2] / "gui")
    if gui_path not in sys.path:
        sys.path.insert(0, gui_path)
    from core.model_selection import selection_policy
    from core.training_time import TrainingClock, format_hms, log_total_time
    policy = selection_policy(SimpleNamespace(selection_metric=selection_metric), "builtin", spec.task)
    if epochs < 1 or batch_size < 1 or learning_rate <= 0 or weight_decay < 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")
    optimizer_name = optimizer_name.lower()
    scheduler_name = scheduler_name.lower()
    if optimizer_name not in {"adamw", "adam", "sgd"}:
        raise ValueError("optimizer_name must be adamw, adam or sgd")
    if scheduler_name not in {"cosine", "step", "none"}:
        raise ValueError("scheduler_name must be cosine, step or none")
    if not 0 <= horizontal_flip <= 1 or rotation < 0 or not 0 <= color_jitter <= 1:
        raise ValueError("augmentation values are outside their supported ranges")
    if not 0 < val_split < 1 or not 0 <= label_smoothing < 1:
        raise ValueError("validation or label smoothing settings are invalid")
    if warmup_epochs < 0 or early_stop_patience < 0 or not 0 < backbone_lr_mult <= 1:
        raise ValueError("scheduler, early-stop or backbone LR settings are invalid")
    if segmentation_loss not in ("ce", "ce_dice") or class_weights not in ("none", "balanced", "sqrt"):
        raise ValueError("segmentation_loss must be ce/ce_dice and class_weights none/balanced/sqrt")
    if resume is not None and initial_weights is not None:
        raise ValueError("resume and initial_weights are mutually exclusive")
    if pretrained and (resume is not None or initial_weights is not None):
        raise ValueError("ImageNet, resume and initial_weights are mutually exclusive")
    if mask2former_num_queries is not None:
        if model_id != "mask2former_swin_small":
            raise ValueError("마스크 후보 수는 Mask2Former 학습에서만 설정할 수 있습니다.")
        if resume is None:
            from core.training_modes import validate_mask2former_num_queries
            validate_mask2former_num_queries(mask2former_num_queries)
    if type(original_size_training) is not bool:
        raise ValueError("원본 크기 학습 옵션은 boolean 필요")
    if original_size_training:
        if patch_training:
            raise ValueError("원본 크기 학습과 패치 학습은 함께 사용할 수 없습니다.")
        if spec.task not in {"classify", "segment"}:
            raise ValueError("선택한 모델은 원본 크기 학습을 지원하지 않습니다.")
    if input_size is None or original_size_training:
        input_size = spec.default_size
    if isinstance(input_size, int):
        input_size = (input_size, input_size)
    input_size = tuple(int(value) for value in input_size)
    if len(input_size) != 2 or min(input_size) < 32:
        raise ValueError("input_size must contain two values >= 32")
    if patch_training and spec.task != "segment":
        raise ValueError("패치 학습은 분할 모델만 지원합니다")
    if patch_training and input_size[0] != input_size[1]:
        raise ValueError("패치 학습은 정사각형 입력 크기(= 패치 크기)가 필요합니다")
    from train.checkpoint import checkpoint_original_size_region, tiling_contract
    region = None
    original_size_region = None
    if patch_training:
        from dataset.loaders import common_image_size
        region = common_image_size(Path(data_root) / "images" / "train")  # C++ 고정 입력 내보내기의 판정 영역
    tiling = tiling_contract(input_size[0] if patch_training else 0, patch_scale if patch_training else 1.0, region)
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA device requested but CUDA is unavailable")
    # Match the desktop training device policy. Older PyTorch 2.x releases
    # expose the scaler through torch.cuda.amp rather than torch.amp.
    amp_enabled = bool(use_amp and target.type == "cuda"
                       and torch.cuda.get_device_capability(target)[0] >= 7)
    scaler = None
    if amp_enabled:
        grad_scaler = getattr(torch.amp, "GradScaler", None)
        scaler = grad_scaler("cuda") if grad_scaler else torch.cuda.amp.GradScaler()
        log("학습 정밀도: AMP (FP16 혼합 정밀도) · 검증 FP32")
    elif use_amp:
        log(f"학습 정밀도: FP32 ({target}에서는 CUDA AMP 미적용)")
    else:
        log("학습 정밀도: FP32")
    if num_workers is None:
        num_workers = _default_num_workers(target.type, original_size_training)
        if sys.platform == "win32" and original_size_training and target.type == "cuda":
            log("Windows 원본 크기 학습: 큰 배치를 공유 메모리에 미리 쌓지 않도록 현재 프로세스에서 로딩합니다.")
    if num_workers < 0:
        raise ValueError("num_workers must be zero or greater")
    pin_memory = target.type == "cuda"
    if class_report:  # 데스크톱: 실제로 쓰는 장치 (GPU를 골랐는데 CPU로 도는 경우를 바로 알 수 있게)
        name = torch.cuda.get_device_name(target) if target.type == "cuda" else "CPU"
        log(f"  학습 장치: {target} ({name})")
    log(f"data loader: workers={num_workers}, pin_memory={pin_memory}, "
        f"persistent_workers={num_workers > 0}, prefetch_factor={2 if num_workers else 0}")
    if spec.task == "classify":
        train_loader, val_loader, class_names = create_classification_loaders(
            str(data_root), input_size=input_size, batch_size=batch_size,
            num_workers=num_workers, pin_memory=pin_memory,
            in_channels=in_channels, val_split=val_split,
            flip_prob=horizontal_flip, rotation=rotation, color_jitter=color_jitter,
            original_size=original_size_training)
        if original_size_training:
            input_size = train_loader.dataset.original_size
            height, width = input_size
            original_size_region = (width, height)
            log(f"원본 크기 분류 학습: {width}×{height} px")
        num_classes = len(class_names) if num_classes == 0 else num_classes
        if num_classes != len(class_names):
            raise ValueError("num_classes does not match classification folders")
    else:
        if num_classes < 1:
            raise ValueError("num_classes is required for segmentation")
        train_loader, val_loader = create_segmentation_loaders(
            str(data_root), input_size=input_size, batch_size=batch_size,
            num_workers=num_workers, pin_memory=pin_memory,
            in_channels=in_channels, num_classes=num_classes,
            flip_prob=horizontal_flip, rotation=rotation, color_jitter=color_jitter,
            patch_size=input_size[0] if patch_training else 0, patches_per_image=patches_per_image,
            patch_scale=patch_scale if patch_training else 1.0,
            original_size=original_size_training)
        if original_size_training:
            height, width = train_loader.dataset.original_size
            input_size = train_loader.dataset.padded_size
            original_size_region = (width, height)
            log(f"원본 크기 학습: {width}×{height} px → 모델 입력 "
                f"{input_size[1]}×{input_size[0]} px (가장자리 채움)")
        from dataset.loaders import unlabeled_message
        if unlabeled_message(train_loader, val_loader):
            log(unlabeled_message(train_loader, val_loader))
        # Mask pixel values carry no names: the project's ordered class list is
        # what export, the SDK JSON and class-order checks below rely on.
        class_names = (_legacy_class_names(num_classes) if class_names is None
                       else [str(name) for name in class_names])
        if len(class_names) != num_classes or any(not name for name in class_names):
            raise ValueError("class_names must name every segmentation class")
    initial_checkpoint = None
    transformer_state = None
    backbone_weights = None
    if initial_weights is not None:
        from models.transformer_segmenters import MODEL_IDS as transformer_ids, load_local_tensors
        payload = load_local_tensors(initial_weights)
        if isinstance(payload, dict) and "model_state_dict" in payload:
            if payload.get("model_id") != model_id:
                raise ValueError("initial checkpoint model_id does not match the requested adapter")
            initial_checkpoint = payload
        elif model_id in transformer_ids:
            transformer_state = payload
        else:
            backbone_weights = initial_weights
        del payload
    resume_checkpoint = (torch.load(resume, map_location="cpu", weights_only=True)
                         if resume is not None else None)
    if resume_checkpoint is not None and resume_checkpoint.get("model_id") != model_id:
        raise ValueError("resume checkpoint model_id does not match the requested adapter")
    if spec.task == "segment":
        from dataset.loaders import get_normalize_params
        from dataset.segmentation_normalization import checkpoint_normalization, train_image_statistics

        if resume_checkpoint is not None:
            # Resume preserves the input distribution of the saved optimizer, even if the dataset changed.
            normalization_mode, input_mean, input_std = checkpoint_normalization(resume_checkpoint, in_channels)
        elif normalization_mode == "train":
            log(f"정규화 계산 · 학습 원본 {len(train_loader.dataset.pairs):,}장 (패치·증강 적용 전)")
            input_mean, input_std = train_image_statistics(train_loader.dataset, should_stop=should_stop)
        else:
            input_mean, input_std = get_normalize_params(in_channels)
        if normalization_mode == "train" or (input_mean, input_std) != get_normalize_params(in_channels):
            for loader in (train_loader, val_loader):
                loader.dataset.mean, loader.dataset.std = list(input_mean), list(input_std)
        origin = "체크포인트 복원" if resume_checkpoint is not None else "새 학습"
        log(f"입력 정규화 · {normalization_mode} ({origin}) · mean={input_mean} · std={input_std}")
    model_options = {}
    if model_id in UNET_C2PSA_IDS:
        if resume_checkpoint is not None:
            unet_c2psa = checkpoint_c2psa(resume_checkpoint)
        model_options["unet_c2psa"] = unet_c2psa
        restored = " (재개 체크포인트에서 복원)" if resume_checkpoint is not None else ""
        log(f"U-Net C2PSA · {'사용' if unet_c2psa else '해제'}{restored}")
    if model_id == "mask2former_swin_small":
        from models.transformer_segmenters import MASK2FORMER_DEFAULT_QUERIES, checkpoint_query_count, transfer_query_weights
        if resume_checkpoint is not None:
            mask2former_num_queries = checkpoint_query_count(resume_checkpoint)
        elif initial_checkpoint is not None:
            source_count = checkpoint_query_count(initial_checkpoint)
            if mask2former_num_queries is None:
                mask2former_num_queries = source_count
        if mask2former_num_queries is None:
            mask2former_num_queries = MASK2FORMER_DEFAULT_QUERIES
        restored = " (체크포인트에서 복원)" if resume_checkpoint is not None else ""
        log(f"Mask2Former 마스크 후보 수: {mask2former_num_queries}{restored}")
        model_options["mask2former_num_queries"] = mask2former_num_queries
    model = build_builtin_model(model_id, num_classes, in_channels,
                                pretrained=pretrained, backbone_weights=backbone_weights, **model_options)
    if spec.task == "segment":
        model.normalization_mode = normalization_mode
        model.input_mean, model.input_std = list(input_mean), list(input_std)
    if transformer_state is not None:
        model.initialize_from_weights(transformer_state, initial_weights)
        del transformer_state
    if initial_checkpoint is not None:
        # Class order matters even when the number of classes is unchanged.
        source = dict(initial_checkpoint["model_state_dict"])
        if model_id == "mask2former_swin_small":
            source = transfer_query_weights(source, mask2former_num_queries, prefix="net.")
        head = CLASS_HEAD_PREFIX[model_id]
        # Older segmentation checkpoints stored placeholder names "0".."N-1". They
        # differ from real project names, so only their backbone is transferred.
        reset = []
        if list(initial_checkpoint.get("class_names", [])) != class_names:
            reset.extend((head,) if isinstance(head, str) else head)
        if model_id in UNET_C2PSA_IDS and checkpoint_c2psa(initial_checkpoint) != unet_c2psa:
            reset.append("c2psa.")
            log("전이학습 · C2PSA를 새로 초기화합니다." if unet_c2psa else "전이학습 · C2PSA 가중치를 제외합니다.")
        if reset:
            source = {key: value for key, value in source.items() if not key.startswith(tuple(reset))}
            missing, unexpected = model.load_state_dict(source, strict=False)
            if unexpected or any(not key.startswith(tuple(reset)) for key in missing):
                raise ValueError("initial checkpoint backbone does not match the requested adapter")
        else:
            model.load_state_dict(source, strict=True)
        model.weight_provenance = {"source": "local_checkpoint", "file": Path(initial_weights).name}
    if class_report and resume_checkpoint is None:
        from train.experiment_state import initial_state_hash
        initial_hash = initial_state_hash(model)
    model = model.to(target)
    log(f"가중치 로드 완료: {model_id} / {model.weight_provenance}")
    head_prefixes = HEAD_PREFIXES[model_id]
    if resume_checkpoint is not None and model_id in {"bisenetv2", "stdc1"} and not freeze_backbone:
        groups = resume_checkpoint.get("optimizer_state_dict", {}).get("param_groups", [])
        if len(groups) == 1 and len(groups[0]["params"]) == len(list(model.parameters())):
            # 13.84 trained these scratch-only adapters with one optimizer group.
            # Preserve its parameter ordering, moments and scheduler on resume.
            head_prefixes = ("",)
            log("기존 체크포인트의 단일 학습률 그룹을 유지하여 재개합니다.")
    head_parameters, backbone_parameters = [], []
    for name, parameter in model.named_parameters():
        is_head = any(name.startswith(prefix) for prefix in head_prefixes)
        if freeze_backbone and not is_head:
            parameter.requires_grad_(False)
        (head_parameters if is_head else backbone_parameters).append(parameter)
    parameter_groups = [{"params": head_parameters, "lr": learning_rate}]
    trainable_backbone = [parameter for parameter in backbone_parameters if parameter.requires_grad]
    # 모델이 요구하는 추가 백본 배수 (DINOv2 ViT 0.1: lr 1e-3 × 0.1 × 0.1 = 1e-5).
    backbone_scale = float(getattr(model, "backbone_lr_scale", 1.0))
    if trainable_backbone:
        parameter_groups.append({"params": trainable_backbone,
                                 "lr": learning_rate * backbone_lr_mult * backbone_scale})
        if backbone_scale != 1:
            log(f"백본 학습률 {learning_rate * backbone_lr_mult * backbone_scale:.1e} "
                f"(학습률 × 백본 배수 {backbone_lr_mult:g} × {model_id} 권장 {backbone_scale:g}): "
                "ViT는 큰 학습률에서 사전학습 특징이 무너진다")
    optimizer_types = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam,
                       "sgd": torch.optim.SGD}
    optimizer_kwargs = {"lr": learning_rate, "weight_decay": weight_decay}
    if optimizer_name == "sgd":
        optimizer_kwargs["momentum"] = 0.9
    optimizer = optimizer_types[optimizer_name](parameter_groups, **optimizer_kwargs)
    if scheduler_name == "cosine":
        main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs - warmup_epochs)
        )
    elif scheduler_name == "step":
        main_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, epochs // 3), gamma=0.1
        )
    else:
        main_scheduler = None
    if warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0 / max(2, warmup_epochs), total_iters=warmup_epochs
        )
        scheduler = (warmup if main_scheduler is None else
                     torch.optim.lr_scheduler.SequentialLR(
                         optimizer, [warmup, main_scheduler], milestones=[warmup_epochs]
                     ))
    else:
        scheduler = main_scheduler
    loss_details = {"model_auxiliary_loss": dict(getattr(model, "training_loss_config", {}))}
    if spec.task == "segment":
        from train.segmentation_loss import SegmentationLoss, pixel_class_weights

        pixel_weights = counts = None
        if class_weights != "none":  # 픽셀 수 집계(전체 마스크 축소)는 가중치를 쓸 때만
            pixel_weights, counts = pixel_class_weights(train_loader.dataset, num_classes,
                                                        class_weights, class_names)
        if pixel_weights is not None:
            loss_details["class_pixel_counts"] = counts
            log("segmentation class weights (" + class_weights + "): " + ", ".join(
                f"{name}={weight:.3f}" for name, weight in zip(class_names, pixel_weights)))
        criterion = SegmentationLoss(num_classes, loss=segmentation_loss, weights=pixel_weights,
                                     label_smoothing=label_smoothing)
        loss_details.update(segmentation_loss=segmentation_loss, class_weights=class_weights,
                            class_weight_values=pixel_weights)
    else:
        criterion = nn.CrossEntropyLoss(ignore_index=255, label_smoothing=label_smoothing)
    distiller = None
    if teacher_checkpoint:
        teacher_options = {}
        if spec.task == "classify":
            from train.classification_distillation import ClassificationDistiller as Distiller
        else:
            from train.segmentation_distillation import SegmentationDistiller as Distiller
            teacher_options = {"student_normalization": (input_mean, input_std),
                               "original_size_region": original_size_region}
        distiller = Distiller(teacher_checkpoint, class_names, in_channels, target,
                              alpha=distillation_alpha, temperature=distillation_temperature, **teacher_options)
        if spec.task == "segment" and patch_training and distiller.input_scale is not None:
            train_loader.dataset.enable_patch_extents()
        log(f"동일 증강 입력 교사 증류: {distiller.config}")
    training_config = {
        "distillation": distiller.config if distiller else None,
        "optimizer": optimizer_name, "scheduler": scheduler_name,
        "learning_rate": learning_rate, "weight_decay": weight_decay,
        "warmup_epochs": warmup_epochs, "early_stop_patience": early_stop_patience,
        "label_smoothing": label_smoothing, "freeze_backbone": freeze_backbone,
        "backbone_lr_mult": backbone_lr_mult, "val_split": val_split,
        "num_workers": num_workers,
        "use_amp": amp_enabled,
        "pretrained": pretrained, "weight_provenance": model.weight_provenance,
        "selection_metric": policy.metric, "selection_direction": policy.direction,
        "augmentation": {"horizontal_flip": horizontal_flip, "rotation": rotation,
                         "color_jitter": color_jitter},
        "patch_training": ({"patch_size": input_size[0], "scale": tiling["scale"],
                            "patches_per_image": train_loader.dataset.patches_per_image, "tiling": tiling}
                           if tiling else None),
        "original_size_training": original_size_training,
        "original_size_region": list(original_size_region) if original_size_region else None,
        **loss_details,
    }
    if class_report and resume_checkpoint is None:
        training_config["initial_state_sha256"] = initial_hash
    if model_id in UNET_C2PSA_IDS:
        training_config["unet_c2psa"] = unet_c2psa
    if model_id == "mask2former_swin_small":
        training_config["mask2former_num_queries"] = mask2former_num_queries
    if spec.task == "segment":
        training_config["normalization_mode"] = normalization_mode
        training_config["normalization_mean"] = list(input_mean)
        training_config["normalization_std"] = list(input_std)
        training_config["unlabeled_policy"] = "background"
        training_config["automatic_background_images"] = {
            split: len(getattr(getattr(loader, "dataset", None), "unlabeled", []))
            for split, loader in (("train", train_loader), ("val", val_loader))}
        if class_report:
            input_mode = "패치" if tiling else "원본 크기" if original_size_training else "전체 영역 리사이즈"
            encoder_lr = f"{learning_rate * backbone_lr_mult * backbone_scale:g}" if trainable_backbone else "동결"
            log(f"분할 학습 설정 | {input_mode} {input_size[1]}×{input_size[0]} · 배치 {batch_size} · "
                f"{optimizer_name} · 기준 학습률 헤드 {learning_rate:g} / 백본 {encoder_lr} · "
                f"준비 에폭 {warmup_epochs} · 클래스 가중치 {class_weights} · Best 기준 {policy.metric}")
    if tiling:
        from train.patch_validation import batch_count, validation_metadata
        previous = (resume_checkpoint or {}).get("training_config") or {}
        val_loader.dataset.validation_force_tiles = bool(previous.get("validation_tiles_after_oom"))
        training_config.update(validation_metadata(model, force_tiles=val_loader.dataset.validation_force_tiles))
        if val_loader.dataset.validation_force_tiles:
            training_config["validation_tiles_after_oom"] = True
        originals = len(val_loader.dataset.pairs)
        tiles = training_config["validation_inference"] == "tiles"
        validation_batches = batch_count(val_loader) if tiles else originals
        method = (f"{tiling['tile']}px 타일, {tiling['overlap']}px 겹침 · 확률을 합친 뒤"
                  if tiles else "전체 판정 영역 1회 추론 후")
        log(f"패치 검증 · Best: 원본 {originals}장 · {validation_batches}배치 · {method} 원본 픽셀당 1회 평가 · "
            "val_loss는 제외 픽셀을 뺀 원본별 손실 평균")
    start_epoch = 0
    history: list[dict] = []
    best_metric = float("inf") if policy.direction == "min" else float("-inf")
    best_epoch = 0
    resume_best_checkpoint = None
    if resume is not None:
        resume_path = Path(resume)
        checkpoint = resume_checkpoint
        if checkpoint_original_size_region(checkpoint) != original_size_region or (
            original_size_region is not None and checkpoint.get("center_crop") != center_crop
        ):
            raise ValueError("재개하려면 원본 크기 학습 설정과 판정 영역을 유지해야 합니다.")
        if checkpoint.get("training_config", {}).get("distillation") != training_config["distillation"]:
            raise ValueError("재개할 때 교사 가중치와 증류 설정을 유지해야 합니다")
        saved_metric = checkpoint.get("training_config", {}).get("selection_metric", "engine_default")
        saved_policy = selection_policy(SimpleNamespace(selection_metric=saved_metric), "builtin", spec.task)
        if saved_policy.metric != policy.metric:
            raise ValueError("resume Best 기준이 다릅니다. 같은 기준으로 재개하거나 로컬 가중치로 새 학습을 시작하세요.")
        saved_names = list(checkpoint.get("class_names", []))
        if (spec.task == "segment" and saved_names != _legacy_class_names(len(saved_names))
                and saved_names != class_names):
            raise ValueError("resume 체크포인트와 클래스 이름·순서가 다릅니다. 로컬 가중치로 새 학습을 시작하세요.")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.weight_provenance = dict(checkpoint.get("weight_provenance", {}))
        training_config["weight_provenance"] = model.weight_provenance
        if checkpoint.get("optimizer_state_dict"):
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if scaler is not None and checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        history = list(checkpoint.get("metrics_history") or [])
        from train.checkpoint import previous_best_path
        previous_best = previous_best_path(resume_path)
        if previous_best is not None:
            resume_best_checkpoint = torch.load(
                previous_best, map_location="cpu", weights_only=True
            )
            if resume_best_checkpoint.get("model_id") != model_id:
                raise ValueError("best checkpoint model_id does not match the resume adapter")
            if model_id in UNET_C2PSA_IDS and checkpoint_c2psa(resume_best_checkpoint) != unet_c2psa:
                raise ValueError("재개할 last와 best의 U-Net C2PSA 구성이 다릅니다.")
            if spec.task == "segment" and checkpoint_normalization(resume_best_checkpoint, in_channels) != (
                    normalization_mode, input_mean, input_std):
                raise ValueError("Best 체크포인트와 재개할 모델의 입력 정규화 설정이 다릅니다.")
            if (model_id == "mask2former_swin_small"
                    and checkpoint_query_count(resume_best_checkpoint) != mask2former_num_queries):
                raise ValueError("Best 체크포인트의 Mask2Former 마스크 후보 수가 재개할 모델과 다릅니다.")
            if checkpoint_original_size_region(resume_best_checkpoint) != original_size_region or (
                original_size_region is not None and resume_best_checkpoint.get("center_crop") != center_crop
            ):
                raise ValueError("Best 체크포인트의 원본 크기 학습 설정이 재개 설정과 다릅니다.")
        else:
            resume_best_checkpoint = checkpoint
        if spec.task == "segment":
            from train.patch_validation import check_resume_basis
            check_resume_basis(checkpoint, training_config)
            check_resume_basis(resume_best_checkpoint, training_config)
        if resume_best_checkpoint.get("metric") is not None:
            best_metric = float(resume_best_checkpoint["metric"])
            best_epoch = int(resume_best_checkpoint.get("epoch", start_epoch - 1)) + 1
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    training_clock = TrainingClock()
    if resume_best_checkpoint is not None:
        torch.save(resume_best_checkpoint, destination / "best.pt")
    completed_epochs = start_epoch
    if model_id == "mask2former_swin_small" and class_report:
        mode = "체크포인트 재개" if resume is not None else "새 학습"
        patience = f"{early_stop_patience}에폭" if early_stop_patience else "끔"
        log(f"Mask2Former {mode} | 에폭당 학습 {len(train_loader)}배치 · 시작 에폭 {start_epoch + 1} · "
            f"실제 시작 헤드 학습률 {optimizer.param_groups[0]['lr']:.5g} · 조기 종료 {patience} ({policy.metric})")
    training_precision = {"scaler": scaler} if scaler is not None else {}
    epochs_without_improvement = max(0, start_epoch - best_epoch) if best_epoch else 0
    collapse_details, reported_epochs = {}, set()
    collapse_warned = False
    if resume_checkpoint is not None and "rng" in resume_checkpoint:
        from train.experiment_state import restore_rng
        restore_rng(resume_checkpoint["rng"], target)
    for epoch in range(start_epoch, epochs):
        if should_stop():
            break
        training_clock.start_epoch()
        if hasattr(observer, "start_epoch"):
            observer.start_epoch(epoch + 1)
        validation_metrics = {}
        report = None
        # 데스크톱 요청만: 배치마다 중지 요청 확인 + 에폭 안의 진행 기록. 웹 요청은 기본 호출 모양 그대로
        def watch(label, loader):
            observation = ({"observer": observer, "observation_epoch": epoch + 1}
                           if observer is not None and label == "학습" else {})
            if tiling and label == "검증":
                return {"should_stop": should_stop, "progress": _BatchProgress(
                    log, f"에폭 {epoch + 1} 패치 검증", validation_batches, target) if class_report else None}
            return {**observation, **({"should_stop": should_stop,
                     "progress": _BatchProgress(log, f"에폭 {epoch + 1} {label}", len(loader), target)}
                    if class_report else {})}
        distillation = {"distiller": distiller} if distiller is not None else {}
        try:
            if spec.task == "classify":
                train_loss, train_metric = _classification_epoch(model, train_loader, criterion, optimizer, target,
                                                                 **distillation, **training_precision,
                                                                 **watch("학습", train_loader))
                if hasattr(observer, "watch_validation"):
                    observer.watch_validation(model, epoch + 1)
                val_loss, val_metric = _classification_epoch(model, val_loader, criterion, None, target,
                                                             validation_metrics, **watch("검증", val_loader))
            else:
                seen_pixels = []
                train_report = {} if class_report else None
                train_loss, train_metric = _segmentation_epoch(model, train_loader, criterion, optimizer, target,
                                                               pixel_counts_out=seen_pixels,
                                                               **({"class_report_out": train_report} if class_report else {}),
                                                               **distillation,
                                                               **training_precision, **watch("학습", train_loader))
                if epoch == start_epoch and class_weights == "none":
                    _log_rare_class_hint(seen_pixels, class_names, log)
                if hasattr(observer, "watch_validation"):
                    observer.watch_validation(model, epoch + 1)
                report = {} if class_report else None
                extra = {"class_report_out": report} if report is not None else {}  # 기본 호출 모양은 그대로
                retry_validation = False
                try:
                    val_loss, val_metric = _segmentation_epoch(model, val_loader, criterion, None, target,
                                                               validation_metrics, **extra, **watch("검증", val_loader))
                except (RuntimeError, MemoryError) as error:
                    from core.inference_engine import _out_of_memory
                    if not tiling or tiles or not _out_of_memory(error):
                        raise
                    if epoch or resume_checkpoint is not None:
                        raise RuntimeError("전체 검증 메모리 부족 · 이전 Best와 평가 기준이 달라져 중단했습니다.") from error
                    # Retry outside the handler so the traceback no longer retains activation tensors.
                    tiles = True
                    val_loader.dataset.validation_force_tiles = True
                    training_config.update(validation_metadata(model, force_tiles=True), validation_tiles_after_oom=True)
                    validation_batches = batch_count(val_loader)
                    log("전체 검증 메모리 부족 · 첫 검증을 처음부터 타일로 다시 시작합니다. 이후 Best도 타일 기준입니다.")
                    if observer is not None:
                        observer.close()
                    retry_validation = True
                if retry_validation:
                    if target.type == "cuda":
                        torch.cuda.empty_cache()
                    val_loss, val_metric = _segmentation_epoch(model, val_loader, criterion, None, target,
                                                               validation_metrics, **extra, **watch("검증", val_loader))
        except _Stopped:
            log(f"중지 요청: 에폭 {epoch + 1} 도중에 멈춥니다 (이 에폭은 저장하지 않음, 이전 best는 그대로).")
            break
        finally:
            if observer is not None:
                observer.close()
        selected_value = policy.value(validation_metrics)
        if not all(torch.isfinite(torch.tensor(value)) for value in (train_loss, train_metric, val_loss, val_metric)):
            raise ValueError("training produced a non-finite metric")
        epoch_time_sec, elapsed_time_sec = training_clock.end_epoch()
        event_metrics = dict(validation_metrics)
        event_metrics.update(epoch_time_sec=epoch_time_sec, elapsed_time_sec=elapsed_time_sec)
        log(f"epoch {epoch + 1}/{epochs}: train_loss={train_loss:.6f} val_loss={val_loss:.6f} metric={val_metric:.6f}")
        if spec.task == "segment" and report:  # 데스크톱: 배경을 뺀 결함 클래스 성적 (지표·웹 로그는 그대로)
            line, collapsed = _class_report(report, class_names or [])
            if line:
                log(line)
            if collapsed:
                collapse_details[epoch + 1] = _foreground_prediction_line(epoch + 1, train_report, report, class_names)
            warn_now = collapsed and epoch + 1 >= 3 and not collapse_warned
            if epoch == start_epoch or warn_now:
                log(_pixel_count_line("학습", seen_pixels, class_names))
                log(_pixel_count_line("검증", report["truth"], class_names))
                if collapsed:
                    log(collapse_details[epoch + 1])
                    reported_epochs.add(epoch + 1)
            if warn_now:
                log(_collapse_help(class_weights))
                collapse_warned = True
        log(f"  Epoch {epoch + 1} 시간 | 소요 {format_hms(epoch_time_sec)} | "
            f"누적 {format_hms(elapsed_time_sec)}")
        completed_epochs = epoch + 1
        class_metrics = {}
        if report:
            # Persist the validation classes at their actual epoch, including on resume.
            class_metrics["per_class"] = [
                {"name": class_names[i], "iou": iou if truth else None,
                 "dice": 2 * iou / (1 + iou) if truth else None,
                 "support": int(truth), "predicted_pixels": int(predicted)}
                for i, (iou, truth, predicted) in enumerate(zip(report["iou"], report["truth"], report["predicted"]))
            ]
        log({"event": "epoch_finished", "epoch": completed_epochs,
             "train_loss": train_loss, "val_loss": val_loss,
             "metric": val_metric, "total_epochs": epochs, "metrics": event_metrics,
             "learning_rate": float(optimizer.param_groups[0]["lr"]), **class_metrics,
             "selected_metric": policy.metric, "selected_value": selected_value})
        history.append({"epoch": completed_epochs, "train_loss": train_loss, **class_metrics,
                        "train_metric": train_metric, "val_loss": val_loss,
                        "val_metric": val_metric,
                        "metrics": validation_metrics, "selected_value": selected_value,
                        "learning_rate": float(optimizer.param_groups[0]["lr"]),
                        "epoch_time_sec": epoch_time_sec,
                        "elapsed_time_sec": elapsed_time_sec})
        if scheduler is not None:
            scheduler.step()
        save_builtin_checkpoint(destination / "last.pt", model, model_id=model_id,
                                num_classes=num_classes, input_size=input_size,
                                in_channels=in_channels, class_names=class_names,
                                epoch=epoch, optimizer=optimizer, scheduler=scheduler,
                                metric=selected_value, training_config=training_config,
                                metrics_history=history, tiling=tiling, center_crop=center_crop,
                                original_size_region=original_size_region, scaler=scaler)
        improved = selected_value < best_metric if policy.direction == "min" else selected_value > best_metric
        if improved:
            best_metric = selected_value
            best_epoch = completed_epochs
            epochs_without_improvement = 0
            save_builtin_checkpoint(destination / "best.pt", model, model_id=model_id,
                                    num_classes=num_classes, input_size=input_size,
                                    in_channels=in_channels, class_names=class_names,
                                    epoch=epoch, optimizer=optimizer, scheduler=scheduler,
                                    metric=selected_value, training_config=training_config,
                                    metrics_history=history, tiling=tiling, center_crop=center_crop,
                                    original_size_region=original_size_region, scaler=scaler)
            log({"event": "best_epoch_updated", "epoch": completed_epochs,
                 "train_loss": train_loss, "val_loss": val_loss, "metrics": validation_metrics})
        else:
            epochs_without_improvement += 1
        if early_stop_patience and epochs_without_improvement >= early_stop_patience:
            log(f"early stopping at epoch {completed_epochs}")
            if (model_id == "mask2former_swin_small" and completed_epochs in collapse_details
                    and policy.metric in {"mIoU", "dice_score"}):
                log(f"검증 결함 예측이 0픽셀인 상태에서 {policy.metric}이 {early_stop_patience}에폭 동안 "
                    "개선되지 않아 멈췄습니다. val_loss가 내려가는 중이라면 학습 화면의 "
                    "Early Stop을 끄고 같은 설정에서 더 학습해 비교할 수 있습니다.")
            break
    if completed_epochs == start_epoch and start_epoch >= epochs:
        raise ValueError("resume checkpoint already reached the requested epochs")
    if best_epoch in collapse_details:
        log(f"⚠ 저장된 best 모델({best_epoch} 에폭)이 검증 결함을 하나도 예측하지 않았습니다.")
    for epoch_number in dict.fromkeys((best_epoch, completed_epochs)):
        if epoch_number in collapse_details and epoch_number not in reported_epochs:
            log(collapse_details[epoch_number])
    log_total_time(log, training_clock.elapsed())
    (destination / "training.json").write_text(json.dumps({"model_id": model_id,
        "task": spec.task, "epochs": epochs, "input_size": list(input_size),
        "in_channels": in_channels,
        "best_metric": best_metric if torch.isfinite(torch.tensor(best_metric)) else None,
        "best_metric_name": policy.metric,
        "best_epoch": best_epoch, "completed_epochs": completed_epochs,
        "metrics_history": history, "training_config": training_config,
        "cancelled": bool(should_stop())}, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination / "best.pt"


def main() -> None:
    from models.builtin_models import BUILTIN_MODEL_SPECS
    specs = tuple(BUILTIN_MODEL_SPECS.values())
    parser = argparse.ArgumentParser(description="Train a built-in Deep Vision Studio adapter")
    parser.add_argument("--model", choices=[spec.model_id for spec in specs], required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--num_classes", type=int, default=0)
    parser.add_argument("--input_size", type=int, default=0)
    parser.add_argument("--original_size_training", action="store_true", help="Train on the full, native-size input region")
    parser.add_argument("--in_channels", type=int, choices=(1, 3), default=3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--output_dir", default="runs/builtin")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--amp", action="store_true", help="Enable FP16 mixed precision on supported CUDA GPUs")
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--resume")
    parser.add_argument("--pretrained", action="store_true", help="Load the selected model's packaged pretrained backbone")
    parser.add_argument("--initial_weights", help="Local official backbone or matching Studio checkpoint")
    parser.add_argument("--selection_metric", default="engine_default")
    parser.add_argument("--segmentation_loss", choices=("ce_dice", "ce"), default="ce_dice",
                        help="segment: CE + foreground Dice (default) or plain pixel CE")
    parser.add_argument("--class_weights", choices=("none", "balanced", "sqrt"), default="none",
                        help="segment: class weights from training pixel counts")
    parser.add_argument("--normalization_mode", choices=("imagenet", "train"), default="imagenet",
                        help="segment: use fixed defaults or original training ROI channel mean/std")
    parser.add_argument("--unet_c2psa", action="store_true", help="U-Net Lite/ResNet18 bottleneck attention")
    parser.add_argument("--mask2former_num_queries", type=int,
                        help="Mask2Former mask candidates, 1–100 (new model: 100; resume uses the checkpoint)")
    args = parser.parse_args()
    train_builtin(args.model, args.data_root, num_classes=args.num_classes,
                  input_size=args.input_size or None, in_channels=args.in_channels,
                  original_size_training=args.original_size_training,
                  epochs=args.epochs, batch_size=args.batch_size,
                  learning_rate=args.learning_rate, output_dir=args.output_dir,
                  device=args.device, num_workers=args.num_workers, use_amp=args.amp,
                  resume=args.resume, pretrained=args.pretrained,
                  initial_weights=args.initial_weights, selection_metric=args.selection_metric,
                  segmentation_loss=args.segmentation_loss, class_weights=args.class_weights,
                  normalization_mode=args.normalization_mode,
                  mask2former_num_queries=args.mask2former_num_queries, unet_c2psa=args.unet_c2psa)


if __name__ == "__main__":
    main()
